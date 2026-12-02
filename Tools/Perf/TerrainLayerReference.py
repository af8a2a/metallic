"""Sample terrain layer fixtures in world space for GPU readback checks."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from PIL import Image


RGBA = "RGBA"
TEXTURE_ROLES = {"baseColor": "baseColor", "normalTexture": "normal", "roughness": "roughness"}


def repeat_linear(image, uv, *, clamp=False):
    height, width = image.shape[:2]
    sample = uv * [width, height] - 0.5
    lower = np.floor(sample).astype(np.int64)
    x, y = lower[..., 0], lower[..., 1]
    u, v = np.moveaxis((sample - lower)[..., None], -2, 0)
    if clamp:
        x0, x1 = np.clip(x, 0, width - 1), np.clip(x + 1, 0, width - 1)
        y0, y1 = np.clip(y, 0, height - 1), np.clip(y + 1, 0, height - 1)
    else:
        x0, x1 = x % width, (x + 1) % width
        y0, y1 = y % height, (y + 1) % height
    left = image[y0, x0] * (1.0 - v) + image[y1, x0] * v
    right = image[y0, x1] * (1.0 - v) + image[y1, x1] * v
    return left * (1.0 - u) + right * u


def srgb_to_linear(color):
    return np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)


def _normalize_normals(normals):
    length_squared = np.sum(normals * normals, axis=-1, keepdims=True)
    result = np.empty_like(normals)
    result[...] = (0.0, 0.0, 1.0)
    valid = length_squared > 1e-8
    return np.divide(normals, np.sqrt(length_squared), out=result, where=valid)


def ray_cone_uv_footprint(world, sites, camera, world_size):
    # The terrain's global UV is XZ / world_size. Its projected area supplies
    # the UV-to-surface ratio in the ray-cone calculation. Reconstruct the
    # geometric normal from adjacent positions in the captured depth plane.
    dx, dy = np.gradient(world, axis=(1, 0))
    normal = _normalize_normals(np.cross(dx[sites], dy[sites]))
    rays = world[sites] - camera["eye"]
    distance = np.linalg.norm(rays, axis=-1)
    direction = rays / distance[:, None]
    cosine = np.maximum(np.abs(np.sum(direction * normal, axis=-1)), 1e-6)
    pixel_angle = 2 * np.tan(np.radians(camera["fovDegrees"]) / 2) / world.shape[0]
    return distance * pixel_angle / world_size * np.sqrt(np.abs(normal[:, 1]) / cosine)


def _mip_chain(pixels):
    levels = [pixels.astype(np.float64) / 255]
    pixels = pixels.astype(np.uint16)
    while max(pixels.shape[:2]) > 1:
        height, width = pixels.shape[:2]
        rows = np.arange(max(height // 2, 1)) * 2
        cols = np.arange(max(width // 2, 1)) * 2
        next_rows = np.minimum(rows + 1, height - 1)
        next_cols = np.minimum(cols + 1, width - 1)
        pixels = (pixels[rows[:, None], cols] + pixels[rows[:, None], next_cols]
                  + pixels[next_rows[:, None], cols] + pixels[next_rows[:, None], next_cols] + 2) // 4
        levels.append(pixels.astype(np.float64) / 255)
    return tuple(levels)


@dataclass(frozen=True)
class _Texture:
    path: Path
    mips: tuple[np.ndarray, ...]
    transform: np.ndarray
    srgb: bool
    clamp: bool

    def lod(self, footprint):
        height, width = self.mips[0].shape[:2]
        texels_per_uv = np.sqrt(height * width * abs(np.linalg.det(self.transform[:, :2])))
        return np.clip(np.log2(np.maximum(1e-8, footprint * texels_per_uv)), 0, len(self.mips) - 1)

    def sample(self, uv, footprint):
        uv = uv @ self.transform[:, :2].T + self.transform[:, 2]
        if footprint is None:
            sample = repeat_linear(self.mips[0], uv, clamp=self.clamp)
        else:
            lod = self.lod(footprint)
            components = self.mips[0].shape[-1]
            sample = np.zeros((len(uv), components), dtype=np.float64)
            for level, mip in enumerate(self.mips):
                fraction = 1 - np.abs(lod - level)
                used = fraction > 0
                sample[used] += fraction[used, None] * repeat_linear(mip, uv[used], clamp=self.clamp)
        return srgb_to_linear(sample) if self.srgb else sample


@dataclass(frozen=True)
class _Layer:
    channel: int
    textures: dict[str, _Texture]


@dataclass(frozen=True)
class TerrainLayerReference:
    world_size: float
    weight_texture: _Texture
    default_channel: int
    layers: tuple[_Layer, ...]
    second_weight_texture: _Texture | None = None

    def _uv(self, world):
        return world[..., [0, 2]] / self.world_size + 0.5

    def _normalized_weights(self, weights):
        total = weights.sum(axis=-1, keepdims=True)
        result = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
        result[..., self.default_channel] += total[..., 0] == 0
        return result

    def weights(self, world, footprint=None):
        """Return normalized weights in packed map and RGBA channel order."""
        uv = self._uv(world)
        sampled = self.weight_texture.sample(uv, footprint)
        if self.second_weight_texture is not None:
            sampled = np.concatenate((sampled, self.second_weight_texture.sample(uv, footprint)), axis=-1)
        unused = [i for i in range(sampled.shape[-1]) if all(layer.channel != i for layer in self.layers)]
        sampled[..., unused] = 0.0
        return self._normalized_weights(sampled)

    def evaluate(self, mode, world, weights=None, *, footprint=None, omitted_channel=None):
        """Return the filtered reference in the same encoding as the Deferred AOV."""
        uv = self._uv(world)
        if weights is None:
            weights = self.weights(world, footprint)
        if omitted_channel is not None:
            weights = weights.copy()
            slot = RGBA.index(omitted_channel) if isinstance(omitted_channel, str) else omitted_channel
            weights[..., slot] = 0.0
            weights = self._normalized_weights(weights)

        role = TEXTURE_ROLES[mode]
        components = 1 if mode == "roughness" else 3
        value = np.zeros(uv.shape[:-1] + (components,), dtype=np.float64)
        for layer in self.layers:
            sample = layer.textures[role].sample(uv, footprint)
            if mode == "normalTexture":
                sample = _normalize_normals(sample * 2.0 - 1.0)
            value += weights[..., layer.channel:layer.channel + 1] * sample
        if mode == "normalTexture":
            return _normalize_normals(value) * 0.5 + 0.5
        if mode == "roughness":
            return np.clip(value, 0.001, 1.0)
        return value


def _asset_path(root, uri):
    if not uri.startswith("asset://"):
        raise ValueError(f"Expected an asset URI, got {uri}")
    path = (root / uri.removeprefix("asset://")).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Asset escapes its resource root: {uri}")
    return path


def _texture(root, binding, transform, role, *, clamp=False):
    path = _asset_path(root, binding["uri"])
    if binding.get("texCoord", 0) != 0 or not np.allclose(binding["transform"], transform, atol=1e-9, rtol=0):
        raise ValueError(f"{path.name} UV transform does not match the authored terrain mapping")
    color_space = binding.get("colorSpace", "srgb" if role == "baseColor" else "linear")
    spaces = ("srgb", "linear", "lin_rec709") if role == "baseColor" else ("linear", "lin_rec709")
    if color_space not in spaces:
        raise ValueError(f"Unsupported {role} color space {color_space} on {path.name}")
    channels = "RGBA" if role in ("weights", "normalRoughness") else "RGB"
    with Image.open(path) as image:
        if channels == "RGBA" and image.mode != "RGBA":
            raise ValueError(f"Expected all four RGBA channels for {role} in {path.name}")
        texels = np.asarray(image.convert(channels), dtype=np.uint8)
    if role == "roughness":
        texels = texels[..., :1]
    return _Texture(path, _mip_chain(texels), np.asarray(transform).reshape(2, 3), color_space == "srgb", clamp)


def _weight_slot(layer):
    return layer.get("weightMap", 0) * len(RGBA) + RGBA.index(layer["channel"])


def load_terrain_layer_reference(scene: Path, *, scene_document: Path | None = None, channels=RGBA):
    """Load bound texture files and check their UV transforms against authored world scales."""
    extras = json.loads(scene.read_text(encoding="utf-8"))["extras"]
    scene_document = scene_document or scene.with_suffix(".metallic_scene.json")
    basename = scene_document.name.removesuffix(".metallic_scene.json")
    metadata = scene_document.with_name(basename + ".terrain-layers.json")
    authored = (json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file()
                else extras["metallicTerrainLayers"])
    reference_layers = {layer["name"]: layer for layer in authored["layers"]}
    if "metallicTerrainRegions" not in extras:
        world_size = float(extras["metallicTerrainTiles"]["horizontalSize"])
        terrain_materials = [0]
    else:
        regions = extras["metallicTerrainRegions"]["regions"]
        sizes = set()
        terrain_materials = []
        for region in regions:
            source = json.loads((scene.parent / region["gltf"]).read_text(encoding="utf-8"))
            sizes.add(float(source["extras"]["metallicTerrainTiles"]["horizontalSize"]))
            terrain_materials.extend(range(region["materialOffset"], region["materialOffset"] + region["materialCount"]))
        if len(sizes) != 1:
            raise ValueError("Regional terrain sources must agree on global world size")
        world_size, = sizes
    entries = json.loads(scene_document.read_text(encoding="utf-8"))["materials"]
    bindings = {entry["materialIndex"]: entry["materialAsset"] for entry in entries if entry["sourceId"] == "main"}
    binding = bindings[terrain_materials[0]]
    if any(bindings[index] != binding for index in terrain_materials):
        raise ValueError("Terrain regions must share one material asset binding per variant")
    root = (scene_document.parent / binding["root"]).resolve()
    material = json.loads(_asset_path(root, binding["uri"]).read_text(encoding="utf-8"))["terrainLayers"]
    dual = "weightMaps" in material
    slots = set(range(8)) if dual else {RGBA.index(channel) for channel in channels}
    if (len(material["layers"]) != len(slots) or {_weight_slot(entry) for entry in material["layers"]} != slots
            or {entry["name"] for entry in material["layers"]} != reference_layers.keys()
            or material["defaultLayer"] != authored["defaultLayer"]):
        raise ValueError("Terrain material names, channels or default layer differ from the authored tile metadata")

    width, height = authored["weightResolution"]
    mirror = 1 if dual else 2
    transform = [(width - 1) / (mirror * width), 0, 0.5 / (mirror * width),
                 0, (height - 1) / (mirror * height), 0.5 / (mirror * height)]
    weight_bindings = material["weightMaps"] if dual else [material["weights"]]
    textures = [_texture(root, item, transform, "weights", clamp=dual) for item in weight_bindings]
    if len(textures) != (2 if dual else 1) or any(t.mips[0].shape[:2] != (mirror * height, mirror * width)
                                                for t in textures):
        raise ValueError("Weight maps must match the authored count and texel dimensions")

    layers = []
    for entry in material["layers"]:
        layer = reference_layers[entry["name"]]
        if _weight_slot(entry) != _weight_slot(layer):
            raise ValueError(f"{layer['name']} channel differs from the authored terrain channel")
        repeat_x, repeat_z = world_size / np.asarray(layer["worldTileSize"])
        transform = [repeat_x, 0, -0.5 * repeat_x, 0, repeat_z, -0.5 * repeat_z]
        layer_textures = {"baseColor": _texture(root, entry["baseColor"], transform, "baseColor")}
        if "normalRoughness" in entry:
            packed = _texture(root, entry["normalRoughness"], transform, "normalRoughness")
            layer_textures["normal"] = replace(packed, mips=tuple(mip[..., :3] for mip in packed.mips))
            layer_textures["roughness"] = replace(packed, mips=tuple(mip[..., 3:4] for mip in packed.mips))
        else:
            layer_textures.update({role: _texture(root, entry[role], transform, role) for role in ("normal", "roughness")})
        layers.append(_Layer(_weight_slot(entry), layer_textures))
    default_channel = _weight_slot(reference_layers[authored["defaultLayer"]])
    return TerrainLayerReference(world_size, textures[0], default_channel, tuple(layers), textures[1] if dual else None)
