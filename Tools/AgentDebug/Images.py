"""Typed texture readback. Coordinates always refer to the original mip-zero resource."""
from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from .Common import Problem, available, finite, integer, require, write_new

FORMATS = {
    "R8": ("u1", 1), "R16": ("<u2", 1), "RGBA8": ("u1", 4), "BGRA8": ("u1", 4),
    "R16F": ("<f2", 1), "RG16F": ("<f2", 2), "RGBA16F": ("<f2", 4),
    "RG32F": ("<f4", 2), "RGBA32F": ("<f4", 4), "f32": ("<f4", 1),
    "u32": ("<u4", 1), "RG32U": ("<u4", 2), "RGBA32U": ("<u4", 4),
    "i32": ("<i4", 1), "RG32I": ("<i4", 2), "RGBA32I": ("<i4", 4),
    "B10G11R11_UFLOAT_PACK32": ("<u4", 1),
}
VIEWS = ("auto", "rgb", "linear", "normal", "normal01", "motion", "length", "depth", "id", "visibility",
         "heat", "invalid", "r", "g", "b", "a")
UNORM = {"RGB8": 255, "R8": 255, "R16": 65535, "RGBA8": 255, "BGRA8": 255}


def unpack_ufloat(packed):
    # A 5-bit exponent and a 6/6/5-bit fraction. Align with positive binary16.
    x = packed[..., 0]
    return np.stack([(((x >> shift) & ((1 << (5 + bits)) - 1)) << (10 - bits)).astype("<u2").view("<f2")
                     for shift, bits in ((0, 6), (11, 6), (22, 5))], axis=-1)


def rect(roi):
    require(isinstance(roi, (list, tuple)) and len(roi) == 4, "Expected ROI x,y,width,height")
    return tuple(integer(n, "ROI", i >= 2, 2**31 - 1) for i, n in enumerate(roi))


@dataclass
class Raster:
    raw: np.ndarray
    layout: str
    origin: tuple
    extent: tuple
    name: str
    layer: int = 0

    @property
    def region(self):
        return (*self.origin, self.raw.shape[1], self.raw.shape[0])

    def crop(self, roi):
        if roi is None:
            return self
        x, y, w, h = rect(roi)
        dx, dy = x - self.origin[0], y - self.origin[1]
        available(0 <= dx and dx + w <= self.raw.shape[1] and 0 <= dy and dy + h <= self.raw.shape[0],
                  f"ROI {(x, y, w, h)} outside {self.name} coverage {self.region}", "IncompleteCoverage")
        return replace(self, raw=self.raw[dy:dy + h, dx:dx + w], origin=(x, y))

    def values(self):
        """RGB order for color, normalized UNORM, native linear values for float/HDR."""
        data = self.raw
        if self.layout == "B10G11R11_UFLOAT_PACK32":
            return unpack_ufloat(data).astype(np.float32)
        if self.layout == "BGRA8":
            data = data[..., [2, 1, 0, 3]]
        if self.layout in UNORM:
            return data.astype(np.float32) / UNORM[self.layout]
        if data.dtype.kind in "iu":
            return data
        return data.astype(np.float32, copy=False)

    def describe(self):
        return {"resource": self.name, "layout": self.layout, "extent": self.extent, "region": self.region,
                "slice": self.layer, "encoding": "normalized" if self.layout in UNORM else "native"}


def from_artifact(artifact, layer=None):
    m = artifact.metadata
    layout = m["layout"]["name"]
    require(m["kind"] == "texture" and layout in FORMATS, f"Not a supported texture ({layout})", "Unsupported")
    dtype, channels = FORMATS[layout]
    stride = np.dtype(dtype).itemsize * channels
    require(stride == m["layout"]["stride"], "Texture stride does not match the registered layout", "LayoutMismatch")
    extent = tuple(integer(m[k], k, 1, 2**31 - 1) for k in ("width", "height"))
    x, y, w, h = rect([m["roi"][key] for key in ("x", "y", "width", "height")])
    depth = integer(m["sliceCount"], "sliceCount", 1)
    start = integer(m["slice"], "slice")
    require(x + w <= extent[0] and y + h <= extent[1] and start + depth <= m["depth"],
            "Capture bounds exceed texture", "InvalidFile")
    layer = start if layer is None else integer(layer, "slice")
    available(start <= layer < start + depth, "Slice not captured", "IncompleteCoverage")
    data = artifact.read()
    require(len(data) == stride * w * h * depth, "Texture size does not match the recorded ROI", "InvalidFile")
    raw = np.frombuffer(data, dtype).reshape(depth, h, w, channels)[layer - start]
    return Raster(raw, layout, (x, y), extent, artifact.name, layer)


def raster(bundle, frame, resource="final", at=None, layer=None, roi=None):
    if resource == "final":
        require(at is None and layer in (None, 0), "Final images have no checkpoint or slice selector")
        result = Raster(bundle.pixels(frame), "RGB8", (0, 0), (bundle.width, bundle.height), "final")
    else:
        require(not resource.endswith(".pathDiagnostics"), "Use trace to read mixed bitcast shader data")
        result = from_artifact(bundle.artifact(frame, resource, at), layer)
    return result.crop(roi)


def numbers(values):
    return [float(x) if np.isfinite(x) else None for x in values]


def statistics(image):
    values = image.values()
    channels = []
    for ch in range(values.shape[2]):
        v = values[..., ch]
        valid = v[np.isfinite(v)]
        channels.append({"finite": int(valid.size), "nan": int(np.isnan(v).sum()), "inf": int(np.isinf(v).sum()),
                         **({"min": float(valid.min()), "max": float(valid.max()), "mean": float(valid.mean(dtype=np.float64)),
                             "p01": float(np.percentile(valid, 1)), "p99": float(np.percentile(valid, 99))}
                            if valid.size else {})})
    return {**image.describe(), "channels": channels}


def normalize(arr, bounds=None):
    if bounds is None:
        lo, hi = float(arr.min()), float(arr.max())
        if hi == lo:
            return np.zeros_like(arr, dtype=np.float32)
    else:
        lo, hi = bounds
        require(finite(lo, "min") < finite(hi, "max"), "Display range must increase")
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def ramp(values):
    palette = np.array([[11, 17, 31], [25, 72, 139], [21, 180, 172], [245, 222, 91], [242, 88, 56], [255, 246, 242]],
                       dtype=np.float32) / 255
    mapped = np.clip(values, 0, 1) * (len(palette) - 1)
    low = mapped.astype(np.int32)
    high = np.minimum(low + 1, len(palette) - 1)
    return palette[low] + (palette[high] - palette[low]) * (mapped - low)[..., None]


def ids(values):
    word = values.astype(np.uint32)
    h = word ^ (word >> 16)
    h *= np.uint32(0x7feb352d)
    h ^= h >> 15
    h *= np.uint32(0x846ca68b)
    h ^= h >> 16
    return np.stack([((h >> shift) & 255) for shift in (0, 8, 16)], axis=-1).astype(np.float32) / 255


def linear_distance(image, camera, mode="auto"):
    if mode == "auto":
        suffix = image.name.rsplit(".", 1)[-1]
        mode = {"deviceDepth": "standard", "guideDepth": "standard", "depth": "reverse",
                "linearDepth": "linear", "guideLinearDepth": "linear"}.get(suffix)
    require(mode in ("standard", "reverse", "linear"), "Choose depth mode: standard, reverse, or linear")
    require(image.raw.shape[-1] == 1, "Depth requires one channel")
    z = image.values()[..., 0].astype(np.float64)
    if mode == "linear":
        require(not (z < 0).any(), "Expected positive linear distances")
        return z
    require(camera and not ((z < 0) | (z > 1)).any(), "Expected device depth in [0,1] and camera metadata")
    if mode == "standard":
        z = 1.0 - z
    near, far = camera["znear"], camera["zfar"]
    require(0 < near < far, "Invalid clip range")
    if camera["projection"] == "orthographic":
        return far - z * (far - near)
    return near * far / (near + z * (far - near))


def display(image, view="auto", exposure=0.0, bounds=None, camera=None, motion_scale=16.0, depth_mode="auto"):
    require(view in VIEWS, f"Unknown texture view {view}")
    require(-48 <= finite(exposure, "exposure") <= 48, "Exposure outside -48..48")
    data = image.values()
    invalid = ~np.isfinite(data).all(axis=-1)
    if view == "auto":
        if image.layout in UNORM:
            view = "rgb"
        elif data.dtype.kind in "iu":
            view = "id"
        elif data.shape[-1] >= 3:
            view = "linear"
        else:
            view = "heat"
    if view == "invalid":
        rgb = np.zeros((*data.shape[:2], 3), dtype=np.uint8)
        rgb[np.isinf(data).any(axis=-1)] = [255, 179, 0]
        rgb[np.isnan(data).any(axis=-1)] = [255, 0, 174]
        return rgb
    v = np.where(invalid[..., None], 0, data)
    if view in ("id", "visibility"):
        require(data.dtype.kind in "iu", "ID visualization requires integer storage")
        rgb = ids(v[..., 0] >> 7 if view == "visibility" else v[..., 0])
    elif view in ("motion", "length"):
        require(v.shape[-1] >= 2 and finite(motion_scale, "motionScale") > 0, "Expected motion XY and positive scale")
        xy = v[..., :2].astype(np.float64) * image.extent
        length = np.hypot(xy[..., 0], xy[..., 1]) / motion_scale
        if view == "length":
            rgb = ramp(length)
        else:
            hue = np.arctan2(xy[..., 1], xy[..., 0]) / (2 * np.pi)
            rgb = np.clip(np.abs(((hue[..., None] + [0, 2/3, 1/3]) % 1) * 6 - 3) - 1, 0, 1)
            rgb *= np.minimum(length[..., None], 1)
    elif view == "depth":
        distance = linear_distance(image, camera, depth_mode)
        distance = np.where(invalid | (distance == 0), camera["zfar"], distance)
        if bounds is None:
            # Use the same colors for a given camera distance across frames.
            bounds = (math.log(camera["znear"]), math.log(camera["zfar"]))
            rgb = ramp(1 - normalize(np.log(distance), bounds))
        else:
            rgb = ramp(1 - normalize(distance, bounds))
        rgb[distance >= camera["zfar"]] = 0
    elif view in ("normal", "normal01"):
        require(v.shape[-1] >= 3, "Normal visualization needs three channels")
        rgb = v[..., :3] * 0.5 + 0.5 if view == "normal" else v[..., :3].copy()
    elif view == "heat":
        rgb = ramp(normalize(v[..., 0], bounds))
    elif view in ("r", "g", "b", "a"):
        idx = "rgba".index(view)
        require(v.shape[-1] > idx, f"No channel {view}")
        value = normalize(v[..., idx], bounds) if bounds is not None else v[..., idx]
        rgb = np.repeat(value[..., None], 3, axis=-1)
    else:
        if v.shape[-1] == 1:
            rgb = np.repeat(v, 3, axis=-1)
        elif v.shape[-1] == 2:
            rgb = np.pad(v, ((0, 0), (0, 0), (0, 1)))
        else:
            rgb = v[..., :3]
        rgb = np.maximum(rgb.astype(np.float64) * (2.0**exposure), 0)
        if view == "linear":
            mapped = rgb / (1 + rgb)
            rgb = np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * mapped**(1 / 2.4) - 0.055)
        elif bounds is not None:
            rgb = normalize(rgb, bounds)
    rgb = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    rgb[invalid] = [255, 0, 174]
    return rgb


def png(array):
    data = BytesIO()
    Image.fromarray(array).save(data, format="PNG")
    return data.getvalue()


def export(bundle, frame, output, resource="final", at=None, layer=None, roi=None,
           view="auto", exposure=0.0, bounds=None, motion_scale=16.0, depth_mode="auto"):
    image = raster(bundle, frame, resource, at, layer, roi)
    suffix = Path(output).suffix.lower()
    require(suffix in (".png", ".npy", ".exr"), "Choose .png, .npy or .exr")
    if suffix != ".png":
        require(view == "auto" and not exposure and bounds is None, "View transforms apply only to PNG")
    if suffix == ".npy":
        buf = BytesIO()
        np.save(buf, image.raw, allow_pickle=False)
        content = buf.getvalue()
        encoding = "original storage and channel order"
    elif suffix == ".exr":
        try:
            import OpenEXR
        except ImportError as exc:
            raise Problem("DependencyMissing", "OpenEXR Python bindings required for EXR") from exc
        values = image.values()
        require(values.dtype.kind != "i", "Signed integer EXR would lose information. Use NPY.")
        channels = {c: np.ascontiguousarray(values[..., i]) for i, c in enumerate("RGBA"[:values.shape[-1]])}
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder) / "texture.exr"
            OpenEXR.File({}, channels).write(str(temp))
            content = temp.read_bytes()
        encoding = "numeric channels, RGB order, normalized UNORM"
    else:
        content = png(display(image, view, exposure, bounds, bundle.frame(frame)["camera"], motion_scale, depth_mode))
        encoding = f"preview/{view}"
    return {"output": write_new(output, content), "encoding": encoding, "statistics": statistics(image)}
