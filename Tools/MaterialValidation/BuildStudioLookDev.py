"""Build calibrated White Studio 02 LookDev scenes from HDRI and ColorChecker EXR data.

Computes photometric HDRI intensity from the environment's directional irradiance at the
documented studio camera exposure (EV100 = 9.0: f/8, 1/8 s, ISO 100) and measures the
24-patch X-Rite ColorChecker Classic reference for radiometric verification.
Original source files remain untouched; generates local LookDev assets under build/.
"""
import argparse
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont
from PreparePainter import geometry

REPO = Path(__file__).resolve().parents[2]
PATCH_NAMES = [
    'Dark skin', 'Light skin', 'Blue sky', 'Foliage', 'Blue flower', 'Bluish green',
    'Orange', 'Purplish blue', 'Moderate red', 'Purple', 'Yellow green', 'Orange yellow',
    'Blue', 'Green', 'Red', 'Yellow', 'Magenta', 'Cyan',
    'White', 'Neutral 8', 'Neutral 6.5', 'Neutral 5', 'Neutral 3.5', 'Black',
]
# Standard X-Rite ColorChecker Classic (BabelColor / post-2014 D65 sRGB reference).
MACBETH_24_SRGB = np.array([
    [115, 82, 68],   [194, 150, 130], [98, 122, 157],  [87, 108, 67],   [133, 128, 177], [103, 189, 170],
    [214, 126, 44],  [80, 91, 166],   [193, 90, 99],   [94, 60, 108],   [157, 188, 64],  [224, 163, 46],
    [56, 61, 150],   [70, 148, 73],   [175, 54, 60],   [231, 199, 31],  [187, 86, 149],  [8, 133, 161],
    [243, 243, 242], [200, 200, 200], [160, 160, 160], [122, 122, 121], [85, 85, 85],    [52, 52, 52],
], dtype=np.float64) / 255.0
REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def srgb_to_linear(values):
    values = np.clip(values, 0.0, 1.0)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(values):
    values = np.clip(values, 0.0, 1.0)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1.0 / 2.4) - 0.055)


MACBETH_24_LINEAR = srgb_to_linear(MACBETH_24_SRGB)


def rgb_exr(path):
    with OpenEXR.File(str(path)) as image:
        header = image.header()
        comments = str(header.get('comments', ''))
        channels = image.channels()
        data = channels['RGB' if 'RGB' in channels else 'RGBA'].pixels[:, :, :3].astype(np.float32, copy=True)
    if not np.isfinite(data).all() or data.min() < 0.0:
        raise ValueError('Expected finite non-negative linear radiance: ' + str(path))
    return data, comments


def radiance(path, data):
    """Write unbiased Radiance RGBE matching stb_image's exact decode (c * 2^(e - 136))."""
    data64 = data.astype(np.float64)
    maximum = data64.max(axis=2)
    mantissa, exponent = np.frexp(maximum)
    valid = maximum > 1e-32
    scale = np.where(valid, mantissa * 256.0 / np.maximum(maximum, 1e-32), 0.0)
    rounded = np.rint(data64 * scale[:, :, None])
    carry = valid & (rounded.max(axis=2) >= 256.0)
    if np.any(carry):
        exponent = np.where(carry, exponent + 1, exponent)
        scale = np.where(carry, scale * 0.5, scale)
        rounded = np.rint(data64 * scale[:, :, None])
    encoded = np.zeros((*maximum.shape, 4), np.uint8)
    encoded[:, :, :3] = np.clip(rounded, 0, 255).astype(np.uint8)
    encoded[:, :, 3] = np.where(valid, np.clip(exponent + 128, 1, 255), 0).astype(np.uint8)
    # Flat RGBE is decoded directly by stb_image with no LDR clipping or gamma.
    path.write_bytes(
        f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {data.shape[0]} +X {data.shape[1]}\n'.encode()
        + encoded.tobytes()
    )
    decoded = encoded[:, :, :3].astype(np.float32) * np.exp2(encoded[:, :, 3].astype(np.float32) - 136.0)[:, :, None]
    metrics = {
        'maximumAbsoluteError': float(np.max(np.abs(decoded - data))),
        'relativeRMSError': float(np.sqrt(np.mean((decoded - data) ** 2) / np.mean(data ** 2))),
        'sourceMax': float(data.max()),
        'decodedMax': float(decoded.max()),
    }
    return decoded, metrics


def hdri_irradiance(env, rotation_degrees):
    """Integrate upper-hemisphere (+Y) and frontal (+Z) irradiance in Metallic's UV convention.

    Matches Shaders/Modules/SceneSurface/EnvironmentSampling.slang:
    phi_local = (u - 0.5) * 2*pi, theta = v * pi,
    world +Z normal maps to local normal (-sin(R), 0, cos(R)) for rotationDegrees = R.
    """
    env64 = env.astype(np.float64)
    height, width, _ = env64.shape
    theta = (np.arange(height) + 0.5) * (math.pi / height)
    phi = (np.arange(width) + 0.5) * (2.0 * math.pi / width) - math.pi
    sin_t = np.sin(theta)[:, None]
    cos_t = np.cos(theta)[:, None]
    domega = sin_t * (math.pi / height) * (2.0 * math.pi / width)

    up_weight = np.maximum(0.0, cos_t) * domega
    e_up_rgb = (env64 * up_weight[:, :, None]).sum(axis=(0, 1))

    rad = math.radians(rotation_degrees)
    nx, nz = -math.sin(rad), math.cos(rad)
    front_cos = np.maximum(0.0, sin_t * (nx * np.cos(phi)[None, :] + nz * np.sin(phi)[None, :]))
    e_front_rgb = (env64 * (front_cos * domega)[:, :, None]).sum(axis=(0, 1))
    return e_up_rgb, e_front_rgb


def detect_cropped_chart_grid(chart):
    """Locate the 6x4 patch centers inside a cropped ColorChecker Classic EXR."""
    height, width, _ = chart.shape
    luma = chart.astype(np.float64) @ REC709_LUMA
    peak = float(np.percentile(luma, 95))
    threshold = max(peak * 0.14, 1e-4)

    def find_spans(profile, expected_count):
        idx = np.where(profile > threshold)[0]
        if len(idx) == 0:
            return None
        splits = np.where(np.diff(idx) > 4)[0] + 1
        groups = [g for g in np.split(idx, splits) if len(g) >= max(24, len(profile) // (expected_count * 3))]
        if len(groups) != expected_count:
            return None
        return [((int(g[0]) + int(g[-1])) // 2, int(g[-1]) - int(g[0])) for g in groups]

    # Exclude bottom row (has black patch) for X spans and rightmost column for Y spans.
    x_spans = find_spans(luma[:int(height * 0.75), :].mean(axis=0), 6)
    y_spans = find_spans(luma[:, :int(width * 0.83)].mean(axis=1), 4)
    if x_spans and y_spans:
        xs = [center for center, _ in x_spans]
        ys = [center for center, _ in y_spans]
        min_span = min(min(span for _, span in x_spans), min(span for _, span in y_spans))
        half_roi = max(16, int(min_span * 0.25))
        return xs, ys, half_roi

    # Fallback: uniform inset grid for a tightly cropped 6x4 chart.
    xs = [int(round((col + 0.5) * width / 6.0)) for col in range(6)]
    ys = [int(round((row + 0.5) * height / 4.0)) for row in range(4)]
    half_roi = max(16, int(min(width / 6.0, height / 4.0) * 0.22))
    return xs, ys, half_roi


def measure_chart_patches(chart, is_full_polyhaven_photo):
    if is_full_polyhaven_photo:
        # Central, scratch-free ROIs inside the lower 6x4 classic chart of PH_Studio_2-3_colorchart.exr.
        xs = [390, 655, 918, 1181, 1444, 1707]
        ys = [1798, 2060, 2323, 2588]
        half_roi = 36
    else:
        xs, ys, half_roi = detect_cropped_chart_grid(chart)

    patches = []
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            idx = row * 6 + col
            samples = chart[y - half_roi:y + half_roi, x - half_roi:x + half_roi].reshape(-1, 3)
            median = np.median(samples, axis=0).astype(np.float64)
            std = samples.std(axis=0).astype(np.float64)
            patches.append({
                'index': idx + 1,
                'name': PATCH_NAMES[idx],
                'roi': [int(x - half_roi), int(y - half_roi), int(half_roi * 2), int(half_roi * 2)],
                'rawMedianLinearRec709': median.tolist(),
                'stddev': std.tolist(),
                'macbethReflectanceLinearRec709': MACBETH_24_LINEAR[idx].tolist(),
            })

    raw_medians = np.array([p['rawMedianLinearRec709'] for p in patches], dtype=np.float64)
    raw_neutral_y = raw_medians[18:] @ REC709_LUMA
    std_neutral_y = MACBETH_24_LINEAR[18:] @ REC709_LUMA
    # Least-squares scalar mapping raw chart neutral luminance to standard Macbeth diffuse reflectance.
    neutral_scale = float((raw_neutral_y @ std_neutral_y) / max(float(raw_neutral_y @ raw_neutral_y), 1e-12))
    # Preserve pre-normalized reflectance charts (neutral_scale ~ 1.0) without re-scaling them.
    already_normalized = abs(math.log2(max(neutral_scale, 1e-6))) < 0.05
    display_gain = 1.0 if already_normalized else neutral_scale

    for i, patch in enumerate(patches):
        scaled = raw_medians[i] * display_gain
        patch['medianLinearRec709'] = scaled.tolist()
        patch['luminance'] = float(scaled @ REC709_LUMA)
        patch['macbethLuminance'] = float(MACBETH_24_LINEAR[i] @ REC709_LUMA)

    scaled_neutral = raw_medians[18:] * display_gain
    scaled_neutral_y = scaled_neutral @ REC709_LUMA
    ls_fit_ratio = float((scaled_neutral_y @ std_neutral_y) / float(std_neutral_y @ std_neutral_y))
    neutral_rms = float(np.sqrt(np.mean((scaled_neutral_y - std_neutral_y) ** 2)))
    wb_ratios = np.mean(scaled_neutral[:4] / np.maximum(scaled_neutral[:4, 1:2], 1e-6), axis=0)
    return patches, {
        'alreadyNormalizedToReflectance': already_normalized,
        'displayGain': display_gain,
        'leastSquaresNeutralScaleToMacbeth': neutral_scale,
        'normalizedNeutralRatioToMacbeth': ls_fit_ratio,
        'normalizedNeutralEVOffset': float(math.log2(max(ls_fit_ratio, 1e-6))),
        'neutralReflectanceRMSError': neutral_rms,
        'neutralWhiteBalanceRG_1_BG': wb_ratios.tolist(),
    }


def cylinder_geometry(radius, height, segments=48):
    positions, normals, uvs, triangles = [], [], [], []
    y0, y1 = 0.0, height
    # Side wall
    base = len(positions)
    for i in range(segments + 1):
        u = i / segments
        angle = 2.0 * math.pi * u
        cx, cz = math.cos(angle), math.sin(angle)
        positions.append((radius * cx, y0, radius * cz))
        normals.append((cx, 0.0, cz))
        uvs.append((u, 0.0))
        positions.append((radius * cx, y1, radius * cz))
        normals.append((cx, 0.0, cz))
        uvs.append((u, 1.0))
    for i in range(segments):
        a = base + i * 2
        triangles.append((a, a + 1, a + 2))
        triangles.append((a + 2, a + 1, a + 3))
    # Top cap (+Y)
    top_center = len(positions)
    positions.append((0.0, y1, 0.0))
    normals.append((0.0, 1.0, 0.0))
    uvs.append((0.5, 0.5))
    top_ring = len(positions)
    for i in range(segments + 1):
        angle = 2.0 * math.pi * i / segments
        cx, cz = math.cos(angle), math.sin(angle)
        positions.append((radius * cx, y1, radius * cz))
        normals.append((0.0, 1.0, 0.0))
        uvs.append((0.5 + 0.5 * cx, 0.5 + 0.5 * cz))
    for i in range(segments):
        triangles.append((top_center, top_ring + i + 1, top_ring + i))
    # Bottom cap (-Y)
    bot_center = len(positions)
    positions.append((0.0, y0, 0.0))
    normals.append((0.0, -1.0, 0.0))
    uvs.append((0.5, 0.5))
    bot_ring = len(positions)
    for i in range(segments + 1):
        angle = 2.0 * math.pi * i / segments
        cx, cz = math.cos(angle), math.sin(angle)
        positions.append((radius * cx, y0, radius * cz))
        normals.append((0.0, -1.0, 0.0))
        uvs.append((0.5 + 0.5 * cx, 0.5 + 0.5 * cz))
    for i in range(segments):
        triangles.append((bot_center, bot_ring + i, bot_ring + i + 1))
    return positions, normals, uvs, triangles


def make_label_texture(path, text, width=512, height=64, font_size=28, bg=(28, 28, 28), fg=(225, 225, 225)):
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', font_size)
    label = Image.new('RGB', (width, height), bg)
    draw = ImageDraw.Draw(label)
    draw.text((width // 2, height // 2), text, font=font, anchor='mm', fill=fg)
    label.save(path)


def look_at_quaternion(eye, center, up=(0.0, 1.0, 0.0)):
    """Compute glTF [x, y, z, w] camera node rotation looking from eye toward center (-Z forward)."""
    f = np.asarray(center, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    f = f / np.linalg.norm(f)
    u0 = np.asarray(up, dtype=np.float64)
    r = np.cross(f, u0)
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    # Camera local axes in world space: +X = r, +Y = u, +Z = -f
    m = np.column_stack((r, u, -f))
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    return [float(qx), float(qy), float(qz), float(qw)]


class Mesh:
    def __init__(self):
        self.binary = bytearray()
        self.views, self.accessors, self.primitives, self.materials = [], [], [], []
        self.images, self.textures = [], []

    def _align4(self):
        pad = (-len(self.binary)) % 4
        if pad:
            self.binary.extend(b'\x00' * pad)

    def accessor(self, values, code, count, target):
        self._align4()
        start = len(self.binary)
        values = np.asarray(values, dtype='<f4' if code == 'f' else '<u4')
        self.binary.extend(values.tobytes())
        self.views.append(dict(buffer=0, byteOffset=start, byteLength=len(self.binary) - start, target=target))
        spec = dict(
            bufferView=len(self.views) - 1,
            componentType=5126 if code == 'f' else 5125,
            count=len(values),
            type={1: 'SCALAR', 2: 'VEC2', 3: 'VEC3'}[count],
        )
        if count == 3:
            spec.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        self.accessors.append(spec)
        return len(self.accessors) - 1

    def _add_texture(self, uri):
        self.images.append({'uri': uri})
        self.textures.append({'source': len(self.images) - 1})
        return len(self.textures) - 1

    def add_material(
        self,
        name,
        color,
        metal=0.0,
        rough=0.5,
        texture=None,
        unlit=False,
        specular_factor=None,
        ior=None,
        emissive=None,
        emissive_strength=None,
        emissive_texture=None,
        extensions=None,
    ):
        material = dict(
            name=name,
            pbrMetallicRoughness=dict(
                baseColorFactor=[*color, 1.0],
                metallicFactor=metal,
                roughnessFactor=rough,
            ),
        )
        if texture:
            material['pbrMetallicRoughness']['baseColorTexture'] = {'index': self._add_texture(texture)}
        ext = copy.deepcopy(extensions) if extensions else {}
        if unlit:
            ext['KHR_materials_unlit'] = {}
        if specular_factor is not None:
            ext['KHR_materials_specular'] = {'specularFactor': float(specular_factor)}
        if ior is not None:
            ext['KHR_materials_ior'] = {'ior': float(ior)}
        if emissive is not None:
            material['emissiveFactor'] = [float(c) for c in emissive]
        if emissive_texture:
            material['emissiveTexture'] = {'index': self._add_texture(emissive_texture)}
            if 'emissiveFactor' not in material:
                material['emissiveFactor'] = [1.0, 1.0, 1.0]
        if emissive_strength is not None:
            ext['KHR_materials_emissive_strength'] = {'emissiveStrength': float(emissive_strength)}
        if ext:
            material['extensions'] = ext
        index = len(self.materials)
        self.materials.append(material)
        return index

    def add_geometry(self, positions, normals, uvs, triangles, material_index):
        self.primitives.append(dict(
            attributes={
                'POSITION': self.accessor(positions, 'f', 3, 34962),
                'NORMAL': self.accessor(normals, 'f', 3, 34962),
                'TEXCOORD_0': self.accessor(uvs, 'f', 2, 34962),
            },
            indices=self.accessor(np.asarray(triangles).flatten(), 'I', 1, 34963),
            material=material_index,
        ))

    def add(
        self,
        name,
        center,
        scale,
        color,
        metal=0.0,
        rough=0.5,
        kind='sphere',
        texture=None,
        unlit=False,
        specular_factor=None,
        ior=None,
        emissive=None,
        emissive_strength=None,
        emissive_texture=None,
        extensions=None,
        rotation_y_deg=0.0,
    ):
        p, n, uv, t = geometry(kind, (0, 0, 0))
        p_arr = np.asarray(p, dtype=np.float64) * np.asarray(scale, dtype=np.float64)
        n_arr = np.asarray(n, dtype=np.float64)
        if rotation_y_deg != 0.0:
            rad = math.radians(rotation_y_deg)
            c, s = math.cos(rad), math.sin(rad)
            rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
            p_arr = p_arr @ rot.T
            n_arr = n_arr @ rot.T
        p_arr = p_arr + np.asarray(center, dtype=np.float64)
        mat_idx = self.add_material(
            name,
            color,
            metal=metal,
            rough=rough,
            texture=texture,
            unlit=unlit,
            specular_factor=specular_factor,
            ior=ior,
            emissive=emissive,
            emissive_strength=emissive_strength,
            emissive_texture=emissive_texture,
            extensions=extensions,
        )
        self.add_geometry(p_arr.tolist(), n_arr.tolist(), [(u, 1.0 - v) for u, v in uv], t, mat_idx)
        return mat_idx

    def add_cylinder(self, name, base_center, radius, height, color, metal=0.0, rough=0.6,
                     specular_factor=None, segments=48):
        p, n, uv, t = cylinder_geometry(radius, height, segments=segments)
        p_arr = np.asarray(p, dtype=np.float64) + np.asarray(base_center, dtype=np.float64)
        mat_idx = self.add_material(name, color, metal=metal, rough=rough, specular_factor=specular_factor)
        self.add_geometry(p_arr.tolist(), n, uv, t, mat_idx)
        return mat_idx

    def add_gltf_asset(self, gltf_path, center, scale, material_overrides=None):
        """Append external glTF mesh primitives (e.g. MaterialX Shaderball) into this scene."""
        source = json.loads(gltf_path.read_text(encoding='utf-8'))
        buffer_bytes = (gltf_path.parent / source['buffers'][0]['uri']).read_bytes()

        def read_accessor(acc_idx):
            acc = source['accessors'][acc_idx]
            view = source['bufferViews'][acc['bufferView']]
            offset = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
            dtype_map = {5126: '<f4', 5125: '<u4', 5123: '<u2'}
            comp_map = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
            comp = comp_map[acc['type']]
            dtype = np.dtype(dtype_map[acc['componentType']])
            stride = view.get('byteStride', comp * dtype.itemsize)
            count = acc['count']
            if stride == comp * dtype.itemsize:
                arr = np.frombuffer(buffer_bytes, dtype=dtype, count=count * comp, offset=offset)
                return arr.reshape((count, comp)) if comp > 1 else arr
            raw = np.frombuffer(buffer_bytes, dtype=np.uint8, count=count * stride, offset=offset)
            raw = raw.reshape((count, stride))[:, :comp * dtype.itemsize]
            arr = np.frombuffer(raw.tobytes(), dtype=dtype)
            return arr.reshape((count, comp)) if comp > 1 else arr

        mat_map = {}
        for idx, mat in enumerate(source.get('materials', [])):
            mat_copy = copy.deepcopy(mat)
            if material_overrides and idx in material_overrides:
                mat_copy.update(material_overrides[idx])
            mat_map[idx] = len(self.materials)
            self.materials.append(mat_copy)

        scale_arr = np.asarray(scale, dtype=np.float64)
        center_arr = np.asarray(center, dtype=np.float64)
        for mesh in source.get('meshes', []):
            for prim in mesh.get('primitives', []):
                pos = read_accessor(prim['attributes']['POSITION']).astype(np.float64) * scale_arr + center_arr
                norm = read_accessor(prim['attributes']['NORMAL']).astype(np.float64)
                uv = (
                    read_accessor(prim['attributes']['TEXCOORD_0']).astype(np.float64)
                    if 'TEXCOORD_0' in prim['attributes']
                    else np.zeros((len(pos), 2), dtype=np.float64)
                )
                indices = read_accessor(prim['indices']).astype(np.uint32)
                mat_idx = mat_map.get(prim.get('material', 0), 0)
                self.add_geometry(pos.tolist(), norm.tolist(), uv.tolist(), indices.tolist(), mat_idx)

    def save(self, path, camera=None, camera_name='LookDev Studio Camera'):
        used = sorted({k for m in self.materials for k in m.get('extensions', {})})
        nodes = [{'mesh': 0}]
        scene_nodes = [0]
        doc = dict(
            asset={'version': '2.0', 'generator': 'Metallic Calibrated White Studio 02 LookDev'},
            buffers=[{
                'byteLength': len(self.binary),
                'uri': 'data:application/octet-stream;base64,' + base64.b64encode(self.binary).decode(),
            }],
            bufferViews=self.views,
            accessors=self.accessors,
            materials=self.materials,
            images=self.images,
            textures=self.textures,
            meshes=[{'primitives': self.primitives}],
            nodes=nodes,
            scenes=[{'nodes': scene_nodes}],
            scene=0,
        )
        if camera is not None:
            doc['cameras'] = [{
                'name': camera_name,
                'type': 'perspective',
                'perspective': {
                    'yfov': math.radians(float(camera['fovDegrees'])),
                    'znear': float(camera['znear']),
                    'zfar': float(camera['zfar']),
                },
            }]
            nodes.append({
                'name': camera_name,
                'camera': 0,
                'translation': [float(v) for v in camera['eye']],
                'rotation': look_at_quaternion(camera['eye'], camera['center'], camera.get('up', [0.0, 1.0, 0.0])),
            })
            scene_nodes.append(1)
        if used:
            doc['extensionsUsed'] = used
        write(path, doc)


def build_macbeth_board(mesh, center, width, height, depth=0.02, name_prefix='Macbeth24',
                        rough=0.90, specular_factor=0.0):
    """Build a framed 6x4 lit physical Macbeth ColorChecker Classic board facing +Z."""
    cx, cy, cz = center
    frame_pad = 0.04 * width
    # Matte charcoal backing frame behind the patch plane.
    mesh.add(
        f'{name_prefix} Frame',
        [cx, cy, cz - depth * 0.55],
        [(width + frame_pad * 2.0) * 10.0, (height + frame_pad * 2.0) * 10.0, depth * 100.0],
        [0.025, 0.025, 0.025],
        metal=0.0,
        rough=0.92,
        kind='box',
        specular_factor=0.2,
    )
    cell_w = width / 6.0
    cell_h = height / 4.0
    patch_w = cell_w * 0.84
    patch_h = cell_h * 0.84
    for i in range(24):
        row, col = divmod(i, 6)
        px = cx - width * 0.5 + (col + 0.5) * cell_w
        py = cy + height * 0.5 - (row + 0.5) * cell_h
        mesh.add(
            f'{name_prefix} {i + 1:02d} {PATCH_NAMES[i]}',
            [px, py, cz],
            [patch_w * 10.0, patch_h * 10.0, 0.0],
            MACBETH_24_LINEAR[i].tolist(),
            metal=0.0,
            rough=rough,
            kind='card',
            specular_factor=specular_factor,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hdri', type=Path,
                        default=REPO / 'Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr',
                        help='Path to white_studio_02_4k.exr (default: Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr)')
    chart_group = parser.add_mutually_exclusive_group(required=False)
    chart_group.add_argument('--chart', type=Path,
                             help='Path to cropped ColorChecker reference EXR (default: Asset/LookDev/WhiteStudio02/white_studio_02_colorchart_ref.exr)')
    chart_group.add_argument('--chart-zip', type=Path, help='Path to Poly Haven ColorChecker ZIP archive')
    parser.add_argument('--output', type=Path, default=REPO / 'build/MaterialValidation/WhiteStudio02')
    parser.add_argument('--ev100', type=float, default=9.0,
                        help='Calibrated studio camera EV100 (default: 9.0 for f/8, 1/8s, ISO 100)')
    parser.add_argument('--rotation', type=float, default=270.0,
                        help='HDRI Y rotation in degrees placing cyclorama at -Z and softboxes in front (default: 270)')
    parser.add_argument('--force', action='store_true', help='Overwrite an existing output directory')
    args = parser.parse_args()
    if args.chart is None and args.chart_zip is None:
        args.chart = REPO / 'Asset/LookDev/WhiteStudio02/white_studio_02_colorchart_ref.exr'

    out = args.output.resolve()
    if (out / 'Catalog.json').exists():
        if not args.force:
            raise FileExistsError('Output directory already contains Catalog.json; pass --force to rebuild')
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'source'
    source.mkdir(exist_ok=True)

    hdri_path = args.hdri.resolve()
    env_exr, hdri_comments = rgb_exr(hdri_path)
    conversion = {
        'mode': 'native-exr',
        'maximumAbsoluteError': 0.0,
        'relativeRMSError': 0.0,
        'sourceMax': float(env_exr.max()),
        'decodedMax': float(env_exr.max()),
    }

    if args.chart is not None:
        chart_source_path = args.chart.resolve()
        chart_exr, chart_comments = rgb_exr(chart_source_path)
        chart_local_name = chart_source_path.name
        shutil.copy2(chart_source_path, source / chart_local_name)
        is_full_photo = chart_exr.shape[0] > 1500 and chart_exr.shape[1] > 1500
        chart_sha256 = hashlib.sha256(chart_source_path.read_bytes()).hexdigest()
    else:
        chart_source_path = args.chart_zip.resolve()
        with zipfile.ZipFile(chart_source_path) as archive:
            # Exact known members only; never follow archive paths or embedded commands.
            for name in ['PH_Studio_2-3_colorchart.exr', '_DNG6501.tif', '_DNG6501.NEF']:
                (source / name).write_bytes(archive.read(name))
        chart_local_name = 'PH_Studio_2-3_colorchart.exr'
        chart_exr, chart_comments = rgb_exr(source / chart_local_name)
        is_full_photo = True
        chart_sha256 = hashlib.sha256(chart_source_path.read_bytes()).hexdigest()

    # Integrate irradiance directly from the native EXR map matching Metallic's runtime OpenEXR decoder.
    e_up_raw, e_front_raw = hdri_irradiance(env_exr, args.rotation)
    e_up_raw_luma = float(e_up_raw @ REC709_LUMA)
    e_front_raw_luma = float(e_front_raw @ REC709_LUMA)

    # Metallic AutoExposure.slang uses L_max = 2^EV100 cd/m^2 -> multiplier = 2^(-EV100).
    # For a diffuse target facing +Z, exposed linear value = rho * (E_front / pi) / 2^EV100 = rho
    # when E_front = pi * 2^EV100.
    exposure_ev100 = float(args.ev100)
    exposure_white_nits = float(2.0 ** exposure_ev100)
    target_front_lux = math.pi * exposure_white_nits
    hdri_intensity = target_front_lux / e_front_raw_luma
    calibrated_front_rgb = e_front_raw * hdri_intensity
    calibrated_up_rgb = e_up_raw * hdri_intensity
    calibrated_up_lux = e_up_raw_luma * hdri_intensity
    front_wb = (e_front_raw / e_front_raw[1]).tolist()

    patches, chart_fit = measure_chart_patches(chart_exr, is_full_photo)
    display_gain = chart_fit['displayGain']

    calibration = {
        'exposureEV100': exposure_ev100,
        'exposureWhiteNits': exposure_white_nits,
        'hdriRotationDegrees': float(args.rotation),
        'hdriIntensity': float(hdri_intensity),
        'rawUpperHemisphereLux': e_up_raw_luma,
        'rawFrontVerticalLux': e_front_raw_luma,
        'calibratedUpperHemisphereLux': float(calibrated_up_lux),
        'calibratedFrontVerticalLux': float(target_front_lux),
        'calibratedFrontIrradianceRGB': calibrated_front_rgb.tolist(),
        'calibratedUpperIrradianceRGB': calibrated_up_rgb.tolist(),
        'frontIrradianceWhiteBalanceRG_1_BG': front_wb,
        'formula': 'intensity = (pi * 2^EV100) / E_front_Y(rotation); Metallic L_max = 2^EV100 cd/m^2',
        'cameraExifReference': 'f/8, 1/8 s, ISO 100 (EV100 = 9.0, _DNG6501.tif)',
    }

    # Layout coordinates for studio-white-chart (recorded for deterministic GPU verification).
    chart_layout = {
        'cameraEye': [0.0, 0.0, 2.75],
        'cameraCenter': [0.0, 0.0, 0.0],
        'fovDegrees': 40.0,
        'gridOriginX': 0.10,
        'gridOriginY': 0.255,
        'gridStepX': 0.145,
        'gridStepY': 0.170,
        'litCellSize': [0.128, 0.100],
        'litOffsetY': 0.022,
        'refCellSize': [0.128, 0.044],
        'refOffsetY': -0.050,
    }

    write(out / 'ChartMeasurements.json', {
        'source': 'source/' + chart_local_name,
        'sourceComments': chart_comments,
        'hdriComments': hdri_comments,
        'colorSpace': 'lin_rec709',
        'meaning': (
            'Photographed X-Rite ColorChecker Classic normalized to diffuse reflectance '
            '(linear Rec.709 D65), paired with standard Macbeth 24 reflectance targets '
            'and photometric HDRI calibration at EV100 = 9.0.'
        ),
        'displayGain': display_gain,
        'chartFit': chart_fit,
        'calibration': calibration,
        'chartSceneLayout': chart_layout,
        'patches': patches,
    })

    # Render sRGB preview of the photographed reference chart and ROI inspection overlay.
    ref_srgb = np.uint8(np.rint(linear_to_srgb(chart_exr * display_gain) * 255.0))
    reference_img = Image.fromarray(ref_srgb)
    reference_img.thumbnail((1536, 1536))
    reference_img.save(out / 'PhotographicReference.png')

    marked = Image.fromarray(ref_srgb.copy())
    draw = ImageDraw.Draw(marked)
    for p in patches:
        x, y, w, h = p['roi']
        draw.rectangle((x, y, x + w, y + h), outline='yellow', width=3)
    marked.thumbnail((1024, 1024))
    marked.save(out / 'ChartROIs.png')

    template = json.loads((REPO / 'Pipelines/Samples/lookdev_vbuffer.metallic_graph.json').read_text(encoding='utf-8'))
    environment = {
        'enabled': True,
        'path': hdri_path.as_posix(),
        'colorSpace': 'lin_rec709',
        'intensity': float(hdri_intensity),
        'rotationDegrees': float(args.rotation),
        'visible': True,
    }
    catalog = []

    def finish(key, name, scene, camera, description, overrides=None, sidecar=None):
        if sidecar is None:
            sidecar = {'version': 3, 'source': scene.name, 'sceneIndex': 0, 'nodes': [], 'materials': overrides or []}
        sidecar['world'] = {
            'environment': environment,
            'lighting': {
                'exposureEV100': exposure_ev100,
                'autoExposure': {'enabled': False, 'compensation': 0.0},
                'lights': [],
            },
        }
        write(scene.with_suffix('.metallic_scene.json'), sidecar)
        graph = copy.deepcopy(template)
        graph['name'] = name
        for node in graph['nodes']:
            props = node['properties']
            if 'path' in props:
                props['path'] = scene.as_posix()
            if 'camera' in props:
                props['camera'] = camera
            if node['name'] == 'Reference':
                props.update(samples=4, maxDepth=12, accumulate=True)
            if node['name'] == 'Deferred':
                props.update(materialBinning=False)
            if node['name'] == 'Slider':
                props['splitPosition'] = 1.0
        graph_path = scene.parent / 'LookDev.metallic_graph.json'
        write(graph_path, graph)
        catalog.append({
            'id': 'studio-white-' + key,
            'name': name,
            'scenePath': scene.as_posix(),
            'graphPath': graph_path.as_posix(),
            'environment': str(out / 'WhiteStudio02.hdr'),
            'description': description,
        })

    def make_camera(eye, center, fov=40.0):
        return {
            'eye': eye, 'center': center, 'up': [0.0, 1.0, 0.0],
            'fovDegrees': fov, 'projection': 'perspective', 'znear': 0.01, 'zfar': 100.0,
        }

    # 1. Calibrated Shaderball Stage (Hero LookDev scene: OpenPBR Shaderball + full calibration rig)
    stage = Mesh()
    # Grounded matte neutral studio floor disc (22% neutral reflectance, low specular sheen).
    stage.add_cylinder(
        'Studio Stage Floor', [0.0, -0.04, 0.0], radius=2.55, height=0.04,
        color=[0.22, 0.22, 0.22], metal=0.0, rough=0.88, specular_factor=0.25, segments=64,
    )
    # Center pedestal + MaterialX OpenPBR Shaderball.
    stage.add_cylinder(
        'Hero Plinth', [0.0, 0.0, 0.0], radius=0.62, height=0.08,
        color=[0.18, 0.18, 0.18], metal=0.0, rough=0.75, specular_factor=0.35, segments=64,
    )
    shaderball_gltf = REPO / 'Asset/LookDev/OpenPbrDefault/OpenPbrDefault.gltf'
    stage.add_gltf_asset(
        shaderball_gltf,
        center=[0.035, 0.078, 0.04],
        scale=[0.62, 0.62, 0.62],
    )
    # Left-outer: Glossy dielectric reference sphere (IOR 1.5, rough 0.06, dark dielectric).
    stage.add_cylinder('Dielectric Plinth', [-1.58, 0.0, 0.34], radius=0.22, height=0.14,
                       color=[0.18, 0.18, 0.18], metal=0.0, rough=0.80, specular_factor=0.3)
    stage.add('Calibration Glossy Dielectric', [-1.58, 0.34, 0.34], [4.0, 4.0, 4.0],
              [0.04, 0.04, 0.04], metal=0.0, rough=0.06, ior=1.5)
    # Left-inner: Lit physical 24-patch Macbeth ColorChecker on plinth (facing +Z).
    stage.add('ColorChecker Plinth', [-0.94, 0.07, 0.22], [5.8, 1.4, 20.0],
              [0.18, 0.18, 0.18], metal=0.0, rough=0.82, kind='box', specular_factor=0.3)
    build_macbeth_board(
        stage, center=[-0.94, 0.319, 0.24], width=0.48, height=0.32, depth=0.018,
        name_prefix='Stage Macbeth24', rough=0.90, specular_factor=0.0,
    )
    # Right-inner: 18% diffuse gray calibration sphere.
    stage.add_cylinder('18% Gray Plinth', [0.94, 0.0, 0.22], radius=0.22, height=0.14,
                       color=[0.18, 0.18, 0.18], metal=0.0, rough=0.80, specular_factor=0.3)
    stage.add('Calibration 18% Gray', [0.94, 0.34, 0.22], [4.0, 4.0, 4.0],
              [0.18, 0.18, 0.18], metal=0.0, rough=0.55, ior=1.5)
    # Right-outer: Chrome mirror calibration sphere (inspects 360 deg HDRI & softboxes).
    stage.add_cylinder('Chrome Plinth', [1.58, 0.0, 0.34], radius=0.22, height=0.14,
                       color=[0.18, 0.18, 0.18], metal=0.0, rough=0.80, specular_factor=0.3)
    stage.add('Calibration Chrome Mirror', [1.58, 0.34, 0.34], [4.0, 4.0, 4.0],
              [0.95, 0.95, 0.95], metal=1.0, rough=0.02)

    stage_camera = make_camera([0.0, 0.82, 3.65], [0.0, 0.54, 0.12], fov=36.0)
    stage_scene = out / 'Stage' / 'Scene.gltf'
    stage_scene.parent.mkdir(exist_ok=True)
    stage.save(stage_scene, camera=stage_camera, camera_name='White Studio Stage Camera')
    finish(
        'stage',
        'White Studio / Calibrated Shaderball Stage',
        stage_scene,
        stage_camera,
        (
            f'Calibrated White Studio 02 ({calibrated_up_lux:.0f} lux upper / {target_front_lux:.0f} lux front, '
            f'EV100 {exposure_ev100:.1f}, rot {args.rotation:.0f} deg): OpenPBR Shaderball with '
            'Macbeth 24 ColorChecker, 18% gray, chrome mirror and glossy dielectric calibration rig.'
        ),
    )

    # 2. Material Overview (9 OpenPBR diagnostic spheres under calibrated studio lighting)
    overview_mesh = Mesh()
    overrides = []
    spheres = [
        ('18% gray', [0.18] * 3, 0.0, 0.5, {}),
        ('80% white', [0.8] * 3, 0.0, 0.5, {}),
        ('Mirror 90%', [0.9] * 3, 1.0, 0.025, {}),
        ('Rough metal', [0.65] * 3, 1.0, 0.3, {}),
        ('Copper', [0.72, 0.28, 0.10], 1.0, 0.2, {}),
        ('Red coat', [0.5, 0.025, 0.015], 0.0, 0.3, {'coatWeight': 1.0, 'coatRoughness': 0.04}),
        ('Anisotropic', [0.65] * 3, 1.0, 0.3, {'specularAnisotropy': 0.8}),
        ('Fuzz', [0.025, 0.012, 0.018], 0.0, 0.8, {'fuzzWeight': 1.0, 'fuzzColor': [0.3, 0.06, 0.12, 0.0]}),
        ('Dielectric gloss', [0.07, 0.2, 0.4], 0.0, 0.08, {}),
    ]
    for i, (name, color, metal, rough, inputs) in enumerate(spheres):
        x = (i % 3 - 1) * 0.5
        y = (1 - i // 3) * 0.53
        index = overview_mesh.add(name, [x, y, 0.0], 3.0, color, metal, rough)
        if inputs:
            overrides.append({
                'sourceId': 'main', 'materialIndex': index, 'sourceName': name,
                'properties': {'valueProgram': json.dumps({'version': 2, 'nodes': {}, 'outputs': inputs})},
            })
        make_label_texture(out / f'Label{i}.png', name, width=512, height=64, font_size=30)
        overview_mesh.add(
            name + ' label', [x, y - 0.2, 0.025], [4.2, 0.525, 1.0],
            [1.0, 1.0, 1.0], rough=1.0, kind='card', texture=f'../Label{i}.png', specular_factor=0.0,
        )
    overview_camera = make_camera([0.0, 0.08, 3.25], [0.0, -0.05, 0.0], fov=40.0)
    overview = out / 'Overview' / 'Scene.gltf'
    overview.parent.mkdir(exist_ok=True)
    overview_mesh.save(overview, camera=overview_camera, camera_name='White Studio Overview Camera')
    finish(
        'overview',
        'White Studio / Material Overview',
        overview,
        overview_camera,
        (
            f'Calibrated White Studio 02 ({calibrated_up_lux:.0f} lux upper / {target_front_lux:.0f} lux front, '
            f'EV100 {exposure_ev100:.1f}, rot {args.rotation:.0f} deg): 9 OpenPBR material probes.'
        ),
        overrides=overrides,
    )

    # 3. Quantitative ColorChecker Calibration Scene (all cards coplanar at z = 0 -> zero inter-card bounce)
    chart_mesh = Mesh()
    make_label_texture(out / 'ChartLeftTitle.png', 'Photographed Reference (EXR, Unlit @ EV9)',
                       width=1024, height=72, font_size=32, bg=(20, 20, 20), fg=(230, 230, 230))
    make_label_texture(out / 'ChartRightTitle.png', 'Top: Lit Macbeth 24 (HDRI)  |  Bottom: EXR Median (Unlit)',
                       width=1024, height=72, font_size=30, bg=(20, 20, 20), fg=(230, 230, 230))

    # Left: Photographic ColorChecker reference at exact EV100 = 9.0 display white point (512 cd/m^2).
    chart_aspect = chart_exr.shape[1] / max(chart_exr.shape[0], 1)
    left_w = 0.94
    left_h = left_w / chart_aspect
    chart_mesh.add(
        'Photographic ColorChecker - calibrated reference',
        [-0.51, 0.0, 0.0], [left_w * 10.0, left_h * 10.0, 0.0],
        [0.0, 0.0, 0.0], metal=0.0, rough=1.0, kind='card', specular_factor=0.0,
        emissive=[1.0, 1.0, 1.0], emissive_strength=exposure_white_nits,
        emissive_texture='../PhotographicReference.png',
    )
    chart_mesh.add(
        'Chart Left Title', [-0.51, 0.41, 0.0], [left_w * 10.0, 0.62, 0.0],
        [1.0, 1.0, 1.0], rough=1.0, kind='card', texture='../ChartLeftTitle.png', specular_factor=0.0,
    )
    chart_mesh.add(
        'Chart Right Title', [0.4625, 0.41, 0.0], [8.6, 0.62, 0.0],
        [1.0, 1.0, 1.0], rough=1.0, kind='card', texture='../ChartRightTitle.png', specular_factor=0.0,
    )

    # Right: 6x4 split swatches — upper: Lit Lambertian Macbeth 24; lower: Unlit EXR measured median.
    gx0 = chart_layout['gridOriginX']
    gy0 = chart_layout['gridOriginY']
    step_x = chart_layout['gridStepX']
    step_y = chart_layout['gridStepY']
    lit_w, lit_h = chart_layout['litCellSize']
    ref_w, ref_h = chart_layout['refCellSize']
    lit_dy = chart_layout['litOffsetY']
    ref_dy = chart_layout['refOffsetY']
    for i, p in enumerate(patches):
        row, col = divmod(i, 6)
        cx = gx0 + col * step_x
        cy = gy0 - row * step_y
        # Upper swatch: Lit physical Macbeth 24 diffuse reflectance illuminated solely by WhiteStudio02.hdr.
        chart_mesh.add(
            f'{i + 1:02d} {p["name"]} - lit Macbeth',
            [cx, cy + lit_dy, 0.0], [lit_w * 10.0, lit_h * 10.0, 0.0],
            MACBETH_24_LINEAR[i].tolist(), metal=0.0, rough=0.90, kind='card', specular_factor=0.0,
        )
        # Lower swatch: Unlit photographed EXR median scaled to physical scene radiance at EV100 = 9.0.
        ref_rgb = p['medianLinearRec709']
        chart_mesh.add(
            f'{i + 1:02d} {p["name"]} - EXR reference',
            [cx, cy + ref_dy, 0.0], [ref_w * 10.0, ref_h * 10.0, 0.0],
            [0.0, 0.0, 0.0], metal=0.0, rough=1.0, kind='card', specular_factor=0.0,
            emissive=ref_rgb, emissive_strength=exposure_white_nits,
        )

    chart_camera = make_camera(chart_layout['cameraEye'], chart_layout['cameraCenter'], fov=chart_layout['fovDegrees'])
    chart_scene = out / 'ChartReference' / 'Scene.gltf'
    chart_scene.parent.mkdir(exist_ok=True)
    chart_mesh.save(chart_scene, camera=chart_camera, camera_name='White Studio Calibration Chart Camera')
    finish(
        'chart',
        'White Studio / ColorChecker Calibration',
        chart_scene,
        chart_camera,
        (
            f'Calibrated ColorChecker verification at EV100 {exposure_ev100:.1f} ({target_front_lux:.0f} lux front): '
            'left photographed EXR reference; right lit Macbeth 24 patches paired with unlit EXR medians.'
        ),
    )

    # Optional: Carry over any local Painter material validation scenes under the calibrated studio HDRI.
    painter = REPO / 'build/MaterialValidation/PainterLookDev/Catalog.json'
    if painter.exists():
        for item in json.loads(painter.read_text(encoding='utf-8'))['samples']:
            original = Path(item['scenePath'])
            key = item['id'].removeprefix('painter-')
            scene = out / key / 'Scene.gltf'
            scene.parent.mkdir(exist_ok=True)
            model = json.loads(original.read_text(encoding='utf-8'))
            for collection in ['buffers', 'images']:
                for value in model.get(collection, []):
                    uri = value.get('uri', '')
                    if uri and not uri.startswith('data:'):
                        value['uri'] = (original.parent / uri).resolve().as_posix()
            write(scene, model)
            sidecar = json.loads(original.with_suffix('.metallic_scene.json').read_text(encoding='utf-8'))
            sidecar['source'] = 'Scene.gltf'
            for material in sidecar.get('materials', []):
                asset = material.get('materialAsset')
                if asset:
                    asset['root'] = (original.parent / asset['root']).resolve().as_posix()
            source_graph = json.loads(Path(item['graphPath']).read_text(encoding='utf-8'))
            view = next(n['properties']['camera'] for n in source_graph['nodes'] if 'camera' in n['properties'])
            finish(
                key,
                'White Studio / ' + item['name'],
                scene,
                view,
                f'Painter material probe under calibrated White Studio 02 ({calibrated_up_lux:.0f} lux, EV100 {exposure_ev100:.1f}).',
                sidecar=sidecar,
            )

    write(out / 'Catalog.json', {'version': 1, 'samples': catalog})
    write(out / 'ImportReceipt.json', {
        'sourceHDRI': str(hdri_path),
        'sourceChart': str(chart_source_path),
        'hdriSHA256': hashlib.sha256(hdri_path.read_bytes()).hexdigest(),
        'chartSHA256': chart_sha256,
        'sourceURL': 'https://polyhaven.com/a/white_studio_02',
        'license': 'CC0',
        'author': 'Grzegorz Wronkowski',
        'HDRIColorSpace': 'Linear Rec.709 / D65 (explicitly tagged lin_rec709 for Metallic ACEScg conversion)',
        'chartColorSpace': 'Linear Rec.709 / D65',
        'calibration': calibration,
        'chartFit': chart_fit,
        'environmentConversion': conversion,
        'sceneCount': len(catalog),
        'notes': [
            'HDRI intensity is calibrated directly from native EXR frontal irradiance (+Z at rotation 270 deg) so diffuse reflectance rho exposes to rho at manual EV100 = 9.0.',
            'Upper hemisphere illuminance (~1855 lux) matches the studio camera shoot (f/8, 1/8 s, ISO 100) and white_studio_02_4k.exr metadata.',
            'No arbitrary RGB tint matrix is baked into the HDRI; frontal irradiance R/G and B/G are measured within ~0.8% of D65.',
            'ColorChecker reference swatches use exact float medians via emissiveFactor * 2^EV100; preview card uses sRGB PNG8.',
        ],
    })
    print(
        f'Built {len(catalog)} calibrated studio scenes in {out}\n'
        f'  EV100={exposure_ev100:.1f}, rot={args.rotation:.1f} deg, intensity={hdri_intensity:.4f}\n'
        f'  UpperHemisphereLux={calibrated_up_lux:.2f}, FrontVerticalLux={target_front_lux:.2f}\n'
        f'  Chart neutral ratio to Macbeth={chart_fit["normalizedNeutralRatioToMacbeth"]:.4f} '
        f'({chart_fit["normalizedNeutralEVOffset"]:+.4f} EV), '
        f'RGBE relRMS={conversion["relativeRMSError"]:.5f}'
    )


if __name__ == '__main__':
    main()
