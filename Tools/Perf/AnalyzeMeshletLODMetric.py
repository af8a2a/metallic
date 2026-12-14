"""Offline quantitative comparison of Metallic vs Reference Meshlet LOD error metrics.

Pure Python standard-library implementation (no third-party dependencies) so it
runs identically in local tooling and hosted CPU CI.

Evaluates identical v9 .meshstream.bin group DAGs across four controlled axes:
  1. Screen center vs screen edge / corner (plus interior angular buckets)
  2. Near-plane distance sweep
  3. Uniform vs axis-aligned and rotated non-uniform scale
  4. 2D and 3D shear transforms

Metrics evaluated on every group and exact DAG cut (matching
selectStreamMeshletLodReference with all groups resident):
  - metallic_raster:      meshletLodProjectedError (current production raster)
  - metallic_rt:          meshletLodRayProjectedError (current production RT)
  - reference_vk_1_5px:   vk_lod_clusters traversal.glsl at 1.5 display px
  - reference_vk_1_0px:   vk_lod_clusters traversal.glsl at 1.0 display px (its default)
  - tight_exact_sphere:   exact sigma_max(A) + exact sup_{P in B(C, R)} F*E*|P|/z_p^2
  - tight_tangent_cone:   exact sigma_max(A) + closed-form min(radial/minZ, sec(theta+alpha))/minZ
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

FLOAT_MAX = 3.402823466e38
INVALID_GROUP = 0xFFFFFFFF
TERMINAL_GROUP_FLAG = 1
METRIC_NAMES = (
    "metallic_raster",
    "tight_exact_sphere",
    "tight_tangent_cone",
    "metallic_rt",
    "reference_vk_1_5px",
    "reference_vk_1_0px",
)

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]  # row-major 3x3 matrix


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_range(offset: int, count: int, stride: int, end: int, label: str, start: int = 0) -> None:
    if offset < start or offset > end or not (0 <= count <= (end - offset) // stride):
        raise ValueError(f"{label} exceeds enclosing byte range [{start}, {end}]")


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale_vec(v: Vec3, s: float) -> Vec3:
    return (v[0] * s, v[1] * s, v[2] * s)


def _norm(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _normalize(v: Vec3) -> Vec3:
    n = _norm(v)
    _require(n > 0.0 and math.isfinite(n), "Zero or non-finite vector cannot be normalized")
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def mat3_mul_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat3_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] for c in range(3))
        for r in range(3)
    )  # type: ignore[return-value]


def _mat3_gram(m: Mat3) -> Mat3:
    """Compute G = M^T M (symmetric positive semi-definite 3x3)."""
    c0 = (m[0][0], m[1][0], m[2][0])
    c1 = (m[0][1], m[1][1], m[2][1])
    c2 = (m[0][2], m[1][2], m[2][2])
    g00, g11, g22 = _dot(c0, c0), _dot(c1, c1), _dot(c2, c2)
    g01, g02, g12 = _dot(c0, c1), _dot(c0, c2), _dot(c1, c2)
    return ((g00, g01, g02), (g01, g11, g12), (g02, g12, g22))


def gershgorin_scale(matrix_3x3: Mat3) -> float:
    """Metallic conservative affine scale bound: sqrt(||A^T A||_inf)."""
    g = _mat3_gram(matrix_3x3)
    row_max = max(
        abs(g[0][0]) + abs(g[0][1]) + abs(g[0][2]),
        abs(g[1][0]) + abs(g[1][1]) + abs(g[1][2]),
        abs(g[2][0]) + abs(g[2][1]) + abs(g[2][2]),
    )
    return math.sqrt(max(row_max, 0.0))


def max_column_scale(matrix_3x3: Mat3) -> float:
    """vk_lod_clusters computeUniformScale: max(||col_0||, ||col_1||, ||col_2||)."""
    c0 = (matrix_3x3[0][0], matrix_3x3[1][0], matrix_3x3[2][0])
    c1 = (matrix_3x3[0][1], matrix_3x3[1][1], matrix_3x3[2][1])
    c2 = (matrix_3x3[0][2], matrix_3x3[1][2], matrix_3x3[2][2])
    return max(_norm(c0), _norm(c1), _norm(c2))


def exact_singular_scale(matrix_3x3: Mat3) -> float:
    """Exact largest singular value sigma_max(A) via closed-form 3x3 symmetric eigenproblem."""
    g = _mat3_gram(matrix_3x3)
    g00, g01, g02 = g[0]
    _, g11, g12 = g[1]
    _, _, g22 = g[2]
    p1 = g01 * g01 + g02 * g02 + g12 * g12
    if p1 <= 1e-30 * max(g00 * g00 + g11 * g11 + g22 * g22, 1.0):
        return math.sqrt(max(g00, g11, g22, 0.0))
    q = (g00 + g11 + g22) / 3.0
    d0, d1, d2 = g00 - q, g11 - q, g22 - q
    p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1
    p = math.sqrt(p2 / 6.0)
    inv_p = 1.0 / p
    b00, b11, b22 = d0 * inv_p, d1 * inv_p, d2 * inv_p
    b01, b02, b12 = g01 * inv_p, g02 * inv_p, g12 * inv_p
    det_b = (
        b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02)
    )
    r = max(-1.0, min(1.0, 0.5 * det_b))
    phi = math.acos(r) / 3.0
    lambda_max = q + 2.0 * p * math.cos(phi)
    return math.sqrt(max(lambda_max, 0.0))


def rotation_matrix(axis: Iterable[float], degrees: float) -> Mat3:
    rad = math.radians(degrees)
    ax = _normalize(tuple(float(v) for v in axis))  # type: ignore[arg-type]
    c, s = math.cos(rad), math.sin(rad)
    t = 1.0 - c
    x, y, z = ax
    return (
        (c + x * x * t, x * y * t - z * s, x * z * t + y * s),
        (y * x * t + z * s, c + y * y * t, y * z * t - x * s),
        (z * x * t - y * s, z * y * t + x * s, c + z * z * t),
    )


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


@dataclass(frozen=True)
class PrimitiveRecord:
    group_offset: int
    group_count: int
    bounds_min: Vec3
    bounds_max: Vec3
    bounds_valid: bool


@dataclass(frozen=True)
class InstanceRecord:
    primitive_index: int
    visible: bool
    linear: Mat3  # 3x3 linear part A with columns world0, world1, world2
    translation: Vec3  # world3


@dataclass(frozen=True)
class GroupRecord:
    primitive_index: int
    lod_level: int
    cluster_count: int
    sphere: tuple[float, float, float, float]
    max_quadric_error: float
    cluster_refined_offset: int
    flags: int


@dataclass(frozen=True)
class MeshstreamLODAsset:
    name: str
    path: str
    file_bytes: int
    header_sha256: str
    directory_sha256: str
    primitives: tuple[PrimitiveRecord, ...]
    instances: tuple[InstanceRecord, ...]
    groups: tuple[GroupRecord, ...]
    refined_groups: tuple[int, ...]


def load_meshstream_lod(path: Path, name: str | None = None) -> MeshstreamLODAsset:
    """Parse and strictly validate v9 .meshstream.bin LOD directory and DAG topology."""
    data = path.read_bytes()
    file_len = len(data)
    _require(file_len >= 216 and data[:8] == b"MTLMSTRM", f"{path}: missing MTLMSTRM header")
    version, endian = struct.unpack_from("<II", data, 8)
    _require(version == 9 and endian == 0x01020304, f"{path}: expected little-endian v9 meshstream")
    declared_len = struct.unpack_from("<Q", data, 16)[0]
    _require(declared_len == file_len, f"{path}: declared fileSize {declared_len} != actual {file_len}")

    sections: list[tuple[int, int]] = []

    def read_table(count_off: int, table_off: int, stride: int, label: str) -> tuple[int, int]:
        count = struct.unpack_from("<I", data, count_off)[0]
        offset = struct.unpack_from("<Q", data, table_off)[0]
        _check_range(offset, count, stride, file_len, label, 216)
        if count:
            end = offset + count * stride
            for a, b in sections:
                _require(end <= a or offset >= b, f"{path}: {label} overlaps another directory section")
            sections.append((offset, end))
        return count, offset

    prim_count, prim_offset = read_table(56, 120, 84, "primitive")
    inst_count, inst_offset = read_table(60, 128, 80, "instance")
    group_count, group_offset = read_table(76, 152, 44, "group")
    ref_count, ref_offset = read_table(80, 160, 4, "refinedGroups")

    header_sha256 = hashlib.sha256(data[:216]).hexdigest()
    dir_hash = hashlib.sha256()
    for start, end in sections:
        dir_hash.update(memoryview(data)[start:end])
    directory_sha256 = dir_hash.hexdigest()

    primitives: list[PrimitiveRecord] = []
    for i in range(prim_count):
        vals = struct.unpack_from("<14I6fI", data, prim_offset + i * 84)
        go, gc = vals[8], vals[9]
        _check_range(go, gc, 1, group_count, f"primitive {i} groups")
        primitives.append(
            PrimitiveRecord(
                group_offset=go,
                group_count=gc,
                bounds_min=(vals[14], vals[15], vals[16]),
                bounds_max=(vals[17], vals[18], vals[19]),
                bounds_valid=vals[20] != 0,
            )
        )

    instances: list[InstanceRecord] = []
    for i in range(inst_count):
        off = inst_offset + i * 80
        _, prim_idx, _, vis = struct.unpack_from("<4I", data, off)
        _require(prim_idx < prim_count, f"{path}: instance {i} references invalid primitive {prim_idx}")
        m = struct.unpack_from("<16f", data, off + 16)
        _require(all(math.isfinite(v) for v in m), f"{path}: instance {i} has non-finite transform")
        # C++ column-major worldMatrix: col0=m[0..2], col1=m[4..6], col2=m[8..10], col3=m[12..14]
        linear: Mat3 = (
            (m[0], m[4], m[8]),
            (m[1], m[5], m[9]),
            (m[2], m[6], m[10]),
        )
        translation: Vec3 = (m[12], m[13], m[14])
        instances.append(
            InstanceRecord(primitive_index=prim_idx, visible=vis != 0, linear=linear, translation=translation)
        )

    groups: list[GroupRecord] = []
    for i in range(group_count):
        off = group_offset + i * 44
        p_idx, _, lod_lvl, cl_cnt, cx, cy, cz, cr, err, ref_o, flags = struct.unpack_from("<4I5f2I", data, off)
        _require(p_idx < prim_count, f"{path}: group {i} references invalid primitive {p_idx}")
        _require(cl_cnt > 0, f"{path}: group {i} has zero clusters")
        _check_range(ref_o, cl_cnt, 1, ref_count, f"group {i} refined cluster range")
        _require(
            all(math.isfinite(v) for v in (cx, cy, cz, cr, err)) and cr >= 0.0 and err >= 0.0,
            f"{path}: group {i} has invalid sphere or maxQuadricError",
        )
        groups.append(
            GroupRecord(
                primitive_index=p_idx,
                lod_level=lod_lvl,
                cluster_count=cl_cnt,
                sphere=(cx, cy, cz, cr),
                max_quadric_error=err,
                cluster_refined_offset=ref_o,
                flags=flags,
            )
        )

    raw_refs = array("I")
    raw_refs.frombytes(data[ref_offset : ref_offset + ref_count * 4])
    if struct.pack("<I", 1) != struct.pack("=I", 1):
        raw_refs.byteswap()
    refined = tuple(raw_refs)

    # Validate per-primitive DAG monotonicity and terminal flag consistency.
    for pi, prim in enumerate(primitives):
        go, gc = prim.group_offset, prim.group_count
        has_parent = [False] * gc
        for lg in range(gc):
            g = groups[go + lg]
            _require(g.primitive_index == pi, f"{path}: group {go + lg} outside primitive {pi}")
            for k in range(g.cluster_count):
                child = refined[g.cluster_refined_offset + k]
                if child == INVALID_GROUP:
                    continue
                _require(go <= child < go + lg, f"{path}: non-descending refinement edge in primitive {pi}")
                child_g = groups[child]
                _require(
                    child_g.lod_level < g.lod_level and child_g.max_quadric_error <= g.max_quadric_error,
                    f"{path}: non-monotonic LOD level or error in primitive {pi}",
                )
                has_parent[child - go] = True
        for lg in range(gc):
            is_terminal = (groups[go + lg].flags & TERMINAL_GROUP_FLAG) != 0
            _require(
                is_terminal == (not has_parent[lg]),
                f"{path}: group {go + lg} terminal flag disagrees with DAG parents",
            )

    return MeshstreamLODAsset(
        name=name or path.stem,
        path=str(path),
        file_bytes=file_len,
        header_sha256=header_sha256,
        directory_sha256=directory_sha256,
        primitives=tuple(primitives),
        instances=tuple(instances),
        groups=tuple(groups),
        refined_groups=refined,
    )


def metallic_raster_error(
    center_rel_eye: Vec3,
    radius_local: float,
    error_local: float,
    scale: float,
    forward: Vec3,
    focal: float,
    near: float,
    padding: float = 0.0,
) -> float:
    """Exact formula of Metallic meshletLodProjectedError (perspective branch)."""
    error = error_local * scale
    if error <= 0.0:
        return 0.0
    z = _dot(center_rel_eye, forward)
    radius = radius_local * scale + error + padding
    min_z = z - radius
    if min_z <= near:
        return FLOAT_MAX
    d2 = _dot(center_rel_eye, center_rel_eye)
    radial = math.sqrt(max(d2 - z * z, 0.0)) + radius
    slope = radial / min_z
    return error * focal / min_z * math.sqrt(1.0 + slope * slope)


def metallic_rt_error(
    center_rel_eye: Vec3,
    radius_local: float,
    error_local: float,
    scale: float,
    focal: float,
    near: float,
    padding: float = 0.0,
) -> float:
    """Exact formula of Metallic meshletLodRayProjectedError (perspective branch)."""
    error = error_local * scale
    if error <= 0.0:
        return 0.0
    distance = _norm(center_rel_eye) - (radius_local * scale + error + padding)
    if distance <= near:
        return FLOAT_MAX
    return error * focal / distance


def reference_vk_error(
    center_rel_eye: Vec3,
    radius_local: float,
    error_local: float,
    scale_max_col: float,
    focal: float,
    near: float,
) -> float:
    """Exact formula of vk_lod_clusters traversal.glsl:204-213 scaled to display pixels."""
    error = error_local * scale_max_col
    if error <= 0.0:
        return 0.0
    distance = _norm(center_rel_eye)
    error_distance = max(near, distance - radius_local * scale_max_col)
    return error * focal / error_distance


def exact_sphere_jacobian_factor(z_c: float, rho_c: float, radius: float) -> float:
    """Exact sup_{P in B(C, R)} sqrt(z_p^2 + rho_p^2) / z_p^2 for z_c - R > 0.

    By symmetry in the (z, rho) meridian plane, the maximum lies on the front-outer
    quarter-arc z_p = z_c - R*cos(phi), rho_p = rho_c + R*sin(phi), phi in [0, pi/2].
    """
    steps = 128
    half_pi = 0.5 * math.pi
    best_i = 0
    best_val = -1.0
    for i in range(steps + 1):
        phi = half_pi * i / steps
        zp = z_c - radius * math.cos(phi)
        rhop = rho_c + radius * math.sin(phi)
        val = math.hypot(zp, rhop) / (zp * zp)
        if val > best_val:
            best_val = val
            best_i = i
    lo = half_pi * max(0, best_i - 1) / steps
    hi = half_pi * min(steps, best_i + 1) / steps
    gr = (math.sqrt(5.0) - 1.0) * 0.5
    for _ in range(32):
        m1 = hi - gr * (hi - lo)
        m2 = lo + gr * (hi - lo)
        z1, r1 = z_c - radius * math.cos(m1), rho_c + radius * math.sin(m1)
        z2, r2 = z_c - radius * math.cos(m2), rho_c + radius * math.sin(m2)
        if math.hypot(z1, r1) / (z1 * z1) < math.hypot(z2, r2) / (z2 * z2):
            lo = m1
        else:
            hi = m2
    mid = 0.5 * (lo + hi)
    zm, rm = z_c - radius * math.cos(mid), rho_c + radius * math.sin(mid)
    return math.hypot(zm, rm) / (zm * zm)


def tight_exact_sphere_error(
    center_rel_eye: Vec3,
    radius_local: float,
    error_local: float,
    scale_svd: float,
    forward: Vec3,
    focal: float,
    near: float,
    padding: float = 0.0,
) -> float:
    """Tightest mathematically conservative perspective bound for B(C, R)."""
    error = error_local * scale_svd
    if error <= 0.0:
        return 0.0
    z = _dot(center_rel_eye, forward)
    radius = radius_local * scale_svd + error + padding
    if z - radius <= near:
        return FLOAT_MAX
    d2 = _dot(center_rel_eye, center_rel_eye)
    rho = math.sqrt(max(d2 - z * z, 0.0))
    return error * focal * exact_sphere_jacobian_factor(z, rho, radius)


def tight_tangent_cone_error(
    center_rel_eye: Vec3,
    radius_local: float,
    error_local: float,
    scale_svd: float,
    forward: Vec3,
    focal: float,
    near: float,
    padding: float = 0.0,
) -> float:
    """Closed-form conservative bound: (E*F/minZ) * min(sqrt(1+(radial/minZ)^2), sec(theta_c + alpha))."""
    error = error_local * scale_svd
    if error <= 0.0:
        return 0.0
    z = _dot(center_rel_eye, forward)
    radius = radius_local * scale_svd + error + padding
    min_z = z - radius
    if min_z <= near:
        return FLOAT_MAX
    d2 = _dot(center_rel_eye, center_rel_eye)
    rho = math.sqrt(max(d2 - z * z, 0.0))
    slope = (rho + radius) / min_z
    best_sec = math.sqrt(1.0 + slope * slope)
    if d2 > radius * radius:
        cos_max_angle = (z * math.sqrt(d2 - radius * radius) - rho * radius) / d2
        if cos_max_angle > 0.0:
            best_sec = min(best_sec, 1.0 / cos_max_angle)
    return error * focal / min_z * best_sec


def scene_world_bounds(asset: MeshstreamLODAsset) -> tuple[Vec3, Vec3]:
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    for inst in asset.instances:
        if not inst.visible:
            continue
        prim = asset.primitives[inst.primitive_index]
        if not prim.bounds_valid:
            continue
        bmin, bmax = prim.bounds_min, prim.bounds_max
        for x in (bmin[0], bmax[0]):
            for y in (bmin[1], bmax[1]):
                for z in (bmin[2], bmax[2]):
                    pt = _add(mat3_mul_vec(inst.linear, (x, y, z)), inst.translation)
                    for axis in range(3):
                        lo[axis] = min(lo[axis], pt[axis])
                        hi[axis] = max(hi[axis], pt[axis])
    _require(all(math.isfinite(v) for v in lo + hi), f"{asset.name}: no valid visible bounds")
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


def evaluate_view(
    asset: MeshstreamLODAsset,
    eye: Vec3,
    forward: Vec3,
    *,
    fov_degrees: float = 60.0,
    render_height: float = 1080.0,
    near: float = 0.05,
    threshold: float = 1.5,
    extra_linear: Mat3 | None = None,
    frustum_cull: bool = True,
    aspect: float = 16.0 / 9.0,
    include_angle_buckets: bool = False,
) -> dict:
    """Evaluate all 6 metrics and exact DAG cuts for one camera and optional extra affine transform."""
    tan_y = math.tan(math.radians(fov_degrees) * 0.5)
    focal = render_height / (2.0 * tan_y)
    fwd = _normalize(forward)
    up_hint: Vec3 = (0.0, 1.0, 0.0) if abs(fwd[1]) < 0.95 else (1.0, 0.0, 0.0)
    right = _normalize(_cross(fwd, up_hint))
    up = _cross(right, fwd)
    tan_x = tan_y * aspect
    nx = math.hypot(tan_x, 1.0)
    ny = math.hypot(tan_y, 1.0)

    prim_parents: dict[int, list[list[int]]] = {}
    for pi, prim in enumerate(asset.primitives):
        go, gc = prim.group_offset, prim.group_count
        parents: list[list[int]] = [[] for _ in range(gc)]
        for lg in range(gc):
            g = asset.groups[go + lg]
            for k in range(g.cluster_count):
                child = asset.refined_groups[g.cluster_refined_offset + k]
                if child != INVALID_GROUP:
                    lchild = child - go
                    if not parents[lchild] or parents[lchild][-1] != lg:
                        parents[lchild].append(lg)
        prim_parents[pi] = parents

    stats = {
        m: {
            "clusters": 0,
            "activeGroups": 0,
            "nearForcedInf": 0,
            "maxCutErrorMetricPx": 0.0,
            "maxCutTruePerspectivePx": 0.0,
            "nonConservativeCutClusters": 0,
            "nonConservativeCutGroups": 0,
        }
        for m in METRIC_NAMES
    }
    ratios: dict[str, list[float]] = {m: [] for m in METRIC_NAMES}
    angle_buckets: dict[str, dict] = {
        "center_lt_15deg": {"metallic_over_exact": [], "vk_over_exact": [], "near_inf_metallic": 0, "near_inf_exact": 0, "groups": 0},
        "mid_15_to_30deg": {"metallic_over_exact": [], "vk_over_exact": [], "near_inf_metallic": 0, "near_inf_exact": 0, "groups": 0},
        "edge_gt_30deg": {"metallic_over_exact": [], "vk_over_exact": [], "near_inf_metallic": 0, "near_inf_exact": 0, "groups": 0},
    }
    non_terminal_tested = 0

    for inst in asset.instances:
        if not inst.visible:
            continue
        pi = inst.primitive_index
        prim = asset.primitives[pi]
        go, gc = prim.group_offset, prim.group_count
        A = inst.linear
        t = inst.translation
        if extra_linear is not None:
            A = mat3_mul(extra_linear, A)
            t = mat3_mul_vec(extra_linear, t)

        s_g = gershgorin_scale(A)
        s_ref = max_column_scale(A)
        s_svd = exact_singular_scale(A)
        parents = prim_parents[pi]

        per_metric = {m: [0.0] * gc for m in METRIC_NAMES}
        true_err = [0.0] * gc
        terminal = [False] * gc
        in_view = [True] * gc

        for lg in range(gc):
            g = asset.groups[go + lg]
            is_term = (g.flags & TERMINAL_GROUP_FLAG) != 0
            terminal[lg] = is_term
            if is_term:
                for m in METRIC_NAMES:
                    per_metric[m][lg] = FLOAT_MAX
                true_err[lg] = FLOAT_MAX
                continue

            center = _sub(_add(mat3_mul_vec(A, g.sphere[:3]), t), eye)
            z = _dot(center, fwd)
            d2 = _dot(center, center)
            rho = math.sqrt(max(d2 - z * z, 0.0))

            if frustum_cull:
                r_vis = (g.sphere[3] + g.max_quadric_error) * s_g
                if (
                    z + r_vis < near
                    or z * tan_x - abs(_dot(center, right)) + r_vis * nx < 0.0
                    or z * tan_y - abs(_dot(center, up)) + r_vis * ny < 0.0
                ):
                    in_view[lg] = False

            if not in_view[lg]:
                continue

            non_terminal_tested += 1
            em = metallic_raster_error(center, g.sphere[3], g.max_quadric_error, s_g, fwd, focal, near)
            ert = metallic_rt_error(center, g.sphere[3], g.max_quadric_error, s_g, focal, near)
            evk = reference_vk_error(center, g.sphere[3], g.max_quadric_error, s_ref, focal, near)
            et = tight_exact_sphere_error(center, g.sphere[3], g.max_quadric_error, s_svd, fwd, focal, near)
            etan = tight_tangent_cone_error(center, g.sphere[3], g.max_quadric_error, s_svd, fwd, focal, near)

            per_metric["metallic_raster"][lg] = em
            per_metric["metallic_rt"][lg] = ert
            per_metric["reference_vk_1_5px"][lg] = evk
            per_metric["reference_vk_1_0px"][lg] = evk
            per_metric["tight_exact_sphere"][lg] = et
            per_metric["tight_tangent_cone"][lg] = etan
            true_err[lg] = et

            if include_angle_buckets and g.max_quadric_error > 0.0:
                ang = math.degrees(math.atan2(rho, max(z, 1e-12)))
                bkey = "center_lt_15deg" if ang < 15.0 else ("mid_15_to_30deg" if ang < 30.0 else "edge_gt_30deg")
                bucket = angle_buckets[bkey]
                bucket["groups"] += 1
                if em >= FLOAT_MAX * 0.5:
                    bucket["near_inf_metallic"] += 1
                if et >= FLOAT_MAX * 0.5:
                    bucket["near_inf_exact"] += 1
                if em < FLOAT_MAX * 0.5 and et < FLOAT_MAX * 0.5 and et > 0.0:
                    bucket["metallic_over_exact"].append(em / et)
                    bucket["vk_over_exact"].append(evk / et)

        for m in METRIC_NAMES:
            thr = 1.0 if m == "reference_vk_1_0px" else threshold
            errs = per_metric[m]
            active = [False] * gc
            for lg in range(gc - 1, -1, -1):
                if terminal[lg]:
                    needs_fine = True
                elif m.startswith("reference_vk"):
                    needs_fine = errs[lg] >= thr
                else:
                    needs_fine = errs[lg] > thr
                if needs_fine and all(active[p_id] for p_id in parents[lg]):
                    active[lg] = True

            st = stats[m]
            violated_groups: set[int] = set()
            for lg in range(gc):
                if not active[lg]:
                    continue
                st["activeGroups"] += 1
                g = asset.groups[go + lg]
                for k in range(g.cluster_count):
                    child = asset.refined_groups[g.cluster_refined_offset + k]
                    if child == INVALID_GROUP:
                        st["clusters"] += 1
                        continue
                    lchild = child - go
                    if not active[lchild]:
                        st["clusters"] += 1
                        if errs[lchild] < FLOAT_MAX * 0.5:
                            st["maxCutErrorMetricPx"] = max(st["maxCutErrorMetricPx"], errs[lchild])
                        if true_err[lchild] < FLOAT_MAX * 0.5:
                            st["maxCutTruePerspectivePx"] = max(st["maxCutTruePerspectivePx"], true_err[lchild])
                            if true_err[lchild] > thr + 1e-6:
                                st["nonConservativeCutClusters"] += 1
                                violated_groups.add(lchild)
                        else:
                            st["nonConservativeCutClusters"] += 1
                            violated_groups.add(lchild)
            st["nonConservativeCutGroups"] += len(violated_groups)

            for lg in range(gc):
                if not terminal[lg] and in_view[lg]:
                    if errs[lg] >= FLOAT_MAX * 0.5:
                        st["nearForcedInf"] += 1
                    elif true_err[lg] < FLOAT_MAX * 0.5 and true_err[lg] > 0.0:
                        ratios[m].append(errs[lg] / true_err[lg])

    base_clusters = stats["metallic_raster"]["clusters"]
    metrics_out = {}
    for m in METRIC_NAMES:
        st = dict(stats[m])
        st["clusterDeltaVsMetallicPercent"] = round(
            (st["clusters"] - base_clusters) / max(base_clusters, 1) * 100.0, 3
        )
        st["maxCutErrorMetricPx"] = round(st["maxCutErrorMetricPx"], 4)
        st["maxCutTruePerspectivePx"] = round(st["maxCutTruePerspectivePx"], 4)
        if ratios[m]:
            arr = sorted(ratios[m])
            st["ratioToExactSphere"] = {
                "samples": len(arr),
                "min": round(arr[0], 4),
                "p50": round(_percentile(arr, 50.0), 4),
                "p95": round(_percentile(arr, 95.0), 4),
                "max": round(arr[-1], 4),
            }
        else:
            st["ratioToExactSphere"] = {"samples": 0, "min": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
        metrics_out[m] = st

    result: dict = {
        "nonTerminalGroupsTested": non_terminal_tested,
        "metrics": metrics_out,
    }
    if include_angle_buckets:
        buckets_out = {}
        for bkey, b in angle_buckets.items():
            entry: dict = {
                "groups": b["groups"],
                "nearInfMetallic": b["near_inf_metallic"],
                "nearInfExact": b["near_inf_exact"],
            }
            if b["metallic_over_exact"]:
                rm = sorted(b["metallic_over_exact"])
                rvk = sorted(b["vk_over_exact"])
                entry["metallicOverExact"] = {
                    "p50": round(_percentile(rm, 50.0), 4),
                    "p95": round(_percentile(rm, 95.0), 4),
                    "max": round(rm[-1], 4),
                }
                entry["vkRefOverExact"] = {
                    "min": round(rvk[0], 4),
                    "p50": round(_percentile(rvk, 50.0), 4),
                    "max": round(rvk[-1], 4),
                    "underestimatedCount": sum(1 for v in rvk if v < 1.0 - 1e-9),
                }
            buckets_out[bkey] = entry
        result["angleBuckets"] = buckets_out
    return result


def run_asset_suite(
    asset: MeshstreamLODAsset,
    *,
    fov_degrees: float = 60.0,
    render_height: float = 1080.0,
    threshold: float = 1.5,
) -> dict:
    """Run all 4 AC1 grouping axes on a loaded .meshstream.bin asset."""
    lo, hi = scene_world_bounds(asset)
    center = _scale_vec(_add(lo, hi), 0.5)
    diag = _norm(_sub(hi, lo))
    near = max(diag * 1e-3, 1e-3)

    suite: dict = {
        "asset": asset.name,
        "fileBytes": asset.file_bytes,
        "headerSha256Prefix": asset.header_sha256[:12],
        "directorySha256Prefix": asset.directory_sha256[:12],
        "primitives": len(asset.primitives),
        "instances": len(asset.instances),
        "groups": len(asset.groups),
        "worldDiagonal": round(diag, 4),
        "nearPlane": round(near, 6),
        "axis1ScreenAngle": {},
        "axis2NearPlaneDistance": {},
        "axis3NonUniformScale": {},
        "axis4Shear": {},
    }

    # Axis 1: Screen center vs mid vs edge vs corner (same eye, rotating camera).
    eye_a1 = _add(center, (0.0, 0.0, 1.5 * diag))
    for label, yaw_deg, pitch_deg in (
        ("center_0deg", 0.0, 0.0),
        ("mid_20deg_yaw", 20.0, 0.0),
        ("edge_38deg_yaw", 38.0, 0.0),
        ("corner_35yaw_22pitch", 35.0, 22.0),
    ):
        rot = mat3_mul(rotation_matrix((0.0, 1.0, 0.0), yaw_deg), rotation_matrix((1.0, 0.0, 0.0), pitch_deg))
        fwd = mat3_mul_vec(rot, (0.0, 0.0, -1.0))
        suite["axis1ScreenAngle"][label] = evaluate_view(
            asset, eye_a1, fwd, fov_degrees=fov_degrees, render_height=render_height, near=near, threshold=threshold
        )

    # Interior walkthrough views with per-group angular bucketing for Sponza.
    if asset.name.lower() == "sponza":
        suite["interiorWalkthrough"] = {}
        eye_courtyard = (
            lo[0] + 0.15 * (hi[0] - lo[0]),
            lo[1] + 0.25 * (hi[1] - lo[1]),
            center[2],
        )
        suite["interiorWalkthrough"]["courtyard_axial"] = evaluate_view(
            asset,
            eye_courtyard,
            (1.0, 0.0, 0.0),
            fov_degrees=fov_degrees,
            render_height=render_height,
            near=0.05,
            threshold=threshold,
            include_angle_buckets=True,
        )
        eye_diag = (
            lo[0] + 0.25 * (hi[0] - lo[0]),
            lo[1] + 0.18 * (hi[1] - lo[1]),
            lo[2] + 0.30 * (hi[2] - lo[2]),
        )
        suite["interiorWalkthrough"]["courtyard_diagonal"] = evaluate_view(
            asset,
            eye_diag,
            (0.85, 0.15, 0.50),
            fov_degrees=fov_degrees,
            render_height=render_height,
            near=0.05,
            threshold=threshold,
            include_angle_buckets=True,
        )

    # Axis 2: Near-plane distance sweep.
    for mult in (0.30, 0.55, 0.85, 1.50, 3.00):
        eye_d = _add(center, (0.0, 0.05 * diag, mult * diag))
        suite["axis2NearPlaneDistance"][f"dist_{mult:.2f}x_diag"] = evaluate_view(
            asset,
            eye_d,
            _sub(center, eye_d),
            fov_degrees=fov_degrees,
            render_height=render_height,
            near=near,
            threshold=threshold,
        )

    # Axis 3: Non-uniform scale (axis-aligned and rotated parent non-uniform scale S * R).
    diag_4_1_1: Mat3 = ((4.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    diag_4_1_05: Mat3 = ((4.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.5))
    identity: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    scale_cases = (
        ("uniform_1_1_1", identity),
        ("axis_aligned_4_1_1", diag_4_1_1),
        ("rotated_2d_4_1_1_rz45", mat3_mul(diag_4_1_1, rotation_matrix((0.0, 0.0, 1.0), 45.0))),
        ("rotated_3d_4_1_0p5_r55", mat3_mul(diag_4_1_05, rotation_matrix((1.0, 1.0, 1.0), 55.0))),
    )
    for label, M in scale_cases:
        s_svd = exact_singular_scale(M)
        c_new = mat3_mul_vec(M, center)
        eye_s = _add(c_new, (0.0, 0.05 * diag * s_svd, 1.4 * diag * s_svd))
        entry = evaluate_view(
            asset,
            eye_s,
            _sub(c_new, eye_s),
            fov_degrees=fov_degrees,
            render_height=render_height,
            near=near * s_svd,
            threshold=threshold,
            extra_linear=M,
        )
        entry["scaleFactors"] = {
            "exactSigmaMax": round(s_svd, 4),
            "metallicGershgorin": round(gershgorin_scale(M), 4),
            "referenceMaxCol": round(max_column_scale(M), 4),
        }
        suite["axis3NonUniformScale"][label] = entry

    # Axis 4: 2D and 3D shear transforms.
    shear_cases = (
        ("shear_2d_k1", ((1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
        ("shear_2d_k3", ((1.0, 3.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
        ("shear_3d_1_1_1", ((1.0, 1.0, 1.0), (0.0, 1.0, 1.0), (0.0, 0.0, 1.0))),
    )
    for label, M in shear_cases:
        s_svd = exact_singular_scale(M)
        c_new = mat3_mul_vec(M, center)
        eye_s = _add(c_new, (0.0, 0.05 * diag * s_svd, 1.4 * diag * s_svd))
        entry = evaluate_view(
            asset,
            eye_s,
            _sub(c_new, eye_s),
            fov_degrees=fov_degrees,
            render_height=render_height,
            near=near * s_svd,
            threshold=threshold,
            extra_linear=M,
        )
        entry["scaleFactors"] = {
            "exactSigmaMax": round(s_svd, 4),
            "metallicGershgorin": round(gershgorin_scale(M), 4),
            "referenceMaxCol": round(max_column_scale(M), 4),
        }
        suite["axis4Shear"][label] = entry

    return suite


def parse_asset_arg(raw: str) -> tuple[str, Path]:
    if "=" in raw:
        name, path_str = raw.split("=", 1)
        return name.strip(), Path(path_str.strip())
    path = Path(raw)
    return path.stem.split(".")[0], path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantify Metallic vs Reference Meshlet LOD error metrics.")
    parser.add_argument(
        "--asset",
        action="append",
        required=True,
        help="Input v9 .meshstream.bin as NAME=PATH or PATH (repeatable).",
    )
    parser.add_argument("--fov", type=float, default=60.0, help="Vertical FOV in degrees (default: 60).")
    parser.add_argument("--render-height", type=float, default=1080.0, help="Render height in pixels (default: 1080).")
    parser.add_argument("--threshold", type=float, default=1.5, help="Display pixel error threshold (default: 1.5).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON report.")
    args = parser.parse_args(argv)

    results = []
    for raw in args.asset:
        name, path = parse_asset_arg(raw)
        loaded = load_meshstream_lod(path, name=name)
        results.append(
            run_asset_suite(loaded, fov_degrees=args.fov, render_height=args.render_height, threshold=args.threshold)
        )

    report = {
        "schema": "metallic-meshlet-lod-metric-comparison-v1",
        "parameters": {
            "verticalFovDegrees": args.fov,
            "aspect": 16.0 / 9.0,
            "renderHeight": args.render_height,
            "displayPixelThreshold": args.threshold,
            "referenceDefaultThreshold": 1.0,
            "frustumCulled": True,
            "residencyAssumption": "all-groups-resident",
        },
        "assets": results,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for suite in results:
        print(f"=== {suite['asset']} ({suite['groups']} groups, dir={suite['directorySha256Prefix']}) ===")
        for axis_key in ("interiorWalkthrough", "axis1ScreenAngle", "axis2NearPlaneDistance", "axis3NonUniformScale", "axis4Shear"):
            if axis_key not in suite:
                continue
            for case_name, data in suite[axis_key].items():
                m_ras = data["metrics"]["metallic_raster"]
                m_ex = data["metrics"]["tight_exact_sphere"]
                m_tan = data["metrics"]["tight_tangent_cone"]
                m_vk15 = data["metrics"]["reference_vk_1_5px"]
                m_vk10 = data["metrics"]["reference_vk_1_0px"]
                print(
                    f"  {axis_key}.{case_name:24s}: "
                    f"Met={m_ras['clusters']:4d} "
                    f"Exact={m_ex['clusters']:4d}({m_ex['clusterDeltaVsMetallicPercent']:+5.1f}%) "
                    f"Tan={m_tan['clusters']:4d}({m_tan['clusterDeltaVsMetallicPercent']:+5.1f}%) "
                    f"vk1.5={m_vk15['clusters']:4d}({m_vk15['clusterDeltaVsMetallicPercent']:+5.1f}%,maxTrue={m_vk15['maxCutTruePerspectivePx']:.2f},nc={m_vk15['nonConservativeCutClusters']}) "
                    f"vk1.0={m_vk10['clusters']:4d}({m_vk10['clusterDeltaVsMetallicPercent']:+5.1f}%,maxTrue={m_vk10['maxCutTruePerspectivePx']:.2f})"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
