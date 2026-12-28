"""Resample GeminiToon before Blender splits the MikkTSpace corners.

Coordinates are in bind-pose meters (Y up, +Z toward the face). Piece numbers
refer to the source islands returned by _pieces, not the optimized draw order.
A new vertex retains its source index for the external four-weight skin stream.
"""

from __future__ import annotations

import numpy as np


def _samples(count: int, keep: int) -> np.ndarray:
    return np.rint(np.linspace(0, count - 1, keep)).astype(int)


def _loft(grid: np.ndarray, wrap: bool, caps: tuple) -> np.ndarray:
    """Stitch rings. A split UV seam already stores its last column twice in space."""
    if wrap:
        grid = np.column_stack((grid, grid[:, 0]))
    a, b = grid[:-1, :-1], grid[:-1, 1:]
    c, d = grid[1:, :-1], grid[1:, 1:]
    faces = [np.stack((a, b, c, b, d, c), axis=-1).reshape(-1, 3)]
    for i, center in enumerate(caps):
        if center is None:
            continue
        ring = grid[0 if i == 0 else -1]
        if center == "fan":
            center = ring[0]
            ring = ring[1:-1]
        fan = np.column_stack((np.full(len(ring) - 1, center), ring[:-1], ring[1:]))
        faces.append(fan[:, ::-1] if i == 0 else fan)
    return np.concatenate(faces)


def ear_shells(name: str, pos: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep matching root-to-tip samples on both sides of every ear and tuft seam."""
    if name == "Gemini_ToonEars":
        shells, rings, stride = 2, 55, 42
        # Preserve the rolled rim, recessed pink bowl and the narrow peak.
        rows = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 44, 46, 48, 50, 51, 52, 53, 54]
        cols = [0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 13, 14, 16, 18, 20, 21, 22, 23, 24, 25, 26, 28, 31, 34, 38, 40, 41]
    else:
        shells, rings, stride = 12, 19, 15
        rows = [0, 2, 4, 6, 8, 10, 12, 14, 16, 17, 18]
        cols = [0, 2, 4, 5, 7, 9, 11, 12, 14]
    block = rings * stride + 2
    if len(pos) != block * shells or len(tris) != shells * 2 * rings * (stride - 1):
        raise ValueError(f"Unexpected source ring layout for {name}")
    pieces = []
    for ids, src in zip(np.arange(len(pos)).reshape(shells, block), tris.reshape(shells, -1, 3)):
        grid = ids[:-2].reshape(rings, stride)
        if not np.array_equal(pos[grid[:, 0]], pos[grid[:, -1]]):
            raise ValueError(f"Open seam in the source {name}")
        faces = _loft(grid[rows][:, cols], False, (ids[-2], ids[-1]))
        pieces.append(faces if src[0, 0] == ids[0] else faces[:, ::-1])
    ids, indices = np.unique(np.concatenate(pieces), return_inverse=True)
    return ids, indices.reshape(-1, 3)


def _lock_profile(ids: np.ndarray, fringe: bool) -> tuple:
    """Return the source rings, retained columns, row count, wrap and cap topology.

    GeminiToonHair's lofts have distinct vertex counts. Preserve their authored
    front/back turns, braid channels and guide poles, even on the smallest tips.
    """
    size = len(ids)
    if size == 989:  # scalp, explicit UV seam
        return ids.reshape(23, 43), _samples(43, 29), 13, False, (None, None)
    if size == 607:  # bun core, split vertices at the two poles
        return ids[28:-28].reshape(19, 29), _samples(29, 15), 9, False, (ids[14], ids[-14])
    if size in (193, 273, 113):  # crown petals and central curl
        count = {193: 8, 273: 28, 113: 7}[size]
        return ids[:-1].reshape(-1, 8), [0, 2, 3, 4, 6, 7], count, True, (ids[-1], None)
    if size == 1080:  # layered fringe and temples
        cols = [0, 1, 4, 7, 10, 13, 14, 16, 18]
        return ids.reshape(-1, 20), cols, 21 if fringe else 23, True, ("fan", "fan")
    if size in (1040, 976, 848, 688):  # long waves and side curls
        return ids.reshape(-1, 16), [0, 1, 3, 5, 7, 9, 10, 13], 19 if size == 688 else 21, True, ("fan", "fan")
    if size == 492:  # recessed parting
        return ids.reshape(-1, 12), [0, 1, 3, 5, 7, 8, 10], 11, True, ("fan", "fan")
    if size == 402:  # thirteen wraps per bun
        return ids[:-2].reshape(-1, 10), [0, 2, 4, 6, 8, 9], 11, True, (ids[-2], ids[-1])
    if size == 338:
        return ids[:-2].reshape(-1, 8), [0, 2, 3, 4, 6, 7], 12, True, (ids[-2], ids[-1])
    if size not in (434, 392, 230, 296, 218, 200, 164, 212, 188, 176):
        raise ValueError(f"Unrecognized Gemini hair loft of {size} vertices")
    count = {434: 21, 392: 20, 230: 12, 296: 12}.get(size, 8)
    return ids[:-2].reshape(-1, 6), np.arange(6), count, True, (ids[-2], ids[-1])


def _pieces(tris: np.ndarray):
    """Separate source grids and 32-face star settings with split facet normals."""
    highest = np.maximum.accumulate(tris.max(1))
    lowest = np.minimum.accumulate(tris.min(1)[::-1])[::-1]
    boundaries = np.flatnonzero(highest[:-1] < lowest[1:]) + 1
    end = 0
    for stop in np.append(boundaries, len(tris)):
        if stop <= end:
            continue
        if stop == end + 1:
            stop = end + 32
            if len(tris[end:stop]) != 32 or len(np.unique(tris[end:stop])) != 96:
                raise ValueError("Incomplete Gemini star facets")
        yield tris[end:stop]
        end = stop


def crystal_uv(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Align each cut stone with the four-point prism already used on the hairpin."""
    uv = np.empty((len(pos), 2), dtype=np.float32)
    for piece in _pieces(tris):
        ids = np.unique(piece)
        stone = pos[ids]
        if len(piece) == 96:  # two round rivets on the straps
            xy = stone[:, :2]
            uv[ids] = 0.05 + 0.90 * (xy - xy.min(0)) / np.ptp(xy, axis=0)
            continue
        if len(piece) != 32:
            raise ValueError("Unknown Gemini crystal cut")
        # Top, right and bottom points in the first four pairs of bevels.
        center = (stone[1] + stone[36]) / 2
        axes = stone[[12, 36]] - center
        uv[ids] = 0.5 + 0.45 * ((stone - center) @ axes.T) / np.square(axes).sum(1)
    return uv


def _curve_rows(profile: np.ndarray, keep: int) -> np.ndarray:
    """Place samples where straight edges would most change the silhouette."""
    last = len(profile) - 1
    selected = [0, last]
    while len(selected) < keep:
        left = np.searchsorted(selected, np.arange(1, last))
        endpoints = np.asarray(selected)
        a, b = endpoints[left - 1], endpoints[left]
        t = ((np.arange(1, last) - a) / (b - a))[:, None, None]
        chord = profile[a] + (profile[b] - profile[a]) * t
        error = np.linalg.norm(profile[1:-1] - chord, axis=2).max(1)
        error[endpoints[1:-1] - 1] = -1
        peak = int(error.argmax())
        selected.insert(int(left[peak]), peak + 1)
    return np.asarray(selected)


# Parameter samples are shared by the garment and its piping. In particular,
# the returns on the skirt meet the cord on exactly the same pleat extrema.
_BOW_EDGE = np.array([0, 2, 5, 8, 10])
_WAIST_EDGE = np.array([0, 2, 4, 6, 8, 9, 10])
_BOW_END = np.array([0, 2, 5, 8, 10, 12, 15, 18, 20])
_RIBBON_END = np.array([0, 2, 4, 6, 8])
_HEM = np.arange(0, 257, 2)
_CUFF = np.arange(0, 113, 2)
_COLLAR = _samples(73, 37)


# The four 24 x 257 skirts share a cut but not the phase of their pleats.
# Sample rows at the same *heights* as the next outer fabric. Keep the original
# hem of each layer, including the vertices carrying its gold or lace return.
_SKIRT_ROWS = {
    "Gemini_Velour": [0, 4, 7, 10, 13, 16, 19, 21, 22, 23],
    "Gemini_Satin": [0, 4, 7, 10, 13, 15, 17, 23],
    "Gemini_Lilac": [0, 3, 6, 9, 11, 13, 14, 18, 23],
    "Gemini_CorsetInset": [0, 4, 6, 8, 10, 14, 18, 20, 23],
}
SKIRT_PANELS = {"Gemini_Velour": 20, "Gemini_Satin": 6, "Gemini_Lilac": 0, "Gemini_CorsetInset": 1}


_FLOUNCE_ROWS = [0, 2, 4, 5, 7]
_FLOUNCE_COLUMNS = _samples(289, len(_HEM))


def _sew_band(shell: np.ndarray, band: np.ndarray, lace: bool) -> None:
    """Attach the ribbon to its own pleat, easing the fluted edge out below it."""
    start = shell[-3 if lace else -2]
    end = shell[-1]
    onset = 0.30 if lace else 0.58
    t = np.linspace(onset, 1, 5)[:, None, None]
    band[:5] = start + t * (end - start)
    band[5:7] = end + np.array([1 / 3, 2 / 3])[:, None, None] * (band[-1] - end)
    # A straight strip across a twisted quad can cut through its diagonal.
    # Give the piping more room only at the sharpest changes of the grain.
    twist = np.linalg.norm(np.diff(end - start, axis=0), axis=1)
    local = np.maximum(twist, np.roll(twist, 1))
    welt = np.minimum(0.011, 0.0025 + 0.33 * np.r_[local, local[0]])
    gap = np.full(band.shape[:2], 0.005)
    gap[:4] = welt
    gap[4:6] = np.maximum(0.006, welt)
    radial = band[:, :, (0, 2)] - (0, -0.016)
    band[:, :, (0, 2)] += radial * (gap / np.linalg.norm(radial, axis=2))[:, :, None]


def _profile_normals(layer: np.ndarray, grid: np.ndarray, nor: np.ndarray) -> None:
    # Each seam has two UV corners at the same position. Use a periodic
    # tangent for both, and run the normal along the new grain.
    around = np.roll(layer[:, :-1], -1, axis=1) - np.roll(layer[:, :-1], 1, axis=1)
    normal = np.cross(around, np.gradient(layer[:, :-1], axis=0))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    if np.sum(normal * nor[grid[:, :-1]]) < 0:
        normal *= -1
    nor[grid[:, :-1]] = normal
    nor[grid[:, -1]] = normal[:, 0]


def fit_skirts(panels: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
    """Work outside-in. Each layer follows its immediate neighbor up to the hem."""
    center = np.array([0.0, -0.016], dtype=np.float32)
    for name, panel in SKIRT_PANELS.items():
        pos, nor, tris = panels[name]
        piece = list(_pieces(tris))[panel]
        if len(piece) != 23 * 256 * 2 or np.ptp(piece[0]) != 258:
            raise ValueError(f"Unexpected skirt pattern for {name}")
        grid = np.arange(piece.min(), piece.max() + 1).reshape(24, 257)[_SKIRT_ROWS[name]]
        layer = pos[grid]
        if name == "Gemini_Velour":
            shell = layer
            continue
        if name == "Gemini_Satin":
            guide = shell[[2, 3, 4, 5, 6, 7, 9]]
        elif name == "Gemini_Lilac":
            guide = shell
        else:
            guide = shell[2:]
        # Follow the previous pleat direction but keep the original fullness
        # where recessed. Leave at least 5 mm under the outer ring.
        direction = guide[:, :, (0, 2)] - center
        radius = np.linalg.norm(direction, axis=2)
        inner = np.linalg.norm(layer[:len(guide), :, (0, 2)] - center, axis=2)
        ratio = np.minimum(radius - 0.005, inner) / radius
        layer[:len(guide)] = guide
        layer[:len(guide), :, (0, 2)] = center + direction * ratio[:, :, None]
        if name == "Gemini_CorsetInset":
            layer[-2] = layer[-3] * 0.35 + layer[-1] * 0.65
        pos[grid] = layer
        _profile_normals(layer, grid, nor)
        shell = layer
        if name in ("Gemini_Satin", "Gemini_CorsetInset"):
            lace = name == "Gemini_CorsetInset"
            trim, shading, faces = panels["Gemini_Lace" if lace else "Gemini_IrisSilk"]
            piece = list(_pieces(faces))[1 if lace else 2]
            ids = np.arange(piece.min(), piece.max() + 1).reshape(8, 289)[:, _FLOUNCE_COLUMNS]
            band = trim[ids]
            _sew_band(layer[:, _HEM], band, lace)
            trim[ids] = band
            _profile_normals(band, ids, shading)
            if not lace:
                piping = band[-1]
    return piping


def _ease(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def bind_front_pleats(pos: np.ndarray, joints: np.ndarray, weights: np.ndarray,
                       bones: dict[str, int]) -> None:
    """Let the raised thigh carry the front folds without widening the skirt at rest."""
    # Measure the same smooth region in meters on the shell, lining, lace and
    # clasps. Taper to zero at the belt, at the center fold and on both sides.
    x, y, z = pos.T
    side = np.abs(x)
    lift = 0.5 * _ease((0.944 - y) / 0.122) * _ease((z - 0.012) / 0.096)
    lift *= _ease((side - 0.035) / 0.129) * _ease((0.287 - side) / 0.078)
    flounce = np.isin(joints, [bones["Flounce.l"], bones["Flounce.r"]])
    region = ((weights > 0) & flounce).any(axis=1) & (lift > 0)
    if weights[region, 3].any():
        raise ValueError("Gemini skirt has no free influence for the thigh")
    joints[region, 3] = np.where(x[region] > 0, bones["NPC L Thigh [LThg]"], bones["NPC R Thigh [RThg]"])
    weights[region, :3] *= 1 - lift[region, None]
    weights[region, 3] = lift[region]

    # Let the shell and its piping follow the waist under each cuff. A
    # planted hip can otherwise swing this part of the skirt into the lace.
    waist = 0.42 * _ease((side - 0.177) / 0.056)
    waist *= _ease((y - 0.837) / 0.075) * _ease((0.995 - y) / 0.062)
    waist *= _ease((z + 0.070) / 0.080) * _ease((0.135 - z) / 0.074)
    near_cuff = ((weights > 0) & flounce).any(axis=1) & (waist > 0)
    free = weights[near_cuff] == 0
    if not free.any(axis=1).all():
        raise ValueError("Gemini skirt has no free influence for the waist")
    slot = free.argmax(axis=1)
    joints[near_cuff, slot] = bones["NPC Spine [Spn0]"]
    weights[near_cuff] *= 1 - waist[near_cuff, None]
    weights[near_cuff, slot] = waist[near_cuff]


_TRAIN_ROWS = np.r_[0:48:2, 47]
_TRAIN_COLUMNS = np.r_[2 * _samples(32, 20), 63]


def fit_train(pos: np.ndarray, nor: np.ndarray) -> dict[int, np.ndarray]:
    """Widen the opening at the back of the skirt and return the six welt guides."""
    if len(pos) != 2 * 48 * 64:
        raise ValueError("Unexpected Gemini train layout")
    x, y, z = pos.T
    shoulder = np.exp(-((y - 0.86) / 0.17)**2 - ((z + 0.325) / 0.129)**2)
    width = shoulder * np.clip(1.10 - np.abs(x) / 0.28, 0, 1)
    x += np.sign(x) * 0.095 * width
    z += 0.045 * width
    guides = {}
    for index, panel, normals in zip((494, 586), pos.reshape(2, 48, 64, 3), nor.reshape(2, 48, 64, 3)):
        surface = np.cross(np.gradient(panel, axis=0), np.gradient(panel, axis=1))
        surface /= np.linalg.norm(surface, axis=2, keepdims=True)
        normals[:] = surface if np.sum(normals * surface) > 0 else -surface
        # Both original side cords stop one row short of the bottom return.
        guides[index] = panel[_TRAIN_ROWS, 0]
        guides[index + 1] = panel[_TRAIN_ROWS, -1]
        guides[index + 2] = panel[-1, _TRAIN_COLUMNS]
    return guides


_GARTER = np.arange(0, 73, 2)


def fit_garters(panels: dict) -> dict[int, np.ndarray]:
    """Sew each lace return to its velvet band and seat both rolled edges."""
    guides = {}
    for side, velvet, lace, start in ((1, 49, 2, 750), (-1, 57, 3, 813)):
        for name, index in (("Gemini_Velour", velvet), ("Gemini_Lace", lace)):
            pos, normals, tris = panels[name]
            piece = list(_pieces(tris))[index]
            grid = np.arange(piece.min(), piece.max() + 1).reshape(5, 73)[:, _GARTER]
            fabric = pos[grid]
            radial = fabric[0][:, (0, 2)] - (side * 0.122, 0.030)
            radial /= np.linalg.norm(radial, axis=1, keepdims=True)
            if name == "Gemini_Velour":
                # The rigid clasp follows the thigh while skin on the outer
                # quadriceps also follows the calf. Ease just that arc for flexion.
                flex = np.maximum(0, radial @ (side, 1) / np.sqrt(2))
                t = np.linspace(0, 1, 5)[:, None]
                ease = 0.0005 + 0.0026 * flex**4 + 0.0007 * t
                fabric[:, :, (0, 2)] += ease[:, :, None] * radial
                fabric[:, :, 1] += 0.002 * t
                seam = fabric[0].copy()
                edge = start + 1
            else:
                # Limit the flare of the lace to keep it close to the thigh at
                # the lower welt. The first ring is shared with the velvet.
                fabric[-1][:, (0, 2)] = seam[:, (0, 2)] + 0.00065 * radial
                fabric[:] = np.linspace(seam, fabric[-1], 5)
                edge = start
            # Ease the inner welt in at the knee. Both sides of the seam
            # start from the same unadjusted ring, including the gold piping.
            inside = _ease((0.117 - side * fabric[:, :, 0]) / 0.041)
            lower = _ease((0.635 - fabric[:, :, 1]) / 0.025)
            fabric[:, :, 0] += side * 0.00147 * inside * lower
            pos[grid] = fabric
            _profile_normals(fabric, grid, normals)
            guide = fabric[-1].copy()
            guide[:, (0, 2)] += 0.00085 * radial
            guides[edge] = guide
    return guides


_BOOT_ROWS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17, 19, 21, 23, 25]
_BOOT_COLUMNS = np.arange(0, 97, 3)


def fit_boots(panels: dict) -> dict[int, np.ndarray]:
    """Sew the 64-sided tread to the 32-sided upper, from the heel to the toe."""
    boots, normals, _ = panels["Gemini_Boot"]
    soles = panels["Gemini_Onyx"][0]
    if len(boots) != 2 * 26 * 97 or len(soles) != 2 * 7 * 65:
        raise ValueError("Unexpected Gemini shoe layout")

    guides = {}
    for start, ids, sole in zip((701, 764), np.arange(len(boots)).reshape(2, 26, 97), soles.reshape(2, 7, 65, 3)):
        upper = boots[ids]
        # Lift the rear welt and taper the lift away before the first eyelet.
        # Keep the heel and toe pivots of the authored walk untouched.
        rise = 0.019 * (1 - _ease((upper[1, :, 2] + 0.018) / 0.090))
        upper[1:7, :, 1] += np.linspace(1, 0, 6)[:, None] * rise
        z = sole[1, :, 2]
        arch = 0.020 * _ease((z + 0.002) / 0.020) * (1 - _ease((z - 0.040) / 0.039))
        lift = 0.019 * (1 - _ease((sole[5, :, 2] + 0.018) / 0.090))
        sole[1:3, :, 1] += arch
        sole[3, :, 1] += 0.65 * arch + 0.45 * lift
        sole[4:6, :, 1] += lift
        sole[6, ::2] = upper[1, _BOOT_COLUMNS]
        boots[ids] = upper
        _profile_normals(upper, ids, normals)

        # Capture the exact loops that survive resampling. Move the centers
        # fractionally out of the leather to expose the rolled metal section.
        guides[start] = sole[5]
        for offset, row in enumerate((6, 17, 23, 25), 1):
            border = upper[row, _BOOT_COLUMNS]
            tangent = np.roll(border[:-1], -1, axis=0) - np.roll(border[:-1], 1, axis=0)
            outside = np.cross(tangent, [0, 1, 0])
            outside /= np.linalg.norm(outside, axis=1, keepdims=True)
            guides[start + offset] = border + 0.00055 * np.vstack((outside, outside[0]))
    return guides


def platform(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bridge the arch without a center fan that would fill in the heel cutout."""
    parts, flat = [], []
    for piece in _pieces(tris):
        ids = np.arange(piece.min(), piece.max() + 1).reshape(7, 65)
        left = np.arange(32)
        right = 64 - left
        treads = np.column_stack((left, right, left + 1, left + 1, right, right - 1))
        bed = ids[1, treads.reshape(-1, 3)[1:-1]]
        wall = _loft(ids[1:6], False, (None, None))
        a, b, c = ids[5, :-1:2], ids[5, 1::2], ids[5, 2::2]
        u, v = ids[6, :-1:2], ids[6, 2::2]
        seam = np.column_stack((a, b, u, b, v, u, b, c, v)).reshape(-1, 3)
        parts.extend((bed, wall, seam))
        flat.append(np.arange(len(bed) + len(wall) + len(seam)) < len(bed))
    vertices, indices = np.unique(np.concatenate(parts), return_inverse=True)
    return vertices, indices.reshape(-1, 3), np.concatenate(flat)


def tail_plume(pos: np.ndarray, nor: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sweep the tail through the train opening and keep the curl on its original bones."""
    core = 73 * 29
    if len(pos) != core + 2600 * 8 or len(tris) != 4032 + 2600 * 6:
        raise ValueError("Unexpected tail core or guard-hair pattern")
    spine = pos[:core].reshape(73, 29, 3)[:, :-1].mean(1)
    # Smoothly turn away from the skirt. The bend runs out before the tail bow.
    t = np.clip(uv[:, 1] / 0.625, 0.0, 1.0)
    arch = 4 * t * (1 - t)
    shift = np.column_stack((-0.048 * arch**1.55, 0.009 * arch**2.35, -0.078 * arch**2.35))
    turned = spine + shift[:core:29]

    def tangents(curve):
        tangent = np.gradient(curve, axis=0)
        return tangent / np.linalg.norm(tangent, axis=1, keepdims=True)

    # Rotate each section along the new tangent so it retains its thickness.
    start, end = tangents(spine), tangents(turned)
    row = np.rint(uv[:, 1] * 72).astype(int)
    axis = np.cross(start, end)[row]
    divisor = 1 + np.sum(start * end, axis=1, keepdims=True)[row]

    def rotate(v):
        delta = np.cross(axis, v)
        return v + delta + np.cross(axis, delta) / divisor

    pos[:] = spine[row] + shift + rotate(pos - spine[row])
    nor[:] = rotate(nor)
    grid = np.arange(core).reshape(73, 29)
    rows = _curve_rows(pos[grid], 39)
    shell = _loft(grid[rows][:, _samples(29, 17)], False, (None, None))
    # Keep wide locks full through the middle, and taper the fine hairs
    # individually. This preserves the authored distribution of roots.
    cards = np.arange(core, len(pos)).reshape(-1, 8)
    ends = cards[:, -2:]
    for stream in (pos, nor, uv):
        stream[ends[:, 0]] = stream[ends].mean(1)
    nor[ends[:, 0]] /= np.linalg.norm(nor[ends[:, 0]], axis=1, keepdims=True)
    widths = np.linalg.norm(pos[cards[:, 2]] - pos[cards[:, 3]], axis=1)
    fine, wide = np.split(cards[np.argsort(widths, kind="stable")], [-700])
    plumes = wide[:, [[0, 3, 1], [0, 2, 3], [2, 6, 3]]].reshape(-1, 3)
    ids, indices = np.unique(np.vstack((shell, fine[:, [0, 6, 1]], plumes)), return_inverse=True)
    return ids, indices.reshape(-1, 3)


def fit_accessories(name: str, pos: np.ndarray, nor: np.ndarray, tris: np.ndarray,
                    joints: np.ndarray, weights: np.ndarray, tail_joint: int) -> None:
    """Fit the waist pendant, chain, tail bow, shoe laces and toe settings."""
    mounts = {"Gemini_Gilt": range(326, 344), "Gemini_Ivory": (56,), "Gemini_Iolite": (18,)}
    chains = {"Gemini_Gilt": (*range(344, 391), *range(419, 466)),
              "Gemini_Ivory": (*range(57, 62), *range(67, 72))}
    tails = {"Gemini_Gilt": (315, 316, 317, 321, 322, 323), "Gemini_IrisSilk": (4, 6)}
    if name not in (*mounts, "Gemini_IrisSilk", "Gemini_Lilac", "Gemini_Velour"):
        return
    for i, piece in enumerate(_pieces(tris)):
        ids = slice(piece.min(), piece.max() + 1)
        p, n = pos[ids], nor[ids]
        if i in mounts.get(name, ()):
            # Tilt the pendant towards the skirt, including the inlay and prongs.
            c, s = np.cos(0.39), np.sin(0.39)
            turn = np.array([[c, -s], [s, c]])
            p[:, 1:] = (p[:, 1:] - (1.044, 0.150)) @ turn + (1.044, 0.160)
            n[:, 1:] = n[:, 1:] @ turn
        elif i in chains.get(name, ()):
            # Move each bead as a solid, with its corresponding chain link.
            t = np.clip((1.047 - p[:, 1].mean()) / 0.080, 0, 1)
            p[:, 2] += 0.023 * t**1.8
        elif i in tails.get(name, ()):
            t = np.maximum((1.048 - p[:, 1]) / 0.108, 0)
            lift = np.array([np.sign(p[:, 0].mean()) * 0.014, 0.038, 0.059])
            p += t[:, None]**1.6 * lift
            slope = -1.6 * t**0.6 / 0.108
            n[:, 1] -= (n @ lift) * slope / (1 + lift[1] * slope)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
        elif ((name == "Gemini_Velour" and 38 <= i <= 41) or
              (name == "Gemini_Gilt" and 678 <= i <= 700) or
              (name == "Gemini_Iolite" and i == 27)):
            # Bind the entire mount to Tail.08, at the center of the curl.
            joints[ids] = (tail_joint, 0, 0, 0)
            weights[ids] = (1, 0, 0, 0)
            # Face the little bow outwards at the low point of the tail curl.
            c, s = np.cos(0.44), np.sin(0.44)
            turn = np.array([[c, s], [-s, c]])
            p[:, (0, 2)] = (p[:, (0, 2)] - (0.375, -0.403)) @ turn + (0.387, -0.388)
            p[:, 1] -= 0.008
            n[:, (0, 2)] = n[:, (0, 2)] @ turn
        elif (name == "Gemini_Gilt" and i in (748, 811)) or (name == "Gemini_Ivory" and i in (77, 78)):
            # Lay the ivory inlay and its setting along the slope of the toe box.
            c, s = np.cos(1.12), np.sin(1.12)
            turn = np.array([[c, -s], [s, c]])
            p[:, 1:] = (p[:, 1:] - (0.058, 0.171)) @ turn + (0.0553, 0.171)
            n[:, 1:] = n[:, 1:] @ turn
        elif name == "Gemini_Lilac" and (2 <= i <= 12 or 15 <= i <= 25):
            # Arch the bottom cross-laces over the toe, with both ends seated
            # on the eyelets. Offset complete rings to preserve the lace section.
            rows = p.reshape(-1, 8, 3)
            height = rows[:, :, 1].mean(1)
            t = np.linspace(0, 1, len(rows))
            vault = np.minimum(1, 8 * t * (1 - t))
            toe = np.maximum((0.102 - height) / 0.018, 0)
            rows[:, :, 2] += (0.0014 + 0.0068 * toe * vault)[:, None]
        elif name == "Gemini_Gilt" and (706 <= i <= 717 or 769 <= i <= 780):
            p[:, 2] += 0.0014


# Each value is a number of samples, an explicit row/column list, or None
# where the entire rolled edge is rebuilt as a solid metal welt in gilt().
PANEL_SAMPLES = {
    "Gemini_Lace": {(6, 289): (3, 145), (8, 289): (_FLOUNCE_ROWS, _FLOUNCE_COLUMNS), (5, 73): (3, _GARTER)},
    "Gemini_StarLace": {(4, 113): (3, _CUFF), (7, 97): (4, 49)},
    "Gemini_NightRibbon": {(4, 113): (4, _CUFF), (5, 145): (5, 73)},
    "Gemini_Train": {(48, 64): (_TRAIN_ROWS, _TRAIN_COLUMNS)},
    "Gemini_Boot": {(26, 97): (_BOOT_ROWS, _BOOT_COLUMNS)},
    "Gemini_Velour": {
        (16, 7): (5, 4), (5, 113): (3, _CUFF),
        (24, 41): (np.r_[2 * _BOW_EDGE, 22, 23], _BOW_END * 2),
        (22, 17): (np.r_[2 * _BOW_EDGE, 21], _RIBBON_END * 2),
        (42, 145): (16, 73), (145, 10): (73, 5), (6, 73): (6, _COLLAR),
        (24, 257): (_SKIRT_ROWS["Gemini_Velour"], _HEM), (257, 8): None,
        (14, 15): (6, 7), (3, 73): (3, 25), (11, 7): (4, 4), (5, 73): (3, _GARTER),
    },
    "Gemini_IrisSilk": {
        (8, 289): (_FLOUNCE_ROWS, _FLOUNCE_COLUMNS), (24, 41): (np.r_[2 * _WAIST_EDGE, 21, 22, 23], _BOW_END * 2),
        (22, 17): (np.r_[2 * _BOW_EDGE, 21], _RIBBON_END * 2), (11, 29): (6, 13),
    },
    "Gemini_Satin": {
        (24, 113): (10, _CUFF), (11, 29): (5, 11), (26, 25): (np.r_[0:24:2, 25], 7),
        (24, 257): (_SKIRT_ROWS["Gemini_Satin"], _HEM), (257, 8): (_HEM, 4), (28, 7): (12, 4),
    },
    "Gemini_Lilac": {
        (24, 257): (_SKIRT_ROWS["Gemini_Lilac"], _HEM), (257, 8): None,
        (13, 8): (8, 5), (9, 8): (7, 5), (12, 7): (5, 4),
    },
    "Gemini_CorsetInset": {(42, 24): (np.r_[0:42:2, 41], 13), (24, 257): (_SKIRT_ROWS["Gemini_CorsetInset"], _HEM)},
}


def _control_quads(tris: np.ndarray) -> np.ndarray:
    """Recover the original control quads, keeping all cut edges intact.

    Each source corner is two triangles from a single subdivision step.
    Restore an edge only when both adjacent quads survive the original cut.
    """
    pairs = tris.reshape(-1, 2, 3)
    if not (np.array_equal(pairs[:, 0, 0], pairs[:, 1, 0])
            and np.array_equal(pairs[:, 0, 2], pairs[:, 1, 1])):
        raise ValueError("Unknown subdivision pattern")
    centers = pairs[:, 0, 2]
    fans = np.split(pairs, np.flatnonzero(np.diff(centers)) + 1)
    full = [fan for fan in fans if len(fan) == 4]
    edges = np.bincount(np.concatenate([fan[:, 0, 1] for fan in full]))
    result = []
    for fan in fans:
        if len(fan) < 4:
            result.extend(fan.reshape(-1, 3))
            continue
        corners, mid, poles = fan[:, 0].T
        if not np.array_equal(mid, np.roll(fan[:, 1, 2], -1)):
            raise ValueError("Unexpected subdivided edge order")
        if np.all(edges[mid] == 2):
            result.extend(corners[[[0, 1, 2], [0, 2, 3]]])
            continue
        for a, b, c in zip(corners, mid, np.roll(corners, -1)):
            if edges[b] == 2:
                result.append((a, c, poles[0]))
            else:
                result.extend(((a, b, poles[0]), (b, c, poles[0])))
    return np.asarray(result)


def pair_stockings(panels: dict, charts: dict) -> None:
    """Give both sides of the 1.05 mm sheer layer the same topology and skinning.

    The stocking is an offset of a subset of the original body. Its UVs identify
    corresponding vertices even on split seams. Two independent decimations
    cause the underlying skin to poke through at the knee during GeminiWalk.
    """
    skin, normals, body = panels["Gemini_Body"]
    fabric, fabric_normals, stocking = panels["Gemini_Pearl"]
    lookup = {tuple(uv): i for i, uv in enumerate(charts["Gemini_Body"])}
    shared = np.array([lookup[tuple(uv)] for uv in charts["Gemini_Pearl"]])
    if not np.allclose(fabric, skin[shared] + 0.00105 * normals[shared], atol=1e-7, rtol=0):
        raise ValueError("Gemini stocking no longer matches the original body")

    faces = {tuple(f): i for i, f in enumerate(np.sort(body, axis=1))}
    bare = np.ones(len(body), dtype=bool)
    for f in np.sort(shared[stocking], axis=1):
        bare[faces[tuple(f)]] = False
    pattern = _control_quads(stocking)
    panels["Gemini_Pearl"] = fabric, fabric_normals, pattern
    panels["Gemini_Body"] = skin, normals, np.vstack((_control_quads(body[bare]), shared[pattern]))


def fabric_panels(name: str, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Simplify both sides of each ribbon with the same border samples."""
    pieces = []
    for piece in _pieces(tris):
        if name == "Gemini_Velour" and len(piece) == 3264:
            pieces.append(_control_quads(piece))
            continue
        if name == "Gemini_IrisSilk" and len(piece) == 32:
            pieces.append(piece)
            continue
        width = int(np.ptp(piece[0])) - 1
        grid = np.arange(piece.min(), piece.max() + 1).reshape(-1, width)
        cuts = PANEL_SAMPLES[name][grid.shape]
        if len(piece) != (grid.shape[0] - 1) * (width - 1) * 2:
            raise ValueError(f"Unexpected source panel for {name}")
        if cuts is None:
            continue
        rows, cols = cuts
        length = _samples(len(grid), rows) if isinstance(rows, int) else rows
        across = _samples(width, cols) if isinstance(cols, int) else cols
        faces = _loft(grid[length][:, across], False, (None, None))
        pieces.append(faces if piece[0, 0] == grid[0, 0] else faces[:, ::-1])
    ids, indices = np.unique(np.concatenate(pieces), return_inverse=True)
    return ids, indices.reshape(-1, 3)


def _flyaway(grid: np.ndarray, index: int) -> np.ndarray:
    """Lift a tapered secondary lock off a broad wave, nesting its root in the parent."""
    # Each style has an independent crest height, lateral sweep and tip flick.
    offset, reach, flick, width = {
        0: (-0.010, 0.019, 0.020, 0.29),
        1: (0.010, -0.017, -0.039, 0.23),
        3: (0.012, 0.021, 0.036, 0.28),
        4: (-0.013, -0.026, -0.046, 0.20),
        5: (0.008, -0.025, 0.031, 0.34),
        6: (-0.008, 0.025, 0.034, 0.23),
        8: (0.014, -0.020, -0.026, 0.32),
    }[index]
    center = grid.mean(1, keepdims=True)
    t = np.linspace(0.0, 1.0, len(grid))[:, None]
    layer = center + (grid - center) * width
    layer[:, :, 0] += offset * np.sin(np.pi * t) + reach * np.sin(2 * np.pi * t) + flick * t**4
    layer[:, :, 1] += (0.036 + 0.012 * (index % 3)) * t**3
    layer[:, :, 2] += 0.010 - 0.032 * np.sin(np.pi * t) - (0.008 + width * 0.03) * t
    return layer


def eye_shells(uv: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample the visible hemisphere evenly, including the pupil and both limbi.

    The exported grid has 93 latitude lines. Its rear cut removes a variable
    number of hidden columns per line. Cropping to the shared front arc keeps
    each eye a single connected patch and preserves the original painted gaze.
    """
    if len(uv) != 19948 or len(tris) != 38020:
        raise ValueError("Unexpected Gemini eye layout")
    pieces = []
    for eye in np.split(np.arange(len(uv)), 2):
        rows = np.split(eye, np.flatnonzero(np.diff(uv[eye, 1])) + 1)
        if len(rows) != 93 or min(map(len, rows)) != 84:
            raise ValueError("Unexpected eye latitude grid")
        grid = []
        columns = _samples(84, 23)
        for i in _samples(93, 23)[1:-1]:
            row = rows[i]
            grid.append(row[(len(row) - 84) // 2 + columns])
        pieces.append(_loft(np.array(grid), False, (rows[0][73], rows[-1][73])))
    ids, indices = np.unique(np.concatenate(pieces), return_inverse=True)
    return ids, indices.reshape(-1, 3)


def hair_locks(name: str, pos: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, ...]:
    """Resample each loft independently. UV0 keeps the paint atlas, UV1 follows arc length."""
    fringe = name == "Gemini_ToonBangs"
    # Each source island occupies a contiguous vertex interval. A cut between
    # islands has no triangle spanning it, even when the locks overlap in space.
    delta = np.bincount(tris.min(1), minlength=len(pos)) - np.bincount(tris.max(1), minlength=len(pos))
    ends = np.flatnonzero(delta.cumsum() == 0) + 1
    if len(ends) != (12 if fringe else 104):
        raise ValueError(f"Unexpected source islands in {name}")
    chart = np.empty_like(uv)
    sources, points, pieces, secondary = [], [], [], []
    count_out = 0

    def add(ids, xyz, indices, coords):
        nonlocal count_out
        sources.append(ids)
        points.append(xyz)
        pieces.append(indices + count_out)
        secondary.append(coords)
        count_out += len(ids)

    starts = np.searchsorted(np.maximum.accumulate(tris.max(1)), np.r_[0, ends[:-1]])
    long_index = 0
    for ids, start in zip(np.split(np.arange(len(pos)), ends[:-1]), starts):
        rings, cols, count, wrap, caps = _lock_profile(ids, fringe)
        rows = _curve_rows(pos[rings], count)
        selected = rings[rows][:, cols]
        if len(ids) == 1080:
            # The last section collapses to a point. An end fan here would
            # double back along the narrowest tips and create dark wedges.
            caps = (caps[0], rings[-1, 7])
            selected = selected[:-1]
        faces = _loft(selected, wrap, caps)
        first = tris[start] - ids[0]
        # The core starts at a pole. All other pieces start with the 0-1 edge.
        reverse = first[0] != 0 if len(ids) == 607 else not np.any((first == 0) & (np.roll(first, -1) == 1))
        if reverse:
            faces = faces[:, ::-1]
        guide = pos[rings].mean(1)
        distance = np.r_[0, np.linalg.norm(np.diff(guide, axis=0), axis=1).cumsum()]
        width = uv[rings[0], 0]
        chart[rings, 0] = (width - width.min()) / np.ptp(width)
        chart[rings, 1] = (distance / distance[-1])[:, None]
        for i, cap in enumerate(caps):
            if isinstance(cap, np.integer):
                chart[cap] = (0.5, i)
        src, idx = np.unique(faces, return_inverse=True)
        idx = idx.reshape(-1, 3)
        add(src, pos[src], idx, chart[src])

        if len(ids) == 402 and int((uv[ids[0], 0] - 5) * 5) in (0, 1, 5, 6, 8, 12):
            # Return the visible braid behind the ear, around the bun core.
            # Reflect its winding along with the depth, keeping the atlas strips.
            reverse_wrap = pos[src].copy()
            reverse_wrap[:, 2] = 0.018 - (reverse_wrap[:, 2] - 0.018) * 0.84
            add(src, reverse_wrap, idx[:, ::-1], chart[src])

        if len(ids) == 1040:
            if long_index not in (2, 7):
                layer = _flyaway(pos[rings], long_index)
                detail = rings[_curve_rows(layer, 15)][:, [0, 3, 7, 10, 13]]
                faces = _loft(detail, True, ("fan", "fan"))
                src, idx = np.unique(faces, return_inverse=True)
                idx = idx.reshape(-1, 3)
                xyz = layer.reshape(-1, 3)[src - ids[0]]
                add(src, xyz, idx[:, ::-1] if reverse else idx, chart[src])
            long_index += 1

    return np.concatenate(sources), np.concatenate(pieces), np.concatenate(secondary), np.concatenate(points)


# Long and short pipes have very different projected lengths. Leave room
# for actual cut stones, loops, beads and folded skirt edging.
_PIPE_SEGMENTS = {
    (16, 6): 4, (57, 6): 17,
    (15, 5): 5, (73, 6): 26, (21, 6): 14, (22, 6): 15, (13, 6): 10,
    (17, 6): 14, (11, 7): 3, (2, 6): 1,
}


def _tube(center: np.ndarray, radius: np.ndarray, sides: int, closed: bool) -> np.ndarray:
    """A continuous prism around the guide, including matching seam vertices."""
    if closed:
        centers = center[:-1]
        tangent = np.roll(centers, -1, axis=0) - np.roll(centers, 1, axis=0)
        tangent = np.vstack((tangent, tangent[0]))
    else:
        tangent = np.gradient(center, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    # Transport the transverse frame so a pipe never rolls at a pole.
    first = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    x = np.empty_like(center)
    for i, direction in enumerate(tangent):
        first = first - direction * np.dot(first, direction)
        first /= np.linalg.norm(first)
        x[i] = first
    y = np.cross(tangent, x)
    angle = np.zeros(len(center))
    if closed:
        residual = np.arctan2(np.dot(x[0], y[-1]), np.dot(x[0], x[-1]))
        angle = np.linspace(0, residual, len(center))
    theta = angle[:, None] + np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.cos(theta)[:, :, None] * x[:, None] + np.sin(theta)[:, :, None] * y[:, None]
    points = center[:, None] + radius[:, None, None] * ring
    points[:, -1] = points[:, 0]
    if closed:
        points[-1] = points[0]
    return points.astype(np.float32)


def _pearl(center: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Faceted head on a tiny setting."""
    axes = np.eye(3, dtype=np.float32) * radius
    points = center + np.vstack((axes, -axes))
    faces = np.asarray([[0, 1, 2], [1, 3, 2], [3, 4, 2], [4, 0, 2],
                        [1, 0, 5], [3, 1, 5], [4, 3, 5], [0, 4, 5]])
    return points, faces


def _tail_opening(panels: dict) -> np.ndarray:
    """Project an oval eyelet onto the actual back pleat of the outer skirt."""
    pos, _, tris = panels["Gemini_Velour"]
    face = list(_pieces(tris))[SKIRT_PANELS["Gemini_Velour"]]
    ids = np.arange(face.min(), face.max() + 1).reshape(24, 257)
    grid = ids[_SKIRT_ROWS["Gemini_Velour"]][:, _HEM]
    fabric = pos[_loft(grid, False, (None, None))]
    fabric = fabric[fabric[:, :, 2].max(1) < 0]
    # Project in XY. Restrict to the back half so the Z hit is unambiguous.
    a, b, c = fabric.transpose(1, 0, 2)
    e, f = b - a, c - a
    area = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    angle = np.linspace(0, 2 * np.pi, 25)
    outline = np.column_stack((0.014 + 0.028 * np.cos(angle) - 0.005 * np.sin(angle),
                               0.980 + 0.026 * np.sin(angle)))
    path = []
    for x, y in outline:
        u = ((x - a[:, 0]) * f[:, 1] - (y - a[:, 1]) * f[:, 0]) / area
        v = ((y - a[:, 1]) * e[:, 0] - (x - a[:, 0]) * e[:, 1]) / area
        hit = (u >= 0) & (v >= 0) & (u + v <= 1)
        if not np.any(hit):
            raise ValueError("Tail opening falls outside the skirt")
        z = (a[:, 2] + u * e[:, 2] + v * f[:, 2])[hit].min()
        path.append([x, y, z - 0.0015])
    return np.array(path, dtype=np.float32)


def gilt(pos: np.ndarray, uv: np.ndarray, tris: np.ndarray, guides: dict[int, np.ndarray],
         panels: dict, flounce: np.ndarray):
    """Preserve continuous pipes, faceted stars, anchored clasps and draped chains."""
    sources, points, uvs, pieces, flat = [], [], [], [], []
    chain = []
    vertex_count = 0

    def add(ids, xyz, coords, faces, faceted=False):
        nonlocal vertex_count
        sources.append(ids)
        points.append(xyz)
        uvs.append(coords)
        pieces.append(faces + vertex_count)
        flat.append(np.full(len(faces), faceted, dtype=bool))
        vertex_count += len(ids)

    def pipe(ids, center, radius, sides, closed):
        xyz = _tube(center, radius, sides, closed)
        rows = np.arange(len(xyz) * (sides + 1)).reshape(len(xyz), -1)
        indices = _loft(rows, False, (None, None))
        v = np.r_[0, np.linalg.norm(np.diff(center, axis=0), axis=1).cumsum()]
        coords = np.stack(np.meshgrid(np.linspace(0, 1, sides + 1), v / v[-1]), axis=-1)
        src = np.repeat(ids, sides + 1)
        if closed:
            src[-(sides + 1):] = src[:sides + 1]
        add(src, xyz.reshape(-1, 3), coords.reshape(-1, 2).astype(np.float32), indices)

    def stud(source, center, radius):
        verts, faces = _pearl(center, radius)
        coords = np.array([[1, 0.5], [0.5, 1], [0.5, 0.5], [0, 0.5], [0.5, 0], [0.5, 0.5]], dtype=np.float32)
        add(np.full(6, source), verts, coords, faces, True)

    def flush_chain():
        if not chain:
            return
        anchors, guide = zip(*chain)
        path = np.asarray(guide)
        rows = _curve_rows(path[:, None], (len(path) + 1) // 2 + 1)
        pipe(np.asarray(anchors)[rows], path[rows], np.full(len(rows), 0.00094), 3, False)
        chain.clear()

    for index, piece in enumerate(_pieces(tris)):
        ids = np.arange(piece.min(), piece.max() + 1)
        if index == 310:
            # Use the same pelvis binding as the belt for the tail opening.
            pipe(np.full(25, ids[0]), _tail_opening(panels), np.full(25, 0.0024), 4, True)
        elif index == 678:
            # Gilt band securing the ribbon. Follow the tangent of the curl.
            t = np.linspace(0, 2 * np.pi, 25)
            ring = np.column_stack((np.cos(t), np.sin(t)))
            center = np.array([0.378, 0.534, -0.446])
            loop = center + ring @ np.array([[0.010, 0.041, -0.002], [0.008, 0.0, 0.046]])
            pipe(np.full(len(t), ids[0]), loop, np.full(len(t), 0.003), 4, True)
        if len(ids) == 96 and len(piece) == 32:
            flush_chain()
            if np.ptp(pos[ids], axis=0).max() < 0.024:
                sectors = ids.reshape(8, 12)
                ring = sectors[:, :2]
                tips = sectors[:, [8, 11]]
                faces = np.vstack((np.column_stack((ring, tips[:, 0])),
                                   np.column_stack((ring[:, ::-1], tips[:, 1]))))
                selected, idx = np.unique(faces, return_inverse=True)
                add(selected, pos[selected], uv[selected], idx.reshape(-1, 3), True)
            else:
                add(ids, pos[ids], uv[ids], piece - ids[0], True)
            continue
        width = int(np.ptp(piece[0])) - 1
        grid = ids.reshape(-1, width)
        xyz = pos[grid[:, :-1]]
        center = xyz.mean(1)
        radius = np.linalg.norm(xyz - center[:, None], axis=2).mean(1)
        closed = np.linalg.norm(center[-1] - center[0]) < 0.00001
        if grid.shape == (9, 5) and closed:
            link = center[:-1].mean(0)
            if index in (497, 589):
                # Seat the chain in the point of the train, on its original bone.
                link = guides[index - 1][0]
                stud(ids[0], link, 0.0034)
            if chain and np.linalg.norm(chain[-1][1] - link) > 0.009:
                flush_chain()
            chain.append((grid[0, 0], link))
            continue
        flush_chain()
        if grid.shape in ((6, 11), (5, 7), (5, 9)):
            mid = pos[ids].mean(0)
            stud(grid[0, 0], mid, np.linalg.norm(pos[ids] - mid, axis=1).max())
            continue
        if grid.shape == (5, 6):
            # Small claw beads are part of the projecting prong below.
            continue
        if grid.shape == (5, 5):
            base = grid[1, :-1]
            selected = np.r_[base, grid[4, 0]]
            faces = np.column_stack((np.arange(4), np.roll(np.arange(4), -1), np.full(4, 4)))
            add(selected, pos[selected], uv[selected], faces, True)
            continue
        if grid.shape in ((7, 13), (13, 3)):
            add(ids, pos[ids], uv[ids], piece - ids[0])
            continue
        sides = 3
        radius *= 1.34
        # The bodice rim, standing collar and belt have a wider rolled section.
        if index in (72, 137, 138, 139, 310, 311):
            sides = 4
        # Place the cord on the outside of the velvet, following the waist
        # and skirt around their distinct pattern centers.
        if 72 <= index <= 78 or 94 <= index <= 99 or 137 <= index <= 139 or 154 <= index < 310:
            offset = center[:, (0, 2)].copy()
            offset[:, 1] -= -0.016 if index >= 154 else 0.012
            offset /= np.linalg.norm(offset, axis=1, keepdims=True)
            center[:, (0, 2)] += offset * (0.0002 if index >= 154 else 0.0007)
        if index in (88, 89, 109, 110):
            center[:, 2] += 0.0008
        if index == 72:
            rim = center
        if 73 <= index <= 77 or 94 <= index <= 98:
            # The source stays stop one row below the finished neckline.
            # Continue the curve until it meets the nearest span of the rim.
            tip = center[-1] + 0.5 * (center[-1] - center[-2])
            spans = np.diff(rim, axis=0)
            u = np.sum((tip - rim[:-1]) * spans, axis=1) / np.square(spans).sum(1)
            hits = rim[:-1] + np.clip(u, 0, 1)[:, None] * spans
            center = np.vstack((center, hits[np.linalg.norm(hits - tip, axis=1).argmin()]))
            grid = np.vstack((grid, grid[-1]))
            radius = np.r_[radius, radius[-1]]
        if index in (78, 99):
            # Terminate the chain at the end beads on the white insert.
            center, grid, radius = center[2:-1], grid[2:-1], radius[2:-1]
        if index == 152:
            src = _samples(len(grid), len(flounce))
            pipe(grid[src, 0], flounce, radius[src], sides, True)
            continue
        if index in guides:
            path = guides[index]
            if index in (750, 751, 813, 814):
                # Keep the upper welt slightly fuller than the lace edging.
                sides = 4 if index in (751, 814) else 3
                pipe(grid[_GARTER, 0], path, np.full(len(path), 0.0017), sides, True)
                continue
            if len(grid) == 32:
                source = _TRAIN_COLUMNS // 2
            elif len(grid) == 24:
                source = np.r_[0:24, 23]
            else:
                source = _samples(len(grid), len(path))
            pipe(grid[source, 0], path, radius[source], sides, False)
            continue
        if grid.shape == (11, 5):
            rows = _WAIST_EDGE if index in (312, 313, 318, 319) else _BOW_EDGE
        elif grid.shape == (21, 5):
            rows = _BOW_END
        elif grid.shape == (9, 5):
            rows = _RIBBON_END
        elif index in (137, 138, 139):
            rows = _COLLAR
            radius *= 0.86
        elif index in (73, 88, 89, 94, 109, 110, 151, 153, 749, 812):
            rows = np.arange(len(grid))
        elif index in (310, 311, 72):
            rows = np.arange(len(grid))
            radius *= 0.88
        else:
            rows = _curve_rows(center[:, None], _PIPE_SEGMENTS[grid.shape] + 1)
        pipe(grid[rows, 0], center[rows], radius[rows], sides, closed)
    flush_chain()
    return np.concatenate(sources), np.concatenate(pieces), np.concatenate(points), np.concatenate(uvs), np.concatenate(flat)
