"""Stage 25F. Folded waist bow, trains, bell sleeves and fitted trim.

All pattern coordinates are in mm. Preserve 25E's other draws and native
bindings, including the existing belt knot and its set crystal.
"""

from math import pi

import numpy as np

import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonOutfit as fit
import BuildGeminiToonShape as shape
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, circle, read_json, skin, write_json, xyz
from BuildGeminiToonShape import ramp


NAME = "GeminiToonFit_25F"
RIBBON = "GeminiToonRibbon"
BASE = RIBBON + "Base"
# Piece numbers within the 25D swatches. The two upper cuffs and their
# pins stay put. Replace the bell and both faces of the turned hem.
CUFF = {
    "Navy": (6, 7, 8, 9), "Ink": (2, 3, 6, 7), "Filigree": (1, 8),
    "Violet": (4, 6), "Ivory": (6, 7, 8, 9, 11, 12, 13, 14),
    "Lining": (1, 2, 3, 4, 6, 7, 8, 9),
}
REPLACED = {
    **CUFF,
    "Navy": (*CUFF["Navy"], *range(12, 20)),      # trains, wings and lower ribbons
    "Violet": (*CUFF["Violet"], *range(7, 17)),   # facings and returns
    "Ivory": (*CUFF["Ivory"], 17, 18, 21, 22),   # hem piping
    "Filigree": (*range(1, 7), *range(8, 28)),   # cuff hems, jump rings and settings
    "Prism": (1, 2, *range(4, 14)),               # suspended stones
}


class Ribbon(dress.Dress):
    def __init__(self):
        super().__init__()
        self.label = RIBBON
        self.uvs.update({color: [] for color in fabric.CUTS})

    def cut(self, color, points, binding, tile, u, v, *, rows=slice(None), cols=slice(None), reverse=False):
        """Cut a swatch from the grid, sharing positions, UVs and skin at each seam."""
        section = points[rows, cols]
        if isinstance(binding, tuple):
            binding = tuple(a.reshape(*points.shape[:2], 4)[rows, cols].reshape(-1, 4) for a in binding)
        self.panel(color, section, binding, reverse=reverse)
        if color in fabric.CUTS:
            self.uvs[color][-1] = fabric.chart(tile, u[rows, cols], v[rows, cols])

    def embroidered(self, cloth, binding, uv, center, reverse):
        """Inset a four-point glint into four cells of a ribbon, sharing the seam."""
        rows, width, _ = cloth.shape
        p = cloth.reshape(-1, 3)
        j, w = binding
        grid = np.arange(len(p)).reshape(rows, width)
        corners = grid[:-1, :-1]
        y, x = center
        o = grid[y, x]
        keep = np.ones_like(corners, dtype=bool)
        keep[y-1:y+1, x-1:x+1] = False
        rest = corners[keep, None] + [0, width, 1, 1, width, width+1]
        # One notch between each neighbouring pair of tips. Interpolate
        # the pattern coordinates and bone weights at those same notches.
        a = o + np.array([width, 1, -width, -1])
        b = np.roll(a, -1)
        outer = a+b-o
        m = np.arange(len(p), len(p)+4)
        border = np.column_stack((a, outer, m, m, outer, b))
        star = np.column_stack((np.full(4, o), a, m, np.full(4, o), m, b))

        def inset(data):
            return np.vstack([data, .71*data[o]+.145*(data[a]+data[b])])

        p, w, uv = map(inset, (p, w, uv))
        j = np.vstack([j, j[a]])
        for color, faces in (("Navy", np.vstack((rest, border))), ("Lining", star)):
            ids, f = np.unique(faces, return_inverse=True)
            triangles = f.reshape(-1, 3)
            self.add(color, p[ids], triangles[:, ::-1] if reverse else triangles,
                     (j[ids], w[ids]), uv=uv[ids])


def wing(g, sign):
    """Turn the wide end of the pleated wing back into the waist knot."""
    across = np.r_[-1., -.95, np.linspace(-.917, .917, 25), .95, 1.]
    u, t = np.meshgrid(across, np.linspace(0, 1, 19))
    x = 16 + t*(108 + 6*u*u + 2*u)
    y = 1053 + t*(9 + 3*u*u) + u*(16 + 46*t + 8*np.sin(t*pi))
    # The folds radiate from the pin. Let the outer edge open out to expose
    # the shadow inside the loop in profile.
    crease = np.sin(t*pi*.91)*(8*np.cos(2*pi*u+.4*t) - 12*np.cos(pi*u))
    z = -169 + 16*t - 31*np.sin(pi*t) + crease
    face = xyz(sign*x, y, z)
    for color, columns in (("Navy", slice(None, 2)), ("Lining", slice(1, 3)),
                           ("Navy", slice(2, -2)), ("Lining", slice(-3, -1)), ("Navy", slice(-2, None))):
        g.cut(color, face, 2, "bow", (u+1)/2, t, cols=columns, reverse=sign>0)
    end = face[-1]
    turn = np.array([end, end+[sign*4, 0, 1], end+[sign*8, 0, 5], end+[sign*9, 0, 12],
                     end+[sign*6, 0, 20], end+[0, 0, 24]])
    a, b = np.meshgrid((across+1)/2, np.linspace(.88, 1., len(turn)))
    g.cut("Violet", turn, 2, "bow", a, b, reverse=sign>0)
    back = xyz(sign*x, y-4*np.sin(pi*t), -128+5*t+.24*crease)
    back[-1] = turn[-1]
    g.panel("Ink", back, 2, reverse=sign<0)


def drop(g, point, mount, sign, scale=1., *, front=False):
    """Both the chain and the two-sided gems use the exact corner skin."""
    vector = scale*np.array([sign*14., -46., 28.] if front else [sign*3., -47., -4.])
    facing = (.32*sign, 0, 1 if front else -1)
    dress.chain(g, lambda t: point+t[:, None]*vector, mount, 11.*scale, 1.75*scale)
    dress.plaque(g, point+.21*vector, scale*np.array([12, 14]), mount, facing, pendant=True)
    dress.plaque(g, point+vector+[0, -36*scale, 0], scale*np.array([30, 38]), mount, facing,
                 point=.42, pendant=True)


def streamer(g, sign, joint):
    """The long tails fan past the shorter skirt trains, clear of the central tail."""
    across = np.r_[-1., -.93, -.874, np.linspace(-.80, .8, 17), .874, .93, 1.]
    down = np.r_[np.linspace(0., .89, 25), .93, .959, .967, 1.]
    u, t = np.meshgrid(across, down)
    fan = ramp(.32, 1., t)
    x = 31 + 194*t + 147*fan + 7*np.sin(pi*fan) + (14+40*np.sin(.73*pi*t))*u
    y = 1054 - 515*t - 51*fan - t**4*(73*(1-abs(u))-20*u)
    z = -145 - 115*t - 79*ramp(.28, .71, t) + (5+20*fan)*u
    z += 39*ramp(.39, .59, t)*(1-ramp(130, 190, x))
    z += np.sin(pi*u)*4 - 9*np.cos(1.4*pi*u+.3)*np.sin(t*pi)
    cloth = xyz(sign*x, y, z)
    upper = .55*ramp(0, .39, t.ravel())
    lower = .55*ramp(.39, 1., t.ravel())
    binding = skin(t.size, (2, 1-upper), (joint, upper-lower), (joint+1, lower))
    # Miter the two lines into a narrow chevron above the tip. The stripe
    # occupies fabric triangles, so no decal or floating trim is needed.
    for color, columns in (("Violet", slice(None, 2)), ("Lining", slice(1, 3)),
                           ("Lining", slice(-3, -1)), ("Violet", slice(-2, None))):
        g.cut(color, cloth, binding, "streamer", (u+1)/2, t, rows=slice(None, -2),
              cols=columns, reverse=sign>0)
    face = np.s_[:-2, 2:-2]
    fabric_skin = tuple(a.reshape(*t.shape, 4)[face].reshape(-1, 4) for a in binding)
    uv = fabric.chart("streamer", (u[face]+1)/2, t[face])
    g.embroidered(cloth[face], fabric_skin, uv, (23, 5), sign>0)
    for color, rows in (("Lining", slice(-3, -1)), ("Navy", slice(-2, None))):
        g.cut(color, cloth, binding, "streamer", (u+1)/2, t, rows=rows, reverse=sign>0)
    tip = len(across)//2
    drop(g, cloth[-1, tip], tuple(a[tip-len(across)] for a in binding), sign)


def train(g, sign, old):
    """Keep the upper side seam, turn the skirt extension into a folded double point."""
    side = int(sign < 0)
    pieces = (old["Navy"][12+side], old["Violet"][7+2*side],
              old["Ivory"][17+side], old["Violet"][8+2*side])
    # Keep exactly one copy of each shared row. In 25E the violet facing
    # started at the unpleated seam while the navy side had a crease.
    def stitch(k):
        rows = [piece[k].reshape(-1, 27, piece[k].shape[1]) for piece in pieces]
        return np.vstack([rows[0], *(a[1:] for a in rows[1:])])

    cloth, joints, weights = map(stitch, (0, 2, 3))
    u, t = np.meshgrid(np.linspace(0., 1., 27),
                       [0., .11, .21, .26, .32, .41, .50, .56, .62, .68, .74, .81, .87, .915, .93, 1.])
    fold = ramp(.56, 1., t)
    # Make a pair of uneven, angular cuts with a raised fold between them.
    pleat = np.interp(u, [0., 6/26, 13/26, 19/26, 1.], [19., 37., 52., -71., -4.])
    cloth[..., 0] -= sign*fold*(19+29*np.cos(u*pi)+4*np.sin(3*pi*u))
    cloth[..., 1] += fold*pleat
    cloth[..., 2] += fold*(11*np.sin(3*pi*u-.33)-6*np.sin(5*pi*u))
    for color, rows in (("Navy", slice(None, 11)), ("Violet", slice(10, 14)),
                        ("Lining", slice(13, 15)), ("Violet", slice(14, 16))):
        g.cut(color, cloth, (joints, weights), "train", u, t, rows=rows, reverse=sign<0)
    k = 19
    drop(g, cloth[-1, k], (joints[-1, k], weights[-1, k]), sign, .83)


def cuffs(g, old):
    """Drape the long point below the wrist without moving the opening over the hand."""
    for color, indices in CUFF.items():
        for i in indices:
            p, f, j, w, _ = old[color][i]
            sign = np.sign(p[0, 0])
            x, y, z = p.T
            a = np.tile(circle(56), len(p)//56)
            # Bend both sides of the turned cloth together. The deeper
            # valley behind the point reveals the white facing in profile.
            flare = ramp(1090, 874, y)*ramp(425, 605, abs(x))
            fold = flare*np.sin(7*a+.4)*ramp(5, 95, z)
            edge = p + xyz(sign*(64*flare**1.4 + 4*fold),
                           -59*flare**1.6 - 7*fold, 32*flare**1.7 + 7*fold)
            # Carry part of the hanging corner on the upper arm. This slows
            # its backswing while the palm side follows the forearm exactly.
            upper = .49*flare**1.45
            w = w.copy()
            w[:, 0] += upper
            w[:, 1] -= upper
            uv = None
            if color in fabric.CUTS:
                u = abs(2*((a/(2*pi)+2./56) % 1.)-1.)
                v = np.repeat(np.linspace(0., 1., len(p)//56), 56)
                name = "bell" if color == "Navy" else "facing"
                uv = fabric.chart(name, u, v)
            g.add(color, edge, f, (j, w), uv=uv)
            if color == "Ivory" and i in (7, 12):
                k = np.argmin(edge[:, 1])
                drop(g, edge[k], (j[k], w[k]), sign, .73, front=True)


def band(g):
    """Fit the asymmetric navy band to the existing skin cross sections."""
    base = fit.FittedBase()
    body = base.meshes["Gemini_Body"]
    p, j, w = (base.array(body["attributes"][key]) for key in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
    p = shape.body(p.astype(float)*1000)
    f = base.array(body["indices"]).reshape(-1, 3)
    f = f[(p[f, 0] < 0).all(axis=1) & (p[f, 1].min(1) <= 765) & (p[f, 1].max(1) >= 736)]
    pelvis = np.sum((j == 2)*w, axis=1)
    if not np.allclose((pelvis + np.sum((j == 20)*w, axis=1))[f], 1.):
        raise ValueError("Expected only pelvis and right thigh weights under the band")
    a = circle(64)
    radial = xyz(np.sin(a), 0., np.cos(a))
    rows, influences = [], []
    # Intersect horizontal sections with the fitted leg. Interpolate the
    # pelvis weight on each crossed edge instead of binding to a rigid ring.
    for y, offset in ((765, 1.), (764, 3.), (762, 3.6), (756, 3.3), (749, 3.3),
                      (742, 3.3), (739, 3.6), (737, 3.), (736, 1.)):
        prev = np.roll(f, 1, axis=1)
        cut = (p[f, 1] < y) != (p[prev, 1] < y)
        i, k = f[cut], prev[cut]
        v = (y-p[i, 1])/(p[k, 1]-p[i, 1])
        ring = fit.blend(p[i], p[k], v[:, None])
        center = np.array([-102., y, 20.])
        x, _, z = (ring-center).T
        angle = np.arctan2(x, z)
        radius = np.interp(a, angle, np.hypot(x, z), period=2*pi)
        rows.append(center + (radius+offset)[:, None]*radial)
        influences.append(np.interp(a, angle, fit.blend(pelvis[i], pelvis[k], v), period=2*pi))
    weight = np.ravel(influences)
    binding = skin(len(weight), (2, weight), (20, 1-weight))
    g.cloth("Navy", rows, binding, reverse=True)
    u, v = np.meshgrid(.5+.49*np.sin(a), np.linspace(.16, .72, len(rows)))
    g.uvs["Navy"][-1] = fabric.chart("belt", u, v)
    mount = tuple(array[4*len(a)] for array in binding)
    center = rows[4][0]+[0, 0, 5]
    dress.plaque(g, center, [15, 18], mount, stud=6.)
    point = center+[0, -14, 0]
    dress.chain(g, lambda t: point+t[:, None]*[0, -32, 2], mount, 10., 1.45)
    dress.plaque(g, point+[0, -54, 2], [11, 25], mount, pendant=True)


def pattern(old):
    g = Ribbon()
    for sign, joint in ((1, 66), (-1, 69)):
        wing(g, sign)
        streamer(g, sign, joint)
        train(g, sign, old)
    cuffs(g, old)
    band(g)
    return g


def base_view(payload, old, replaced=REPLACED):
    """Replace only the affected index streams in the 25E document."""
    doc, buffers = shape.read_source(TOON / (fabric.FABRIC+".gltf"))
    for mesh in doc["meshes"]:
        color = mesh["name"].removeprefix(dress.DRESS+"_")
        if color not in replaced:
            continue
        prim, = mesh["primitives"]
        acc = doc["accessors"][prim["indices"]]
        view = doc["bufferViews"][acc["bufferView"]]
        if acc["componentType"] != 5125 or acc.get("byteOffset", 0) or "byteStride" in view:
            raise ValueError(f"Expected packed 32-bit indices for {mesh['name']}")
        cursor = 0
        source, kept = [], []
        for i, (p, f, *_) in enumerate(old[color]):
            if i != fabric.OLD_STARS.get(color):
                source.append(f+cursor)
                if i not in replaced[color]:
                    kept.append(source[-1])
            cursor += len(p)
        offset = view["byteOffset"]
        packed = buffers[view["buffer"]][offset:offset+view["byteLength"]]
        if packed != np.vstack(source).astype("<u4").tobytes():
            raise ValueError(f"Stage 25E pattern changed at {color}. Check the replacement panels.")
        indices = np.vstack(kept).astype("<u4")
        view.update(buffer=len(buffers), byteOffset=len(payload), byteLength=indices.nbytes)
        acc["count"] = indices.size
        payload.extend(indices.tobytes())
    return doc


def garment_meshes(payload, credit, g, source_id, materials):
    """Pack a fitted pattern without replacing the scene or writing skin data."""
    doc = fit.new_document(g.label, credit)
    weights, entries, draws = bytearray(), [], []
    for i, (color, p, f, j, w, n) in enumerate(g.merged()):
        name = g.label+"_"+color
        prim = fit.append_mesh(doc, name, {
            "name": name, "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": [*dress.COLORS[color], 1.],
                                     "metallicFactor": 0., "roughnessFactor": .86},
        })
        material = dress.material(color, i, name)
        material["sourceId"] = source_id
        if color == "Prism":
            # Keep a separate pearl colour per cut. The back fan uses the
            # opposite winding, so its peak is the first corner.
            peak = f % 9 == 8
            hue = np.resize([.69, .90, .31, .75, .18, .58, .82, .35], len(f))
            shade = hue[:, None]+peak*.18*(1.-hue[:, None])
            uv = np.column_stack((shade.ravel(), np.full(f.size, .5)))
            p, j, w, n = (a[f.ravel()] for a in (p, j, w, n))
            f = np.arange(len(p)).reshape(-1, 3)
            material["materialAsset"]["uri"] = fabric.URI+"Materials/FabricCrystal.material"
        elif color in fabric.CUTS:
            uv = np.vstack(g.uvs[color])
            file = materials.get(color, "Fabric"+color)
            material["materialAsset"]["uri"] = fabric.URI+"Materials/"+file+".material"
        elif color in g.uvs:
            uv = np.vstack(g.uvs[color])
        else:
            uv = p[:, :2]/2000+[.5, 0.]
        entries.append(fit.write_streams(doc, prim, payload, weights, 0, name, p, f, j, w, n, uv))
        draws.append(material)
    return doc, weights, entries, draws


def garment_view(scene, rig, payload, credit, g, source_id, materials):
    """Export a fitted pattern and attach its material and skin slices to the scene."""
    doc, weights, entries, draws = garment_meshes(payload, credit, g, source_id, materials)
    scene["materials"].extend(draws)
    (TOON / (g.label+".mcskin.bin")).write_bytes(weights)
    rig["sources"].append({"sourceId": source_id, "skinBinary": fit.SOURCE+g.label+".mcskin.bin",
                           "meshes": entries})
    scene["sources"].insert(-1, {"id": source_id, "path": fit.SOURCE+g.label+".gltf"})
    return doc


def build():
    preset = read_json(GEMINI / (fabric.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (fabric.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (fabric.NAME+".mcrig.json"))
    outfit, = (s for s in scene["sources"] if s["id"] == "outfit")
    outfit["path"] = fit.SOURCE+BASE+".gltf"
    old = dress.pattern().groups
    payload = bytearray()
    base = base_view(payload, old)
    trim = garment_view(scene, rig, payload, base["asset"]["copyright"], pattern(old),
                        "ribbon", {"Navy": "RibbonSatin"})
    (TOON / (RIBBON+".bin")).write_bytes(payload)
    for name, doc in ((BASE, base), (RIBBON, trim)):
        doc["buffers"].append({"uri": RIBBON+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonRibbon.py"
        write_json(TOON / (name+".gltf"), doc)
    satin = read_json(fabric.MATERIALS / "FabricNavy.material")
    satin["valueParameters"].update({
        "0": [.56, .49, .77, 1.], "11": [.116, .106, .293, 1.],
        "12": [.36, .312, .674, 1.], "13": [.82]*4,
    })
    write_json(fabric.MATERIALS / "RibbonSatin.material", satin)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25F / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
