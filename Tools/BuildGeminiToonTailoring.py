"""Stage 25K. Turned collar, halter straps, pressed diamond and gathered sleeves.

Cut the 25J garment in bind-pose millimetres and keep the fitted bodice intact.
"""

from math import pi

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

import BuildGeminiToonBodice as bodice
import BuildGeminiToonCouture as couture
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonOutfit as fit
import BuildGeminiToonRibbon as ribbon
import BuildGeminiToonSleeve as sleeve
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, read_json, unit, write_json, xyz
from BuildGeminiToonShape import ramp


NAME = "GeminiToonFit_25K"
TAILORING = "GeminiToonTailoring"
MARKS = "Tailoring_Folds.png"
PAD = sleeve.PAD
# Sample each upper edge the same way on the halter and the white inset.
STITCH = np.linspace(0., 4., 17)


def chart(tile, u, v):
    u, v = np.broadcast_arrays(u, v)
    return np.column_stack((PAD+(1-2*PAD)*u.ravel(), .25*tile+PAD+(.25-2*PAD)*v.ravel()))


def collar_skin(source, t):
    """Blend weights by bone ID before selecting four influences at each stitch."""
    _, _, j, w, _ = source
    influences = np.zeros((len(j), j.max()+1))
    np.add.at(influences, (np.arange(len(j))[:, None], j), w)
    rings = influences.reshape(6, 73, -1)
    row = np.minimum(t.astype(int), 4)
    grid = fit.blend(rings[row], rings[row+1], (t-row)[:, None, None])
    joints = np.argsort(-grid, axis=-1, kind="stable")[..., :4]
    weights = np.take_along_axis(grid, joints, axis=-1)
    return joints.astype("<u2"), weights/weights.sum(axis=-1, keepdims=True)


def collar(g, source):
    """Roll both edges into the stand. Inlay the three bindings in the same surface."""
    base = source[0].reshape(6, 73, 3)
    # Row on the old collar, radial relief, vertical turn (mm). The lower
    # facing runs outwards onto the yoke, the top one folds back towards the neck.
    profile = np.array([
        [0., -1., -.15], [0., .85, -.62], [0., 1.75, -.20], [.05, 2.04, .11],
        [.18, 2.10, .47], [.26, 1.79, .51], [.42, 1.28, .22],
        [.70, 1.16, 0.], [1., 1.35, 0.], [1.4, 1.63, 0.], [1.8, 1.34, 0.],
        [2.1, 1.15, 0.], [2.54, .82, 0.], [2.77, .73, 0.],
        [2.86, .81, 0.], [2.94, 1.35, 0.], [3., 1.63, 0.], [3.052, 1.52, 0.],
        [3.14, 1.0, 0.], [3.23, .52, 0.], [3.51, .49, 0.],
        [3.94, .63, 0.], [4.32, .94, 0.], [4.57, 1.23, 0.],
        [4.69, 1.33, 0.], [4.76, 1.72, 0.], [4.88, 1.89, 0.],
        [5., 1.68, .25], [5., .91, .78], [5., -.45, .72], [5., -1.05, .18],
        [5., -1.23, -1.21], [5., -1.14, -4.],
    ])
    t, offset, lift = profile.T
    a = np.linspace(-pi, pi, 73)
    ids = (np.arange(73)+36) % 72
    p = CubicSpline(np.arange(6), base[:, ids])(t)
    v = t[:, None]
    # Shape the two raised leaves and a narrow dipped centre over the collar pin.
    crest = ramp(3.05, 5., v)*np.exp(-(a/.68)**2)
    groove = np.exp(-(a/.089)**2)
    rise = (1.08-2.8*groove)*crest
    roll = (1.1*np.exp(-((abs(a)-.18)/.14)**2)-1.09*groove)*ramp(2.9, 3.7, v)
    radial = xyz(np.sin(a), 0., np.cos(a))
    lapel = np.exp(-((v-1.3+abs(a)*1.05)/.32)**2)*np.exp(-((abs(a)-.55)/.45)**2)
    p += (offset[:, None]+roll+1.54*lapel)[..., None]*radial
    p[..., 1] += lift[:, None]+rise
    p[:, -1] = p[:, 0]
    j, w = collar_skin(source, t)
    u = np.linspace(0., 1., 73)
    uv = np.linspace(1., 0., len(t))
    start = 0
    for color, stop in (("Navy", 3), ("Lining", 5), ("Navy", 15), ("Ivory", 17),
                        ("Navy", 25), ("Ivory", 26), ("Navy", len(t)-1)):
        span = slice(start, stop+1)
        skin = tuple(arr[span][:, ids].reshape(-1, 4) for arr in (j, w))
        g.panel(color, p[span], skin, reverse=True)
        # Match normals across the UV seam behind the neck.
        normal = g.groups[color][-1][4].reshape(-1, 73, 3)
        normal[:, 0] = normal[:, -1] = unit(normal[:, 0]+normal[:, -1])
        g.uvs[color][-1] = chart(0, u, uv[span, None])
        start = stop


def stripes(g, cloth, tile, u, v, bands, reverse=False):
    first = 0
    for color, last in bands:
        part = np.s_[:, first:last+1]
        g.panel(color, cloth[part], 5, reverse=reverse)
        g.uvs[color][-1] = chart(tile, u[part], v[part])
        first = last


def halter(g, old, edge, upper):
    """Turn the outer edge of each strap under, tapering it into the 25J armhole."""
    for side, i in ((-1, 2), (1, 3)):
        base = old["Navy"][i][0].reshape(9, 17, 3)[:5, ::side]
        p = CubicSpline(np.arange(5), base)(STITCH)
        u, v = np.meshgrid(np.linspace(0., 1., 17), STITCH/4)
        across = xyz(.37*side, .32, 1.)
        relief = np.array([0., 1.8, 2.8, 2.09, 2.76, 3.68, 4.2, 4.46, 4.65, 4.62,
                           4.38, 4.04, 3.65, 3.1, 3.83, 4.08, 3.31])
        arc = np.sin(pi*v)
        roll = relief + 1.18*arc*np.sin(pi*u) + 2.4*ramp(.76, .99, u)*ramp(.1, .6, v)
        roll *= ramp(0., .21, v)
        p += roll[..., None]*across
        p[:, 0] = edge[:, -1 if side > 0 else 0]
        # Do not move any of the 17 vertices already sewn to the bodice.
        lower = upper["Navy"][1 if side < 0 else 3][0].reshape(5, 17, 3)
        p[-1] = lower[0]
        stripes(g, p, 1, u*.90, v,
                (("Navy", 1), ("Lining", 2), ("Navy", 14), ("Violet", 15), ("Navy", 16)), side < 0)
        # A rolled binding in cross section. All columns end at the
        # same stitch, so close them with a fan instead of collapsed quads.
        outside = unit(p[:, -1]-p[:, -2])
        front = unit(np.cross(np.gradient(p[:, -1], axis=0), outside))*side
        rim = p[:-1, -1, None]
        profile = np.array([[0., 0.], [.55, -.56], [.52, -1.57], [-.14, -2.34], [-2.78, -2.65]])
        turn = outside[:-1, None]*profile[:, :1]+front[:-1, None]*profile[:, 1:]
        row = rim+turn*ramp(1., .86, v[:-1, -1, None, None])
        ix = np.arange(row.size//3).reshape(row.shape[:2])
        a, b = ix[:-1, :-1], ix[1:, :-1]
        faces = np.stack((a, b, a+1, a+1, b, b+1), axis=-1).reshape(-1, 3)
        finish = np.column_stack((ix[-1, :-1], np.full(len(profile)-1, ix.size), ix[-1, 1:]))
        uv = chart(1, np.linspace(.9, 1., len(profile)), v[:-1, :1])
        g.add("Navy", np.vstack((row.reshape(-1, 3), p[-1, -1])), np.vstack((faces, finish))[:, ::side],
              5, uv=np.vstack((uv, chart(1, .94, 1.))))


def diamond(g, old):
    """Raised lavender piping, recessed seam and ivory lip round the central inset."""
    base = old["Ivory"][2][0].reshape(9, 17, 3)
    p = np.vstack((CubicSpline(np.arange(5), base[:5])(STITCH), base[5:]))
    # Concentrate columns close to the edge to keep the welt fine at the widest point.
    v = np.r_[STITCH, 5., 6., 7., 8.][:, None]/8.
    span = np.sin(pi*v)**1.35
    inset = np.array([0., .016, .033, .049, .08, .117, .185, .306])
    warp = np.r_[inset, .5, 1.-inset[::-1]]
    u = fit.blend(np.linspace(0., 1., 17), warp, ramp(.0, .22, v)*ramp(1., .78, v))
    rows = np.arange(len(p))[:, None]
    x = np.minimum((16*u).astype(int), 15)
    p = fit.blend(p[rows, x], p[rows, x+1], (16*u-x)[..., None])
    welt = np.array([0., 2.27, 2.75, .19, 1.89, 2.06, 1.19, .41])
    fold = np.r_[welt, .0, welt[::-1]]*span
    fold += 1.22*np.exp(-((v-.56-.13*abs(u-.5))/.068)**2)*np.sin(pi*u)**2
    p += fold[..., None]*[0., .48, 1.]
    p[-1] = base[-1]
    p[-5:, [0, -1]] = base[-5:, [0, -1]]
    stripes(g, p, 2, u, np.broadcast_to(v, u.shape),
            (("Lining", 2), ("Ivory", 14), ("Lining", 16)))
    return p[:len(STITCH)]


def pattern(old, upper):
    g = ribbon.Ribbon()
    g.label = TAILORING
    collar(g, old["Navy"][0])
    edge = diamond(g, old)
    halter(g, old, edge, upper)
    sleeve.sew(g, old)
    return g


def folds():
    """Four strips of directional shading, broad light and satin flecks."""
    y, x = np.indices((512, 2048))+.5
    u, v = (x/2048-PAD)/(1-2*PAD), (y/2048-PAD)/(.25-2*PAD)

    def pack(shade, light, fleck):
        rgb = np.stack((shade, light, fleck), axis=-1)
        return np.rint(255*np.clip(rgb, 0., 1.)).astype(np.uint8)

    def band(distance, width):
        return np.exp(-(distance/width)**2)

    def stroke(s, a, b, top, end, arch, size):
        t = np.clip((s-a)/(b-a), 0., 1.)
        w = size*(4*t*(1.-t))**.77
        curve = fit.blend(top, end, t)+arch*4*t*(1.-t)
        return ramp(.0, .006+.52*w, w-abs(curve-v))

    a = abs(u-.5)*2
    seam = a-.005-.006*ramp(.38, .11, v)
    shade = .5*band(v-.54, .072)+.41*band(v-.83, .14)
    shade += .65*band(a, .021)+.72*band(v-.24, .045)+.41*band(v-.91, .037)
    shade += .55*stroke(a, .01, .32, .5, .31, .052, .042)
    shade += .56*stroke(a, .23, .49, .62, .41, -.039, .056)
    shade += .77*stroke(a, .051, .322, .85, .64, -.041, .045)
    shade += .33*stroke(a, .18, .36, .84, .69, -.037, .033)
    light = .52*band(a-.13, .1)*band(v-.34, .17)+.34*band(v-.62, .085)
    light += .42*stroke(a, .042, .31, .25, .36, -.03, .042)
    fleck = .85*band(seam, .004)*ramp(.51, .32, v)+.42*band(v-.257, .018)
    fleck += .56*stroke(a, .08, .21, .32, .26, -.01, .023)
    fleck += .39*stroke(a, .095, .28, .86, .63, -.038, .017)
    light += .34*stroke(a, .09, .35, .89, .58, -.015, .047)
    stand = pack(shade, light, fleck)

    shade = .65*band(v, .23)+.64*band(u-.17, .053)+.75*ramp(.86, .96, u)
    shade += .44*stroke(u, .21, .72, .06, .62, .052, .12)+.5*band(u-.71, .05)
    light = .46*band(u-.41, .2)+.28*band(v-.61, .28)
    light += .35*stroke(u, .5, .68, .28, .75, -.03, .095)
    fleck = .36*band(u-.23, .013)+.47*band(u-.75, .014)
    fleck += .84*stroke(u, .34, .51, .23, .48, .049, .041)
    fleck += .63*stroke(u, .44, .52, .37, .46, -.01, .02)
    shade += .47*stroke(u, .27, .69, .12, .33, .028, .069)
    light += .64*stroke(u, .21, .47, .53, .79, -.04, .076)
    fleck += .69*stroke(u, .22, .35, .39, .52, .022, .017)
    straps = pack(shade, light, fleck)

    # Break the reflected seam into two tapered strokes on each diagonal.
    fade = ramp(.07, .34, v)*ramp(.98, .7, v)
    shade = .96*band(a-.9, .026)+.53*ramp(.95, 1., a)
    shade += .48*band(a-.807, .016)*fade+.28*band(a-.772, .032)*fade
    shade += .90*ramp(.28, .02, v)+.67*ramp(.73, .99, v)+.22*band(a, .11)*band(v-.52, .27)
    s = a+.09*np.sin(13*v+.6)*(u-.5)
    bias = np.sign(u-.5)
    shade += (.53+.11*bias)*stroke(s, .31, .807, .666+.031*bias, .536, -.014, .044)
    shade += (.31-.15*bias)*stroke(s, .527, .773, .651, .546, -.025, .018)
    shade += (.25-.11*bias)*stroke(s, .51, .74, .38, .499, .018, .031)
    shade += (.32+.13*bias)*stroke(s, .66, .41, .36, .279, -.01, .024)
    shade += .19*stroke(s, .14, .205, .76, .689, .012, .015)
    light = .29*band(a-.45, .28)+.84*band(a-.85, .025)
    fleck = .81*band(a-.958, .015)+.69*band(a-.852, .021)
    fleck += .48*stroke(a, .43, .78, .71, .55, -.013, .028)
    return np.vstack((stand, straps, pack(shade, light, fleck), sleeve.masks()))


def materials():
    Image.fromarray(folds()).save(TOON / "Textures" / MARKS)
    changes = {
        "Navy": {3: .82, 6: .089, 7: .029, 10: .94, 13: .67, 14: .43},
        "Ivory": {6: .044, 7: .016, 10: .98, 13: .72, 14: .26},
        "Lining": {10: .83, 13: .68, 14: .25},
        "Violet": {10: .85, 13: .74, 14: .41},
    }
    result = {}
    for color, values in changes.items():
        mat = read_json(fabric.MATERIALS / ("Fabric"+color+".material"))
        mat["resources"]["customTexture0"] = fabric.URI+"Textures/"+MARKS
        params = mat["valueParameters"]
        params.update({str(k): [value]*4 for k, value in values.items()})
        if color == "Ivory":
            params["11"] = [.89, .826, .882, 1.]
            params["0"] = [.635, .552, .78, 1.]
        if color == "Violet":
            params["11"] = [.635, .47, .826, 1.]
            params["12"] = [.88, .65, .98, 1.]
        result[color] = "Tailoring"+color
        write_json(fabric.MATERIALS / (result[color]+".material"), mat)
    return result


def retain_draws(scene, rig, doc, source_id, label, retired):
    """Remove emptied draws and keep the original skin offsets for the rest."""
    kept = fit.new_document(label, doc["asset"]["copyright"])
    kept["buffers"] = doc["buffers"]
    indices = {}
    for mesh in doc["meshes"]:
        name = mesh["name"]
        prim, = mesh["primitives"]
        if name in retired:
            if doc["accessors"][prim["indices"]]["count"] != 3*retired[name]:
                raise ValueError(f"Unexpected triangles remaining on {name}")
            continue
        indices[name] = len(kept["meshes"])
        target = fit.append_mesh(kept, name, doc["materials"][prim["material"]])
        for key, idx in (prim["attributes"] | {"indices": prim["indices"]}).items():
            acc = doc["accessors"][idx]
            fit.append_stream(kept, target, key, doc["bufferViews"][acc["bufferView"]], acc)
    source, = (s for s in rig["sources"] if s["sourceId"] == source_id)
    source["meshes"] = [m for m in source["meshes"] if m["meshName"] in indices]
    scene["materials"] = [m for m in scene["materials"]
                          if m["sourceId"] != source_id or m["sourceName"] in indices]
    for mat in scene["materials"]:
        if mat["sourceId"] == source_id:
            mat["materialIndex"] = indices[mat["sourceName"]]
    return kept


def build():
    preset = read_json(GEMINI / (bodice.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (bodice.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (bodice.NAME+".mcrig.json"))
    sources = {s["id"]: s for s in scene["sources"]}
    old = dress.pattern().groups
    upper = ribbon.Ribbon()
    couture.halter(upper, old)
    payload = bytearray()
    cuts = sleeve.CUTS | {"Navy": (0,), "Ivory": (0, *sleeve.CUTS["Ivory"])}
    base = bodice.cut_view(SCENES / sources["outfit"]["path"], old, cuts, payload)
    straps = {"Ink": (0, 1, 2, 3), "Navy": (0, 2), "Violet": (0, 1)}
    top = bodice.cut_view(SCENES / sources["couture"]["path"], upper.groups, straps, payload)
    # Expect exactly the inset and its two edges plus the two strap bindings.
    retired = {"GeminiToonCouture_Ivory": 224, "GeminiToonCouture_Lining": 48}
    top = retain_draws(scene, rig, top, "couture", TAILORING+"Top", retired)
    cloth = ribbon.garment_view(scene, rig, payload, base["asset"]["copyright"],
                                pattern(old, upper.groups), "tailoring", materials())
    for source, suffix, doc in (("outfit", "Base", base), ("couture", "Top", top), ("tailoring", "", cloth)):
        doc["buffers"].append({"uri": TAILORING+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonTailoring.py"
        name = TAILORING+suffix+".gltf"
        if source != "tailoring":
            sources[source]["path"] = fit.SOURCE+name
        write_json(TOON / name, doc)
    (TOON / (TAILORING+".bin")).write_bytes(payload)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25K / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
