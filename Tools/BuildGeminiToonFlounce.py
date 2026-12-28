"""Stage 25I. A narrow lilac binding and gathered openwork below the 25H skirt.

Work in the 144-column skirt pattern (millimetres). The asymmetric overskirt,
tabard, their skinning and the rest of the character remain the 25H assets.
"""

from math import pi

import numpy as np
from PIL import Image

import BuildGeminiToonCouture as couture
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonOutfit as fit
import BuildGeminiToonPleats as pleats
import BuildGeminiToonRibbon as ribbon
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, blend, read_json, write_json, xyz
from BuildGeminiToonShape import ramp, read_source


NAME = "GeminiToonFit_25I"
FLOUNCE = "GeminiToonFlounce"
MARKS = "Flounce_Folds.png"
BINDING = .34
REPEATS = 48
STEPS = 12
WIDTH, HEIGHT, PAD = 1536, 384, 12


def retained_top(old):
    """Keep the 25G halter, bib and footwear and retire its lower lace."""
    doc, buffers = read_source(TOON / (couture.COUTURE+".gltf"))
    upper = ribbon.Ribbon()
    couture.halter(upper, old)
    for color, _, faces, *_ in upper.merged():
        if color not in ("Ivory", "Lining"):
            continue
        mesh, = (m for m in doc["meshes"] if m["name"] == couture.COUTURE+"_"+color)
        primitive, = mesh["primitives"]
        acc = doc["accessors"][primitive["indices"]]
        view = doc["bufferViews"][acc["bufferView"]]
        first = view["byteOffset"]
        kept = faces.astype("<u4").tobytes()
        if (acc["componentType"] != 5125 or acc.get("byteOffset", 0) or "byteStride" in view
                or buffers[view["buffer"]][first:first+len(kept)] != kept):
            raise ValueError(f"Unexpected 25G bodice layout for {color}")
        view["byteLength"] = len(kept)
        acc["count"] = faces.size
    return doc


def sample(ring, column):
    """Follow a closed seam in its original column coordinates."""
    at = column*((len(ring)-1)/144.)
    lo = np.floor(at).astype(int)
    return blend(ring[lo], ring[(lo+1) % (len(ring)-1)], (at-lo)[:, None])


def fall(ring, x):
    """Separate the long drape of the petticoat from the gathers at its edge."""
    body = ring[:-1]
    for _ in range(3):
        body = .5*body+.25*(np.roll(body, 3, axis=0)+np.roll(body, -3, axis=0))
    return sample(np.vstack((body, body[0])), x)


def chart(u, v):
    size = np.array([WIDTH, HEIGHT])
    return (PAD+np.column_stack((u.ravel(), v.ravel()))*(size-2*PAD))/size


def pattern(old):
    g = ribbon.Ribbon()
    g.label = FLOUNCE
    p, _, joints, weights, _ = old["Iris"][2]
    upper, lower = p.reshape(2, 145, 3)
    band = blend(upper, lower, BINDING)
    seam = blend(weights[:145], weights[145:], BINDING)
    g.panel("Iris", [upper, band], (joints, np.vstack((weights[:145], seam))))

    # Distribute the 48 openings in small clusters. The grain at the tape
    # stays fixed. Gather more lace into the narrower spans of the tape.
    cycle = np.arange(REPEATS)*2*pi/REPEATS
    pitch = 1.+.28*np.sin(7*cycle+.54)+.23*np.cos(13*cycle)+.135*np.sin(19*cycle+.61)
    knots = np.r_[0., np.cumsum(pitch)]
    knots *= 144./knots[-1]
    count = REPEATS*STEPS+1
    k = np.arange(count)
    x = np.interp(k/STEPS, np.arange(REPEATS+1), knots)
    phase = (k % STEPS)/STEPS
    a = pi*(x-72.)/72.
    axis = xyz(np.sin(a), 0., np.cos(a))
    front = ramp(-.85, .61, np.cos(a))
    side = 1.-ramp(.04, .65, np.cos(a))
    turn = np.sin(11*a+.64)
    fullness = .84+.24*np.cos(8*a+.18)+.18*np.sin(17*a-.41)
    backfold = np.interp(phase, [0., .09, .19, .52, .74, .84, 1.],
                         [-.48, -.82, .28, .46, 1., -.16, -.48])
    flute = (1.4+5.9*front)*fullness*backfold*(1.-.56*side)
    p, _, j, w, _ = old["Ivory"][24]
    ridge, bottom = slice(145, 434), slice(434, 723)
    u = k/(count-1)

    def skin(sw):
        sw = sw.reshape(-1, 4)
        return np.tile(j[0], (len(sw), 1)), sw

    # Fan the non-uniform swags onto the existing binding. Assign each
    # fine edge to its nearest anchor, and close each gap at that switch.
    transition = blend(sample(band, x), sample(p[:145], x), .64)
    mid = blend(sample(seam, x), sample(w[:145], x), .64)
    edge = k+len(band)
    root = np.rint((x[:-1]+x[1:])*.5).astype(int)
    fan = np.column_stack((root, edge[:-1], edge[1:]))
    join = np.searchsorted(root, np.arange(1, 145))
    closing = np.column_stack((np.arange(144), edge[join], np.arange(1, 145)))
    tape = np.interp(np.arange(145), knots, np.arange(REPEATS+1))/REPEATS
    uv = chart(np.r_[tape, u], np.r_[np.zeros(len(band)), np.full(count, .21)])
    g.add("Ivory", np.vstack((band, transition)), np.vstack((fan, closing)),
          skin(np.vstack((seam, mid))), uv=uv)

    def sew(rows, sw, levels, color="Ivory"):
        s, t = np.meshgrid(u, levels)
        g.panel(color, rows, skin(np.stack(sw)))
        g.uvs[color][-1] = chart(s, t) if color == "Ivory" else fabric.chart("collar", s, t)

    throat = sample(p[:145], x)+(.22*flute)[:, None]*axis
    soft = (.08+.58*ramp(-.66, .04, np.cos(a)))[:, None]
    shoulder = blend(sample(p[ridge], x), fall(p[ridge], x), soft*.52)
    top = shoulder+(.66*flute)[:, None]*axis+xyz(0., 7.2+.84*turn, 0.)
    crest = sample(w[ridge], x)
    sew([transition, throat, top], [mid, sample(w[:145], x), crest], [.21, .32, .54])

    # Narrow pleats break sharply, open flutes round off on the bias.
    curl = .5+.5*np.sin(13*a-.5)
    tuck = np.interp(phase, [0., .09, .19, .46, .755, .85, 1.],
                     [.12, .07, .78, 1., .94, .03, .12])
    arc = .5-.51*np.cos(2*pi*phase+.64*turn)
    scallop = blend(tuck, arc, .22+.63*curl)
    reach = .88+front*(1.4+.83*turn)+1.08*flute
    drop = (3.4+7.9*front)*scallop*fullness-2.85+1.84*turn
    drop += 9.2*np.exp(-((a-.22)/.27)**2)-9.8*np.exp(-((a-.826)/.20)**2)
    drop += 2.23*front*np.sin(15*a+1.03)
    drop += 1.36*front*np.cos(22*a+.61)
    roll = blend(sample(p[bottom], x), fall(p[bottom], x), soft)
    hem = roll+reach[:, None]*axis-xyz(0., drop, 0.)
    end = sample(w[bottom], x)

    # Open a small petal between two rows, welding their endpoints.
    eye = np.array([0., 0., 0., 0., .21, .85, 1., .73, .18, 0., 0., 0.])[k % STEPS]
    eye *= .65+.23*np.cos(9*a+.61)+.085*turn
    height = .54+.078*np.sin(10*a)-.027*turn
    t = np.array([np.zeros(count), height-.115*eye, height+.127*eye,
                  np.full(count, .947), np.ones(count)])
    points = blend(top, hem, t[..., None])
    points[1:3] += .34*axis
    sw = blend(crest, end, t[..., None])
    s = np.broadcast_to(u, t.shape)
    ids = np.arange(t.size).reshape(t.shape)
    ids[2, eye == 0] = ids[1, eye == 0]
    f = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[:-1, 1:],
                  ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]), axis=2).reshape(4, -1, 3)
    for color, rows, uv in (("Ivory", [0, 2], chart(s, .54+.46*t)),
                            ("Lining", [3], fabric.chart("collar", s, .62+.27*t))):
        keep, index = np.unique(f[rows], return_inverse=True)
        g.add(color, points.reshape(-1, 3)[keep], index.reshape(-1, 3),
              skin(sw.reshape(-1, 4)[keep]), uv=uv[keep])

    # Thin turned underside and a separate inset veil behind the openings.
    lip = hem-.91*axis+xyz(0., .08, 0.)
    sew([hem, lip], [end, end], [1., 1.])
    reveal = front*(.64+.36*np.cos(6*a+.62))
    inner = hem-(2.8+2.33*reveal)[:, None]*axis
    inner[:, 1] += 1.62-reveal*(4.5+6.1*(1.-scallop))
    sew([top, blend(top, inner, .5)-.44*axis, inner], [crest, .5*(crest+end), end],
        [.61, .77, .94], "Lining")
    return g


def folds():
    """Bias the light across each wide fall, taper the short creases at the hem."""
    v, u = np.indices((HEIGHT, WIDTH))+.5
    u, v = (u-PAD)/(WIDTH-2*PAD), (v-PAD)/(HEIGHT-2*PAD)
    a = 2*pi*u
    phase = (REPEATS*u+.065*(1.-v)*np.sin(13*a)) % 1.
    strength = .69+.30*np.sin(8*a+.51)+.18*np.cos(17*a-.23)
    fold = abs(phase-.11-.042*np.cos(8*a)-.12*(1.-v))
    shadow = .27*(1.-ramp(.01, .15, v))
    shadow += strength*(1.-ramp(.018, .105, fold))*ramp(.09, .45, v)
    shadow += .25*ramp(.76, .86, phase)*ramp(.19, .64, v)
    shadow += .72*(1.-ramp(.019, .11, abs(phase-.825)))*ramp(.38, .89, v)
    hem = .67+.063*np.cos(2*pi*phase)
    shadow += .36*(1.-ramp(.005, .035, abs(v-hem)))
    dart = abs(phase-.37+.40*v)+.17*v
    shadow += .79*(1.-ramp(.012, .127, dart))*(1.-ramp(.14, .54, v))
    shadow += .28*ramp(.89, 1., v)
    shadow += .49*(1.-ramp(.02, .091, abs(phase-.8+.54*v)))*(1.-ramp(.11, .55, v))
    light = .58*ramp(.22, .38, phase)*(1.-ramp(.65, .79, phase))
    glint = .58*ramp(.37, .60, phase)*(1.-ramp(.64, .71, phase))*ramp(.06, .72, v)
    glint += .72*(1.-ramp(.005, .022, abs(v-hem+.022)))
    return np.rint(255*np.clip(np.stack((shadow, light, glint), axis=-1), 0., 1.)).astype(np.uint8)


def build():
    preset = read_json(GEMINI / (pleats.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (pleats.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (pleats.NAME+".mcrig.json"))
    sources = {s["id"]: s for s in scene["sources"]}
    old = dress.pattern().groups
    payload = bytearray()
    # Retire the previous tape, facing and short over-ruffles as well as
    # the panels replaced by 25F and 25G. Preserve every native skin slice.
    replaced = ribbon.REPLACED.copy()
    for cuts in (couture.RECUT, {"Iris": (2,), "Lining": (10,), "Ivory": (19, 20)}):
        for color, parts in cuts.items():
            replaced[color] = replaced.get(color, ()) + parts
    base = ribbon.base_view(payload, old, replaced)
    top = retained_top(old)
    cloth = ribbon.garment_view(scene, rig, payload, base["asset"]["copyright"], pattern(old),
                                "flounce", {"Ivory": "FlounceIvory"})
    for source, suffix, doc in (("outfit", "Base", base), ("couture", "Top", top), ("flounce", "", cloth)):
        if doc is not top:
            doc["buffers"].append({"uri": FLOUNCE+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonFlounce.py"
        name = FLOUNCE+suffix+".gltf"
        if source != "flounce":
            sources[source]["path"] = fit.SOURCE+name
        write_json(TOON / name, doc)
    (TOON / (FLOUNCE+".bin")).write_bytes(payload)
    Image.fromarray(folds()).save(TOON / "Textures" / MARKS)
    mat = read_json(fabric.MATERIALS / "FabricIvory.material")
    mat["resources"]["customTexture0"] = fabric.URI+"Textures/"+MARKS
    mat["valueParameters"].update({
        "0": [.55, .429, .667, 1.], "10": [.87]*4, "11": [.92, .864, .921, 1.],
        "13": [.63]*4, "14": [.22]*4,
    })
    write_json(fabric.MATERIALS / "FlounceIvory.material", mat)

    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25I / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
