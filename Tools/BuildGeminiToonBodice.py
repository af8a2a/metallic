"""Stage 25J. A continuous navy bodice and turned violet sash on the 25I fitting.

Use millimetres in bind space, sewing into the original halter and inset.
All other pieces retain their 25I vertices, materials and skin offsets.
"""

from math import pi

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

import BuildGeminiToonCouture as couture
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonFlounce as flounce
import BuildGeminiToonOutfit as fit
import BuildGeminiToonRibbon as ribbon
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, blend, read_json, write_json, xyz
from BuildGeminiToonShape import ramp, read_source


NAME = "GeminiToonFit_25J"
BODICE = "GeminiToonBodice"
MARKS = "Bodice_Folds.png"
ARMHOLE = 55  # From the last shoulder stitch to centre back, inclusive.


def cut_view(path, groups, cuts, payload):
    """Remove complete panels from an index stream. Keep 25I's skin layout."""
    doc, buffers = read_source(path)
    for color, pieces in cuts.items():
        mesh, = (m for m in doc["meshes"] if m["name"].endswith("_"+color))
        prim, = mesh["primitives"]
        acc = doc["accessors"][prim["indices"]]
        view = doc["bufferViews"][acc["bufferView"]]
        if acc["componentType"] != 5125 or acc.get("byteOffset", 0) or "byteStride" in view:
            raise ValueError(f"Expected packed 32-bit indices for {mesh['name']}")
        if view["byteLength"] != 4*acc["count"]:
            raise ValueError(f"Unexpected index range for {mesh['name']}")
        faces = np.frombuffer(buffers[view["buffer"]], "<u4", acc["count"], view["byteOffset"]).reshape(-1, 3)
        starts = np.cumsum([0]+[len(panel[0]) for panel in groups[color]])
        keep = np.ones(len(faces), bool)
        for i in pieces:
            inside = (faces >= starts[i]) & (faces < starts[i+1])
            removed = inside.any(axis=1)
            if not np.array_equal(faces[removed], groups[color][i][1]+starts[i]):
                raise ValueError(f"Unexpected panel {i} in {mesh['name']}")
            keep &= ~removed
        indices = faces[keep]
        view.update(buffer=len(buffers), byteOffset=len(payload), byteLength=indices.nbytes)
        acc["count"] = indices.size
        payload.extend(indices.tobytes())
    return doc


def neckline(upper):
    """Trace half the seam from the bottom of the bib, round to centre back."""
    right = upper["Navy"][3][0].reshape(5, 17, 3)
    bib = upper["Ivory"][0][0].reshape(9, 15, 3)
    bottom = np.vstack((bib[-1, 7:], upper["Lining"][3][0][-1:]))
    seam = np.vstack((bottom, right[3:0:-1, 0], right[0]))
    # The underarm rolls back from the last strap stitch. Move the widest
    # point below the armhole, then taper back into the rib band.
    guides = np.array([seam[-1], [134., 1325., 55.], [136.5, 1318., 40.],
                       [137.5, 1312., 15.], [134., 1314., -15.], [114., 1319., -49.],
                       [77., 1322., -76.], [39., 1323., -88.], [0., 1323., -92.]])
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(guides, axis=0), axis=1))]
    back = CubicSpline(distance, guides)(np.linspace(0., distance[-1], ARMHOLE))[1:]
    back[-1] = guides[-1]
    top = np.vstack((seam, back))
    # Add columns below the four long diagonal edges. Their attachment
    # vertices stay exactly those of the original inset.
    spans = np.ones(len(top)-1, int)
    spans[8:12] = [6, 8, 8, 3]
    anchors = np.r_[0, spans.cumsum()]
    x = np.arange(anchors[-1]+1)
    points = np.column_stack([np.interp(x, anchors, line) for line in top.T])
    angle = np.arctan2(.81*points[:, 0], points[:, 2]-21.)
    return top, anchors, points, angle


def first_row(anchors):
    """Stitch a denser row onto the unsplit edges of the ivory inset."""
    offset = len(anchors)
    root = np.searchsorted((anchors[:-1]+anchors[1:])*.5, np.arange(anchors[-1])+.5)
    lower = np.arange(anchors[-1])+offset
    fan = np.column_stack((root, lower, lower+1))
    start = np.arange(offset-1)
    bridge = np.column_stack((start, np.searchsorted(root, start+1)+offset, start+1))
    # Flip the diagonal where the raised piping meets the armhole.
    # The inset ends at stitch 12, the outer piping starts 14 stitches later.
    i = 12+14
    fan[anchors[i], 2] = i+1
    bridge[i] = [i+1, lower[anchors[i]], lower[anchors[i]]+1]
    return np.vstack((fan, bridge))


def cloth_binding(y, transition=1.):
    # Same two spine bones as the fitted waist. Retain the single-joint
    # encoding at the halter so coincident vertices share exact skin data.
    j, w = fit.trunk(y)
    w[:, 0] *= np.broadcast_to(transition, y.shape).ravel()
    w[:, 1] = 1.-w[:, 0]
    fixed = w[:, 1] == 1.
    j[fixed] = [5, 0, 0, 0]
    w[fixed] = [1., 0., 0., 0.]
    return j, w


def swatch(u, v, lower=False):
    u, v = np.broadcast_arrays(u, v)
    return np.column_stack((.5+.488*u.ravel(), .014+.472*v.ravel()+.5*lower))


def drape(start, a, edge, axis):
    """Relax the old diagonal edges into a curved panel between the inset and the sash."""
    u = a/pi
    v = np.array([.0, .054, .095, .14, .19, .245, .30, .36, .42, .48, .54, .60,
                  .66, .72, .78, .84, .89, .93, .96, .98, 1.])[:, None]
    s = np.sin(pi*v)
    # Relax the diagonal facets of the old neckline into the new surface.
    # The tangential spacing changes at the shoulder's double row of piping.
    kernel = np.exp(-((a[:, None]-a)/.076)**2)*np.gradient(a)
    smooth = kernel@start/kernel.sum(axis=1)[:, None]
    soften = ramp(.008, .125, u)*(1.-ramp(.43, .55, u))
    field = blend(start, edge, v[..., None])
    decay = .18-.096*np.exp(-((u-.364)/.04)**2)
    field += (smooth-start)*(soften*ramp(0., decay, v)*(1.-v))[..., None]
    # Rounded sections from shoulder to side, with a shallow turn at the
    # inset. Keep the star mount and the centre-back seam on their axes.
    wing = ramp(.07, .47, u)
    height = (start[:, 1]-edge[:, 1])/110.
    fullness = (3.8+2.2*wing)*height*s*(1.85-1.39*v)
    fullness += 10.1*np.exp(-((u-.209)/.163)**2)*height*s*(1.27-.56*v)
    fullness += 1.3*np.exp(-((v-.12)/.105)**2)*ramp(.04, .2, u)
    gather = np.exp(-((u-.158)/.105)**2)
    fullness += 1.52*gather*s*np.sin(11.8*v+6*u)
    fullness -= 1.28*gather*np.exp(-((v-.77+1.52*u)/.075)**2)
    field += fullness[..., None]*axis
    field[..., 0] -= 3.45*wing*axis[:, 0]*s*ramp(.22, .85, v)
    field[-1] = edge
    return field[1:], v[1:]


def facing(outer, axis):
    """Turn the outer seam over a 0.7 mm radius into a recessed facing."""
    depth = 3.+15.*ramp(0., .115, np.linspace(0., 1., len(outer)))
    angle = np.linspace(0., 1., 7)[:, None]*(pi/2+np.arctan2(4.7, depth-.7))
    rim = outer-.7*(1.-np.cos(angle))[..., None]*axis
    rim[..., 1] += .7*np.sin(angle)
    inset = outer-depth[:, None]*axis-[0., 4., 0.]
    return np.vstack((rim, inset[None]))


def waistband(a, axis):
    """Curve the sash over the front and gather it just under the setting."""
    sn, cs = axis[:, 0], axis[:, 2]
    lift = np.maximum(cs, 0.)**3.15
    sweep = 7.3*np.sin(2*a)**2*np.maximum(cs, 0.)+2.1*np.sin(4*a)**2*lift
    y = 1204.+39.*lift-sweep
    waist = xyz(130.2*sn, y, 22.+106.*cs+21.*lift)
    edge = waist-1.9*axis
    band = CubicSpline([0., .10, .53, .88, .96, 1.], np.stack((
        edge, waist+xyz(0., -1.15, 0.),
        xyz(128.4*sn, 1188.+35.*lift-.87*sweep, 21.+104.*cs+24.*lift),
        xyz(127.6*sn, 1170.+31.*lift-.77*sweep, 18.+101.*cs+21.*lift),
        xyz(126.3*sn, 1169.+31.*lift-.73*sweep, 18.+99.*cs+21.*lift),
        xyz(120.*sn, 1172.+31.*lift-.73*sweep, 17.+94.*cs+20.*lift))))
    t = np.array([0., .034, .067, .10, .155, .24, .345, .45, .55, .65, .75,
                  .848, .88, .91, .94, .96, .98, 1.])
    sash = band(t)
    curl = np.sin(pi*t[:, None])*np.sin(7*t[:, None]+6*a)*np.exp(-((a/pi-.165)/.142)**2)
    sash += 1.4*curl[..., None]*axis
    # The turned hem continues inward so that the satin ends in a dark lining.
    inside = xyz(114.*sn, 1177.+30.*lift-.73*sweep, 17.+89.*cs+4.*lift)
    sash = np.vstack((sash, inside[None]))
    return sash, np.r_[t, 1.018]


def pattern(upper):
    g = ribbon.Ribbon()
    g.label = BODICE
    top, anchors, start, a = neckline(upper)
    sn, cs = np.sin(a), np.cos(a)
    sn[-1] = 0.
    axis = xyz(sn, 0., cs)
    u = a/pi
    sash, t = waistband(a, axis)
    lining = facing(top[-ARMHOLE:], axis[-ARMHOLE:])
    cloth, v = drape(start, a, sash[0], axis)
    # Resolve the short centre point and its spine weight against the bib.
    j, w = cloth_binding(cloth[..., 1], ramp(.0, .85, v))
    fj, fw = fit.rigid(len(top), 5)
    rows = np.arange(cloth.shape[0]*len(u)).reshape(-1, len(u))+len(top)
    left = rows[:-1, :-1]
    right = left+1
    faces = np.stack((left, left+len(u), right, right, left+len(u), right+len(u)), axis=-1)
    faces = np.vstack((first_row(anchors), faces.reshape(-1, 3)))
    shell = np.vstack((top, cloth.reshape(-1, 3)))
    skin = np.vstack((fj, j)), np.vstack((fw, w))

    for side in (1, -1):
        uv = np.vstack((swatch(side*u[anchors], 0.), swatch(side*u, v)))
        sign = np.array([side, 1., 1.])
        g.add("Navy", shell*sign, faces[:, ::side], skin, uv=uv)
        g.panel("Navy", lining*sign, 5, reverse=side>0)
        g.uvs["Navy"][-1] = swatch(side*u[-ARMHOLE:], np.linspace(0., .023, len(lining))[:, None])

        # Turn the last few millimetres of the sash over a narrow navy facing.
        hem = slice(11, None)
        face = slice(None, 12)
        for color, part in (("Violet", face), ("Navy", hem)):
            rows = sash[part]
            g.panel(color, rows*sign, cloth_binding(rows[..., 1]), reverse=side<0)
            g.uvs[color][-1] = swatch(side*u, t[part, None], color == "Violet")
    return g


def folds():
    """Paint contact, diffuse bounce and broken satin glints in pattern space."""
    y, x = np.indices((512, 2048))+.5
    x, seam = (x/2048-.5)/.488, (y/1024-.014)/.472
    u = abs(x)
    bias = np.sign(x)*ramp(.0, .16, u)*(1.-ramp(.37, .64, u))

    def wash(center, width):
        return np.exp(-((u-center)/width)**2)

    def stroke(x0, x1, y0, y1, bend, width, sharp=.4):
        t = np.clip((u-x0)/(x1-x0), 0., 1.)
        curve = blend(y0, y1, t)+4*bend*t*(1.-t)
        radius = width*np.sin(pi*t)**.78
        return ramp(0., .006+sharp*radius, radius-abs(v-curve))

    v = seam+.041*bias*np.sin(17*u+4*seam)
    u += .018*bias*np.sin(10*u+3*v)
    shade = .48*ramp(.50, .92, v)+.26*wash(.51, .115)
    shade += .72*(1.-ramp(.012, .094, v))
    shade += .61*stroke(.015, .235, .68, .42, .07, .108, .83)
    shade += .43*stroke(.46, .26, .12, .52, -.068, .085)
    shade += .39*stroke(.27, .033, .76, .94, .042, .050)
    shade += .48*ramp(.91, .98, v)
    shade += .36*stroke(.03, .22, .74, .26, .097, .054)
    light = .59*wash(.28, .174)*np.exp(-((v-.28)/.31)**2)
    light += .32*stroke(.058, .328, .59, .33, .083, .079, .72)
    light += .39*stroke(.475, .33, .18, .59, -.054, .042)
    light += .55*stroke(.34, .138, .107, .445, -.024, .127, .91)
    # Stagger the short flecks in the bend. The two sides catch different
    # portions of the key and the softer lilac bounce.
    glint = .43*stroke(.296, .352, .17, .195, -.013, .017)
    glint += .74*stroke(.242, .275, .214, .173, .008, .027)
    glint += .98*stroke(.273, .288, .136, .167, .008, .026)
    glint += .66*stroke(.261, .277, .224, .206, .009, .021)
    glint += .71*stroke(.239, .245, .274, .263, -.004, .022)
    glint += .62*stroke(.213, .229, .266, .249, .002, .019)
    glint += .52*stroke(.306, .316, .224, .237, -.013, .016)
    glint += .39*stroke(.141, .03, .57, .77, .053, .019)
    glint *= .72+.22*bias
    glint += .59*(1.-ramp(.201, .323, u))*np.exp(-((seam-.055)/.009)**2)
    glint += .23*stroke(.27, .145, .882, .961, .011, .011)
    light += .21*stroke(.444, .28, .85, .83, -.028, .039, .91)
    shade += .19*stroke(.446, .235, .958, .54, -.076, .164, .95)
    cloth = np.stack((shade, light, glint), axis=-1)

    # A soft pool of colour under the key, pinched at the centre clasp.
    shade = .59*(1.-ramp(.07, .18, seam))+.55*ramp(.65, .91, seam)
    shade += .91*wash(0., .066)+.63*wash(.455, .131)
    shade += .65*(1.-ramp(.049, .117, u+.163*abs(v-.414)))
    shade += .27*stroke(.39, .16, .81, .66, .02, .146)
    shade += .51*stroke(.025, .135, .50, .66, -.12, .097, .78)
    shade += .53*stroke(.48, .32, .24, .78, -.05, .161)
    light = (.13+.81*wash(.183, .122))*np.exp(-((v-.49)/.48)**2)
    light += .41*stroke(.015, .163, .31, .77, -.062, .126)
    light += .44*stroke(.26, .471, .67, .36, .053, .091)
    glint = .81*np.exp(-((seam-.127)/.016)**2)+.82*np.exp(-((seam-.824)/.013)**2)
    glint += .52*stroke(.13, .167, .68, .24, .02, .127)
    glint += .31*stroke(.145, .188, .69, .29, .036, .089)
    glint += .59*stroke(.20, .213, .43, .30, -.016, .039)
    glint += .43*stroke(.273, .254, .47, .63, .021, .071)
    glint += .56*stroke(.033, .116, .60, .72, -.076, .039)
    glint += .49*stroke(.331, .40, .61, .41, .047, .045)
    ribbon_mask = np.stack((shade, light, glint), axis=-1)
    return np.rint(255*np.clip(np.vstack((cloth, ribbon_mask)), 0., 1.)).astype(np.uint8)


def materials():
    Image.fromarray(folds()).save(TOON / "Textures" / MARKS)
    changes = {
        "Navy": {3: .82, 5: .115, 6: .085, 7: .032, 9: .76, 10: .84, 13: .60, 14: .465},
        "Violet": {3: .82, 5: .11, 6: .106, 7: .04, 10: .82, 13: .87, 14: .37},
    }
    result = {}
    for color, adjustments in changes.items():
        mat = read_json(fabric.MATERIALS / ("Fabric"+color+".material"))
        mat["resources"]["customTexture0"] = fabric.URI+"Textures/"+MARKS
        mat["valueParameters"].update({str(k): [v]*4 for k, v in adjustments.items()})
        if color == "Navy":
            mat["valueParameters"].update({"11": [.067, .061, .194, 1.], "12": [.252, .247, .555, 1.]})
        if color == "Violet":
            mat["valueParameters"].update({"11": [.301, .166, .629, 1.], "12": [.897, .428, .968, 1.]})
        result[color] = "Bodice"+color
        write_json(fabric.MATERIALS / (result[color]+".material"), mat)
    return result


def build():
    preset = read_json(GEMINI / (flounce.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (flounce.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (flounce.NAME+".mcrig.json"))
    sources = {s["id"]: s for s in scene["sources"]}
    old = dress.pattern().groups
    upper = ribbon.Ribbon()
    couture.halter(upper, old)
    payload = bytearray()
    base = cut_view(SCENES / sources["outfit"]["path"], old, {"Navy": (1,), "Violet": (1,)}, payload)
    top = cut_view(SCENES / sources["couture"]["path"], upper.groups, {"Navy": (1, 3)}, payload)
    cloth = ribbon.garment_view(scene, rig, payload, base["asset"]["copyright"],
                                pattern(upper.groups), "bodice", materials())
    for source, suffix, doc in (("outfit", "Base", base), ("couture", "Top", top), ("bodice", "", cloth)):
        doc["buffers"].append({"uri": BODICE+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonBodice.py"
        name = BODICE+suffix+".gltf"
        if source != "bodice":
            sources[source]["path"] = fit.SOURCE+name
        write_json(TOON / name, doc)
    (TOON / (BODICE+".bin")).write_bytes(payload)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25J / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
