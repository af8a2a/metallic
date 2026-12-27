"""Stage 25Y. Narrow, piped centre tabard, independent hip falls and star chains.

Fit in bind-pose millimetres. Start at the existing 47% belt seam and
leave the fitted belt, underlying pleats, petticoat and back trains intact.
"""

from math import pi

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

import BuildGeminiToonBodice as bodice
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
from BuildGeminiToonBrush import pack, sweep
import BuildGeminiToonRibbon as ribbon
import BuildGeminiToonSkirtDrape as drape
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, SOURCE, TOON, blend, read_json, skin, write_json, xyz
from BuildGeminiToonShape import bell, ramp


NAME = "GeminiToonFit_25Y"
TABARD = "GeminiToonTabard"
# Remove the two old hip mounts, the broad chain and its small right drop.
# The middle star, the rear bow and every other setting stay on the dress.
CUTS = {"Ink": range(10, 14), "Filigree": range(29, 84), "Prism": range(15, 21)}
REPLACED = ("waistHem", "skirtDrape")
MATERIALS = {"Navy": "Tabard", "Violet": "TabardLilac", "Ivory": "VeilUnderlay"}
TILE = 256
HEIGHT, PAD, FACE = 384, 8, 320


def chart(u, v, side):
    return np.column_stack(((side*TILE+PAD+u.ravel()*(TILE-2*PAD))/(2*TILE),
                            (PAD+v.ravel()*FACE)/HEIGHT))


def paint():
    """Quiet centre panel and brushed violet turnbacks on the flanking falls."""
    y, x = np.indices((HEIGHT, TILE))+.5
    u = (x-PAD)/(TILE-2*PAD)
    v = (y-PAD)/FACE
    # Soft contact below the chain, with a single main crease following
    # the rising corner of the inset. Reserve the lower gutter for the lip.
    turn = bell(u, .815-.259*v, .095)
    corner = bell(u, .93-.286*v, .051)
    pocket = .094-.23*(2.*u-1.)**2
    shade = .452+.206*bell(v, pocket, .09)+.184*ramp(.24, -.07, v)
    shade += (.187*corner-.094*turn)*ramp(.16, .76, v)+.13*ramp(.975, 1.05, v)
    shade += .113*sweep(u, v, (.847, .125), (.462, .94), .087, .051)
    sheen = .075+turn*.253*ramp(.21, .9, v)
    sheen += .162*bell(u, .107+.092*v, .066)*bell(v, .665, .44)
    sheen += .239*sweep(u, v, (.883, .448), (.62, .878), .041, -.024)
    sheen += .16*sweep(u, v, (.145, .72), (.36, .174), .039, -.028)
    sheen += .162*sweep(u, v, (.174, .456), (.693, .202), .054, .021)
    silk = .199*sweep(u, v, (.694, .75), (.796, .568), .017, .007)
    silk += .156*sweep(u, v, (.137, .575), (.143, .734), .013, -.003)
    silk += .11*sweep(u, v, (.289, .849), (.481, .932), .011, .008)
    outer = ramp(1.05, 1., v)
    centre = shade, outer*sheen, outer*silk, np.ones_like(v)
    light = .133+.25*corner, .177+.51*u, outer*(.182*turn+.17*bell(u, .079, .077))

    # The side panels share the same grain. Ease the reflected stripe
    # into the upper seam so it does not read as a separate painted line.
    ridge = .5+.5*np.cos(4.8*pi*u+.71*v)
    band = bell(u, .069+.041*np.sin(4.8*v), .065)*ramp(.013, .393, v)
    release = ramp(.06, .42, v)*ramp(1., .86, v)
    shade = .554-.16*ridge+.21*ramp(.3, .012, v)-.14*band
    shade += .176*sweep(u, v, (.347, .042), (.228, .728), .085, -.045)
    sheen = .088+.225*ridge*release+.36*band
    sheen += .23*sweep(u, v, (.67, .064), (.86, .507), .054, .017)
    sheen += .161*sweep(u, v, (.262, .347), (.492, .878), .065, .038)
    sheen += .29*sweep(u, v, (.189, .167), (.14, .927), .018, -.035)
    silk = .249*sweep(u, v, (.76, .589), (.729, .797), .018, -.012)
    silk += .187*sweep(u, v, (.235, .899), (.333, .759), .015, -.011)
    silk += .191*sweep(u, v, (.437, .277), (.591, .562), .013, .03)
    # A narrow interrupted edge accent continues the direction of the chain.
    cord = bell(u, .074+.022*np.sin(4.2*v), .009)*ramp(.02, .22, v)*ramp(.982, .928, v)
    cord *= .58+.19*np.sin(13.*v)+.21*np.sin(26.*v)
    sides = shade-.18*cord, sheen+.51*cord, silk+.53*cord, 1.-.67*band
    gleam = .144+.267*band, .337+.295*v, .204*ridge*release+.334*band
    navy = read_json(fabric.MATERIALS / "SkirtDrape.material")
    for slot, name, cells in (("customTexture0", "Folds", (centre, sides)),
                              ("customTexture1", "Reflection", (light, gleam))):
        texture = "Tabard_"+name+".png"
        atlas = np.hstack([np.stack(cell, axis=-1) for cell in cells])
        Image.fromarray(pack(atlas)).save(TOON / "Textures" / texture)
        navy["resources"][slot] = fabric.URI+"Textures/"+texture
    navy["valueParameters"]["11"] = [.096, .089, .251, 1.]
    write_json(fabric.MATERIALS / "Tabard.material", navy)
    lilac = read_json(fabric.MATERIALS / "SkirtLilac.material")
    lilac["resources"] = navy["resources"]
    write_json(fabric.MATERIALS / "TabardLilac.material", lilac)
    silver = read_json(fabric.MATERIALS / "DressFiligree.material")
    silver["valueParameters"]["11"] = [.703, .664, .808, 1.]
    write_json(fabric.MATERIALS / "TabardSilver.material", silver)


def sew(g, pins, steps, p, t, dye, u, v, *, flank=False):
    """Split a continuous mesh at dye boundaries, keeping normals and weights."""
    rows, cols = p.shape[:2]
    sway = .87*t.ravel()**1.6
    side = np.clip(.5+1.8*p[..., 0].ravel()/255., 0., 1.)
    binding = skin(p[..., 0].size, (2, 1.-sway), (68, sway*side), (71, sway*(1.-side)))
    # The narrow seam at the waist must retain the unsplit belt intervals.
    patch = ribbon.Ribbon()
    drape.sew(patch, "Navy", pins, steps, p, binding, chart(u, v, flank),
              chart(u[0, ::steps], np.zeros(len(pins)), flank))
    points, faces, joints, weights, normals = patch.groups["Navy"][0]
    coords = patch.uvs["Navy"][0]
    first = (len(pins)-1)*(steps+1)
    swatches = np.r_[np.zeros(first, dtype=int), np.repeat(dye.ravel(), 2)]
    for i, color in enumerate(("Navy", "Ivory", "Violet")):
        if i not in swatches:
            continue
        ids, f = np.unique(faces[swatches == i], return_inverse=True)
        uv = np.full((len(ids), 2), .125) if color == "Ivory" else coords[ids]
        g.add(color, points[ids], f.reshape(-1, 3), (joints[ids], weights[ids]), normals[ids], uv=uv)
    return tuple(data.reshape(rows, cols, 4) for data in binding)


def front(g, ring):
    """A single centre fall with an inset on the wearer's left."""
    pins = ring[np.arange(-12, 13)]
    steps = 4
    x = np.linspace(0., 1., steps*(len(pins)-1)+1)
    s = np.linspace(0., 1., len(pins))
    root = CubicSpline(s, pins)(x)
    # A shallow point and a slight lift on the light side.
    edge = CubicSpline([0., .05, .24, .456, .50, .549, .75, .94, 1.],
                       [862., 858., 844., 832.5, 829., 833., 849., 868., 874.],
                       bc_type="natural")(x)
    length = root[:, 1]-edge
    levels = [.036, .083, .14, .21, .286, .36, .44, .521, .575, .61, .646,
              .684, .722, .762, .81, .85, .894, .93, .963, 1.]
    u, v = np.meshgrid(x, levels)
    # Bend the horizontal course at the lilac corner into a rising bias cut.
    v += (.097*ramp(.32, .625, u)-.183*ramp(.58, 1.07, u))*bell(v, .646, .246)*ramp(1., .82, v)
    tape = 3.37+.23*np.cos(13*x)
    lip = 8.8-5.1*ramp(.5, .71, x)
    cut = 1.-(lip+tape)/length
    t = np.vstack((v*cut, 1.-lip/length, 1.-lip*.48/length, np.ones_like(x)))
    u = np.broadcast_to(x, t.shape)
    width = .982+.025*np.sin(pi*t)-.022*bell(t, .73, .21)
    end = 81.*(2.*u-1.)*width+13.*t
    horizontal = blend(root[:, 0], end, t)
    a = 2.*u-1.
    depth = 224.-11.*a*a
    z = blend(root[:, 2], depth, t)+7.3*np.sin(pi*t)+5.9*ramp(0., .24, t)
    ridge = 4.8*bell(u, .11+.09*t, .103)-3.2*bell(u, .27-.12*t, .08)
    ridge += 5.5*bell(u, .81-.254*t, .142)-3.4*bell(u, .936-.30*t, .074)
    z += ridge*ramp(.1, .8, t)+2.9*ramp(.84, 1., t)*bell(u, .954, .21)
    p = xyz(horizontal, root[:, 1]-t*length, z)
    # Turn a short facing under the hem without thickening the silhouette.
    p[-2, :, 2] += 1.
    p = np.concatenate((p, p[-1:]-[0., .18, 1.07], p[-1:]+[0., 2.25, -3.2]))
    t = np.vstack((t, np.ones((2, len(x)))))
    u = np.broadcast_to(x, t.shape)
    dye = np.zeros((len(t)-1, len(x)-1), dtype=int)
    # The vertical piping turns across the lower point. Leave a wider
    # strip of indigo outside the pale line on the long side.
    stripe = len(levels)-1
    dye[10:stripe, 58:92] = 2
    dye[:stripe, 4:6] = 1
    dye[:stripe, 92:94] = 1
    dye[stripe, 4:94] = 1
    v = np.vstack((v, np.broadcast_to(np.linspace(1.036, 1.132, 5)[:, None], (5, len(x)))))
    j, w = sew(g, pins, steps, p, t, dye, u, v)
    # Continue both inlaid vertical lines over the belt, into the jump rings.
    for sign, start in ((-1, 4), (1, 92)):
        section = slice(start, start+3)
        seam = p[0, section]
        line = np.array([[87.*sign, 1073., 116.], [88.*sign, 1068., 124.],
                         [80.*sign, 1053., 126.], [76.*sign, 1044., 128.]])
        offset = seam-seam[1]
        strip = line[:, None]+np.array([.48, .63, .78, .95])[:, None, None]*offset
        tj, tw = skin(strip.size//3, (2, 1.))
        g.panel("Ivory", [*strip, seam], (np.vstack((tj, j[0, section])), np.vstack((tw, w[0, section]))))
        g.uvs["Ivory"][-1] = np.full((15, 2), .125)
    # Tiny four-point stitch on the long edge of the tabard.
    dress.plaque(g, p[13, 5]+[1., 0., 5.], [7., 9.], (j[13, 5], w[13, 5]), (-.15, .18, 1.))


def side_chain(g, p, j, w):
    """Drape the chain from the left clasp to the corner of the long fall."""
    shoulder = p[4, 5]+[-4., 0., 15.]
    start = np.array([-93., 1076., 122.])

    def trace(t):
        line = blend(start, shoulder, t[:, None])
        return line+xyz(-3.*np.sin(pi*t), -8.*np.sin(pi*t), 13.*np.sin(pi*t))

    # Wrap around the outer fold toward its small terminal star. One
    # rigid influence mix per link keeps the rings round as the fall moves.
    path = p[4:, 5].copy()+[-3., 0., 10.]
    path[0] = shoulder
    path[-1] = p[-1, 5]+[0., -5., 9.]
    curve = CubicSpline(path[0, 1]-path[:, 1], path, bc_type="natural")
    first = len(g.groups["Filigree"])
    dress.chain(g, trace, 2, 8.5, 1.02)
    dress.chain(g, lambda t: curve(t*(path[0, 1]-path[-1, 1])), 2, 9.6, 1.03)
    for points, _, joints, weights, _ in g.groups["Filigree"][first:]:
        joints[:] = j[4, 5]
        sway = np.interp(-points[:, 1].mean(), -np.r_[start[1], p[:, 5, 1]], np.r_[0., w[:, 5, 2]])
        weights[:] = (1.-sway, 0., sway, 0.)
    dress.plaque(g, shoulder, [13., 17.], (j[4, 5], w[4, 5]), (-.56, .18, 1.), pendant=True)


def fall(g, ring, sign):
    """Two asymmetric side panels leave the petticoat visible between the cuts."""
    left = sign < 0
    pins = ring[np.arange(12, 31)*sign]
    steps = 2
    width = steps*(len(pins)-1)+1
    u, v = np.meshgrid(np.linspace(0., 1., width),
                       [.052, .12, .201, .28, .36, .435, .51, .59, .66, .731, .80,
                        .855, .9, .935, .952, .966, .983, 1.])
    root = CubicSpline(np.linspace(0., 1., len(pins)), pins)(u[0])
    if left:
        x = 95.+134.*u+3.4*np.sin(3*pi*u)
        y = np.interp(u, [0., 3/36, 16/36, 31/36, 1.], [769., 750., 782., 817., 853.])
        z = 220.-42.*u
    else:
        x = 232.+25.*u
        y = np.interp(u, [0., 13/36, 27/36, 1.], [856., 829., 818., 836.])
        z = 188.-89.*u
    flare = v+(.062 if left else .146)*np.sin(pi*v)
    end = xyz(sign*x, y, z)
    p = blend(root, end, flare[..., None])
    p[..., 1] = blend(root[:, 1], y, v)
    ridge = 7.*np.cos(4.8*pi*u+.71*v)-2.6*np.sin(8.*pi*u-.6*v)
    p[..., 2] += (22.+ridge)*np.sin(2.93*v)+5.*ramp(0., .15, v)
    p[..., 0] += sign*(5.7+3.5*u)*np.sin(pi*v)
    if left:
        p[..., 0] += 4.8*bell(u, 0., .32)*np.sin(pi*v)
    dye = np.zeros((len(v)-1, width-1), dtype=int)
    if left:
        dye[-3, 2:33] = 1
        pins, p, u, v, dye = (pins[::-1], p[:, ::-1], u[:, ::-1], v[:, ::-1], dye[:, ::-1])
    else:
        dye[-4:, :28] = 2
        dye[-3, 3:27] = 1
    j, w = sew(g, pins, steps, p, v, dye, u, v, flank=True)
    for i, size in ((33, 1.), (5, .78)) if left else ((27, .72),):
        tip, mount = p[-1, i], (j[-1, i], w[-1, i])
        top = tip+[0., -9., 9.]
        dress.plaque(g, top, [14., 15.], mount, (.12*sign, .12, 1.), pendant=True)
        # A short loop sewn into the hem joins the top setting to the cloth.
        ends = p[-1, i-1:i+2]
        loop = np.array([[-1.45, 0., 0.], [0., 0., 0.], [1.45, 0., 0.]])
        g.panel("Filigree", [ends, tip+loop+[0., -2., 5.], top+loop], mount)
        dress.chain(g, lambda t: top+size*xyz(3.*sign*t, -8.-24.*t, 1.8*t), mount, 8.7, 1.22)
        dress.plaque(g, top+size*np.array([sign*3., -60., 5.]), [25.*size, 32.*size], mount,
                     (.17*sign, .11, 1.), point=.354, pendant=True)
    if left:
        side_chain(g, p, j, w)


def jewellery(g):
    """The centred chain hangs from a pair of high star-shaped clasps."""
    for sign in (-1, 1):
        dress.plaque(g, [sign*86., 1104., 110.], [20., 22.], 2, (.6*sign, .43, 1.),
                     anchor=(sign*83., 1099., 82.))
        dress.link(g, [sign*91., 1080., 118.], [sign*2., -12., 6.], [1., 0., 0.],
                   2, 8.3, 1.68, .32*sign)

    def chain(t):
        s = 2.*t-1.
        return xyz(86.*s, 1082.-63.*(1.-s*s), 169.-32.*s*s-17.*s**6)
    dress.chain(g, chain, 2, 8.4, 1.06)
    dress.chain(g, lambda t: xyz(93.+15.*t, 1074.-43.*t, 122.+57.*t+4.*np.sin(pi*t)), 2, 8.9, 1.07)
    # The large crystal lies against the right ivory pleats at a slight angle.
    pendant = dress.Dress()
    dress.plaque(pendant, [0., 0., 0.], [40., 47.], 2, (.31, .33, 1.), point=.327, pendant=True)
    a = .281
    rotation = np.array([[np.cos(a), np.sin(a), 0.], [-np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    for color, pieces in pendant.groups.items():
        for p, f, j, w, _ in pieces:
            g.add(color, p@rotation+[123., 990., 193.], f, (j, w))


def build():
    preset = read_json(GEMINI / (drape.NAME+".lookdev_preset.json"))
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    rig = read_json(SCENES / (drape.NAME+".mcrig.json"))
    scene["sources"] = [s for s in scene["sources"] if s["id"] not in REPLACED]
    scene["materials"] = [s for s in scene["materials"] if s["sourceId"] not in REPLACED]
    rig["sources"] = [s for s in rig["sources"] if s["sourceId"] not in REPLACED]
    original = dress.pattern().groups
    payload = bytearray()
    layer, = (s for s in scene["sources"] if s["id"] == "outfit")
    retained = bodice.cut_view(SCENES / layer["path"], original, CUTS, payload)
    layer["path"] = SOURCE+TABARD+"Base.gltf"
    g = ribbon.Ribbon()
    g.label = TABARD
    ring = original["Navy"][5][0][-144:]
    front(g, ring)
    fall(g, ring, -1)
    fall(g, ring, 1)
    jewellery(g)
    paint()
    doc = ribbon.garment_view(scene, rig, payload, retained["asset"]["copyright"], g, "tabard", MATERIALS)
    mount, = (m for m in scene["materials"] if m["sourceId"] == "tabard" and m["sourceName"] == TABARD+"_Filigree")
    mount["materialAsset"]["uri"] = fabric.URI+"Materials/TabardSilver.material"
    (TOON / (TABARD+".bin")).write_bytes(payload)
    for name, mesh in ((TABARD+"Base", retained), (TABARD, doc)):
        mesh["buffers"].append({"uri": TABARD+".bin", "byteLength": len(payload)})
        mesh["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonTabard.py"
        write_json(TOON / (name+".gltf"), mesh)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25Y / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
