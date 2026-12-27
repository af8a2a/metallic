"""Stage 25L. Bias-cut bell sleeves with a turned cuff and a second ivory fold.

Keep the 25K armbands, hand clearance and rig. All distances here are in mm.
"""

from math import pi

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

import BuildGeminiToonBodice as bodice
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonOutfit as fit
import BuildGeminiToonRibbon as ribbon
import BuildGeminiToonTailoring as tailoring
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, blend, read_json, unit, write_json, xyz
from BuildGeminiToonShape import ramp


NAME = "GeminiToonFit_25L"
BELL = "GeminiToonBell"
MARKS = "Bell_Folds.png"
COUNT = 56
PAD = .006
# Indices in the 25F pattern. Remove both sleeves together with their drops.
REPLACED = {
    "Navy": range(12, 16), "Violet": (10, 11), "Ink": range(2, 6),
    "Lining": range(14, 22), "Filigree": range(32, 52), "Prism": range(16, 24),
}


def section(pattern, color, index):
    """Carry the forearm fraction as a fourth component of each ring."""
    p, _, _, w, _ = pattern[color][index]
    return np.column_stack((p, w[:, 1])).reshape(-1, COUNT, 4)


def shift(ring, delta):
    out = ring.copy()
    out[..., :3] += delta
    return out


def sweep(rings):
    # Pull the hanging corner behind the wrist. Fade to zero on the palm side
    # so the short lip does not come down over the fingers.
    a = fit.circle(COUNT)
    fall = ramp(1100., 852., rings[..., 1])*ramp(-.05, .84, -np.sin(a))
    return shift(rings, xyz(-12*fall, 5*fall**2, -74*fall**1.17))


def gaussian(x, width):
    return np.exp(-(x/width)**2)


def tucks(a, t, sign):
    """Short diagonal pinches at the wrist and one broader tension fold."""
    outside = ramp(.21, .86, np.cos(a))
    slant = t-.075*np.sin(a*2+.31*sign)
    first = gaussian(slant-.705, .052)*outside
    second = gaussian(slant-.843+.037*np.cos(3*a), .037)*outside
    valley = gaussian(slant-.771, .040)*outside
    line = np.cos(4*a+1.65*t+.24*sign+.4*np.sin(a))
    return first, second, valley, line


def shell(pattern, sign):
    controls = sweep(section(pattern, "Navy", 0))
    # Retain the original 56 stitches and blend elbow weights piecewise so
    # that overshoot in the interpolated folds cannot change the rig.
    t = np.r_[np.linspace(0., 3., 7), np.linspace(3.2, 6., 15)]
    j = np.minimum(t.astype(int), 5)
    cloth = CubicSpline(np.arange(7), controls)(t)
    cloth[..., 3] = blend(controls[j, :, 3], controls[j+1, :, 3], (t-j)[:, None])
    a = fit.circle(COUNT)
    v = t[:, None]/6.
    arc = ramp(.28, .84, v)*ramp(1., .88, v)
    side = ramp(.0, .86, -np.sin(a))
    first, second, valley, line = tucks(a, v, sign)
    along = np.gradient(cloth[..., :3], axis=0)
    around = np.roll(cloth[..., :3], -1, axis=1)-np.roll(cloth[..., :3], 1, axis=1)
    outward = unit(np.cross(around, along))
    volume = 5.6*first+4.8*second-2.45*valley
    volume += 5.8*line*arc*side
    cloth = shift(cloth, volume[..., None]*outward)
    cloth = shift(cloth, xyz(0., -14.*side*np.sin(pi*v)**2, -8.*arc*side))
    cloth[[0, -1]] = controls[[0, -1]]
    return cloth, t/6.


def binding(pattern, end):
    """Fine inset braid above a rolled violet edge, folding back towards the lining."""
    seam, roll = sweep(section(pattern, "Violet", 0))
    start = sweep(section(pattern, "Lining", 0))[-1]
    cord = blend(end, seam, .63)
    return np.stack([end, blend(end, seam, .39), cord, blend(end, seam, .76), seam,
                     blend(seam, roll, .69), roll, blend(roll, start, .15), start])


def flounce(pattern, start, sign):
    """A short ivory overfold, a shaded return and a longer inner point."""
    a = fit.circle(COUNT)
    back = ramp(.11, .89, -np.sin(a))
    # Keep the original pendant at the front point, clear of the back hair.
    tip = section(pattern, "Ivory", 1)[-1]
    lining = sweep(section(pattern, "Lining", 2))
    underside = lining[-1]
    normal = unit(start[:, :3]-underside[:, :3])
    wave = np.sin(6*a+.33*sign)+.48*np.sin(9*a-.53*sign)
    # Give the rear crease a longer break than the shallow scallops at the palm.
    pitch = .51+.099*wave+.075*back
    span = .64+.52*back

    def pleat(t, lift):
        return shift(blend(start, tip, np.broadcast_to(t, (COUNT,))[:, None]),
                     (span*lift)[:, None]*normal)

    outer = np.stack((start, pleat(.21*pitch, 2.1), pleat(.61*pitch, 5.1),
                      pleat(.91*pitch, 5.8), pleat(pitch, 5.2), pleat(pitch+.014, 4.1),
                      pleat(pitch-.07, 1.6), pleat(pitch-.058, .62),
                      pleat(pitch+.015, .57), pleat(.78+.024*wave, 1.14),
                      pleat(.88+.016*wave, .93), pleat(.928+.012*wave, .69), tip))
    lining = np.vstack((lining, [blend(underside, tip, .55), blend(underside, tip, .88), tip]))
    return outer, lining


def sew(g, side, tile, rings, v, stripes, inside=False):
    """Each binding shares its complete perimeter and skin with both neighbours."""
    bone, sign = (9, 1) if side == 0 else (13, -1)
    # Place the UV cut down the inside of the arm.
    cols = (np.arange(COUNT+1)+COUNT//2) % COUNT
    u = .5*side+np.linspace(PAD, .5-PAD, COUNT+1)
    first = 0
    for color, last in stripes:
        part = rings[first:last+1, cols]
        forearm = part[..., 3].ravel()
        skin = fit.skin(len(forearm), (bone, 1.-forearm), (bone+1, forearm))
        g.panel(color, part[..., :3]*[sign, 1., 1.], skin, reverse=(side == 0) != inside)
        normal = g.groups[color][-1][4].reshape(len(part), COUNT+1, 3)
        normal[:, 0] = normal[:, -1] = unit(normal[:, 0]+normal[:, -1])
        y = .25*tile+PAD+(.25-2*PAD)*v[first:last+1]
        g.uvs[color][-1] = np.stack(np.meshgrid(u, y), axis=-1).reshape(-1, 2)
        first = last


def pattern(old, *, drape=None, pendant=ribbon.drop):
    prior = ribbon.Ribbon()
    ribbon.cuffs(prior, old)
    source = prior.groups
    g = ribbon.Ribbon()
    g.label = BELL
    for side, sign in enumerate((1, -1)):
        cloth, v = shell(source, sign)
        border = binding(source, cloth[-1])
        folds, lining = flounce(source, border[-1], sign)
        dark = section(source, "Ink", 1)
        dark[-1] = sweep(dark[-1])
        tip = folds[-1, :, 1].argmin()
        if drape is not None:
            drape(cloth, border, folds, lining, dark)
        sew(g, side, 0, cloth, v*.855, (("Navy", len(v)-1),))
        sew(g, side, 0, border, np.linspace(.855, 1., len(border)),
            (("Navy", 2), ("Ivory", 3), ("Navy", 4), ("Violet", 6), ("Lining", 8)))
        sew(g, side, 1, folds, np.linspace(0., 1., len(folds)),
            (("Ivory", 4), ("Lining", 5), ("Violet", 6), ("Lining", 7),
             ("Ivory", 10), ("Lining", 11), ("Ivory", 12)))
        sew(g, side, 2, lining, np.linspace(0., 1., len(lining)),
            (("Navy", 1), ("Violet", 2), ("Lining", 3), ("Ivory", 5)), inside=True)
        sew(g, side, 3, dark, np.arange(2), (("Navy", 1),), inside=True)
        mount = tuple(a[tip] for a in fit.skin(COUNT, (9+4*side, 1.-folds[-1, :, 3]),
                                               (10+4*side, folds[-1, :, 3])))
        pendant(g, folds[-1, tip, :3]*[sign, 1., 1.], mount, sign, .73, front=True)
    return g


def masks():
    """Paint each pair of sleeves with the same coordinates as the cut patterns."""
    y, x = np.indices((512, 2048))+.5
    sign = np.where(x < 1024, 1., -1.)
    a = ((x % 1024/2048-PAD)/(.5-2*PAD)-.5)*2*pi
    v = (y/2048-PAD)/(.25-2*PAD)

    def pack(shade, light, sheen):
        channels = np.stack((shade, light, sheen), axis=-1)
        return np.rint(255*np.clip(channels, 0., 1.)).astype(np.uint8)

    def stroke(from_v, to_v, start, end, arch, width):
        t = np.clip((v-from_v)/(to_v-from_v), 0., 1.)
        sweep = 4*t*(1.-t)
        axis = blend(start, end, t)+arch*sweep
        distance = width*sweep**.77-abs(a-axis)
        return ramp(0., .017+.29*width, distance)

    first, second, valley, line = tucks(a, v/.855, sign)
    shade = .58*ramp(.28, .01, v)+.40*ramp(.6, -.94, line)+.59*valley
    shade += .62*stroke(.27, .91, -.56, -1.27, .10, .21)
    shade += .45*stroke(.36, .73, .98, -.08, -.19, .135)
    shade += .6*stroke(.31, .66, 1.74, .78, .1, .23)
    shade += .69*stroke(.81, .44, -1.73, -1.31, -.09, .14)
    light = .44*first+.47*second+.3*ramp(.06, .93, line)
    light += .41*stroke(.81, .36, -.95, -.35, .08, .21)
    light += .33*stroke(.46, .84, 1.29, .37, -.10, .24)
    fleck = .43*stroke(.42, .61, 1.19, .39, .045, .06)
    fleck += .29*stroke(.47, .736, -.62, -.99, .079, .055)
    fleck += .38*stroke(.651, .814, .34, 1.19, -.12, .10)
    fleck += .32*stroke(.56, .74, .18, 1.09, -.055, .045)
    # Diagonal, broken satin planes along the outside of the wrist.
    shade += .44*stroke(.72, .53, -.62, .51, -.19, .085)
    shade += .5*stroke(.39, .83, .51, .67, .26, .083)
    shade += .45*stroke(.18, .51, .18, -.21, .083, .15)
    light += .37*stroke(.18, .47, .31, -.12, .082, .096)
    light += .42*stroke(.29, .69, -.19, -.76, .12, .13)
    fleck += .52*stroke(.41, .65, .6, -.42, -.012, .082)
    fleck += .41*stroke(.51, .64, -.015, -.53, .02, .048)
    fleck += .29*stroke(.67, .84, .09, -.32, .06, .046)
    fleck += .6*stroke(.13, .28, .29, .52, -.10, .076)
    fleck += .47*stroke(.19, .34, .39, .68, -.08, .044)
    shade += .51*stroke(.34, .839, -.41, -.79, .18, .093)
    shade += .39*stroke(.784, .571, .016, .69, -.018, .049)
    light += .45*stroke(.66, .842, -.34, -1.18, -.039, .165)
    light += .41*stroke(.39, .69, .51, .15, .027, .085)
    fleck += .39*stroke(.625, .799, -.24, -.92, -.059, .051)
    fleck += .46*stroke(.718, .805, .72, .16, .037, .046)
    shade = np.where(v > .855, .72*gaussian(v-.876, .026)+.56*ramp(.952, .99, v), shade)
    fleck += .76*gaussian(v-.938, .006)
    outer = pack(shade, light, fleck)

    wave = np.cos(6*a+.4*sign+1.5*v)+.4*np.sin(9*a-3*v)
    shade = .65*ramp(.18, .0, v)+.72*gaussian(v-.545, .105)+.38*ramp(-.16, -.95, wave)
    shade += .56*stroke(.0, .3, -.91, -1.38, -.04, .14)
    shade += .52*stroke(.57, .94, -.53, -1.25, .04, .10)
    shade += .38*stroke(.42, .14, .32, .72, .019, .13)
    light = .55*ramp(.1, .93, wave)+.44*gaussian(v-.315, .055)
    fleck = .56*gaussian(v-.302, .017)+.6*gaussian(v-.938, .018)
    shade += .73*stroke(.53, .91, -.12, -.84, .073, .118)
    shade += .48*stroke(.04, .30, .67, .15, .034, .11)
    shade += .82*gaussian(v-.63, .054)
    fleck += .67*stroke(.11, .31, .01, -.82, .041, .105)
    # The longer return opens into a fan below the trailing corner.
    shade += .77*stroke(.12, .33, -1.12, -1.61, -.037, .095)
    shade += .69*stroke(.53, .99, -1.19, -1.53, -.043, .11)
    light += .69*stroke(.01, .29, -.82, -1.52, -.015, .19)
    light += .66*stroke(.64, .97, -.92, -1.41, .055, .12)
    fleck += .51*stroke(.161, .31, -1.036, -1.495, -.041, .092)
    facing = pack(shade, light, fleck)

    shade = .63*ramp(.74, .19, v)+.52*ramp(-.05, -.97, wave)
    shade += .72*stroke(.4, .96, -1.54, -1.91, .021, .12)
    light = .56*ramp(.08, .95, wave)*ramp(.14, .78, v)
    inside = pack(shade, light, .49*gaussian(v-.872, .018))
    throat = pack(.9-.26*v, .14*light, .07*light)
    return np.vstack((outer, facing, inside, throat))


def materials():
    Image.fromarray(masks()).save(TOON / "Textures" / MARKS)
    changes = {
        "Navy": {3: .82, 5: .10, 6: .079, 7: .026, 10: .98, 13: .74, 14: .42},
        "Ivory": {6: .049, 7: .017, 10: .97, 13: .71, 14: .41},
        "Violet": {6: .092, 10: .85, 13: .71, 14: .43},
        "Lining": {10: .93, 13: .56, 14: .22},
    }
    result = {}
    for color, values in changes.items():
        mat = read_json(fabric.MATERIALS / ("Fabric"+color+".material"))
        mat["resources"]["customTexture0"] = fabric.URI+"Textures/"+MARKS
        params = mat["valueParameters"]
        params.update({str(k): [value]*4 for k, value in values.items()})
        if color == "Navy":
            params.update({"11": [.097, .087, .251, 1.], "12": [.31, .28, .62, 1.]})
        if color == "Ivory":
            params.update({"11": [.91, .84, .88, 1.], "0": [.47, .41, .67, 1.]})
        result[color] = "Bell"+color
        write_json(fabric.MATERIALS / (result[color]+".material"), mat)
    return result


def build():
    preset = read_json(GEMINI / (tailoring.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (tailoring.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (tailoring.NAME+".mcrig.json"))
    source, = (s for s in scene["sources"] if s["id"] == "ribbon")
    old = dress.pattern().groups
    pieces = ribbon.pattern(old).groups
    # The crystal shader stores a separate UV for each face corner, so the
    # original packed indices reference the expanded facets, not the fans.
    pieces["Prism"] = [(p[f.ravel()], np.arange(f.size).reshape(-1, 3))
                       for p, f, *_ in pieces["Prism"]]
    payload = bytearray()
    base = bodice.cut_view(SCENES / source["path"], pieces, REPLACED, payload)
    base = tailoring.retain_draws(scene, rig, base, "ribbon", BELL+"Base", {"GeminiToonRibbon_Ivory": 896})
    source["path"] = fit.SOURCE+BELL+"Base.gltf"
    cloth = ribbon.garment_view(scene, rig, payload, base["asset"]["copyright"], pattern(old), "bell", materials())
    for name, doc in ((BELL, cloth), (BELL+"Base", base)):
        doc["buffers"].append({"uri": BELL+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonBell.py"
        write_json(TOON / (name+".gltf"), doc)
    (TOON / (BELL+".bin")).write_bytes(payload)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25L / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
