"""Stage 25S. Paint the two bell sleeves and the waist panels in their existing 25R UVs."""

import numpy as np
from PIL import Image

import BuildGeminiToonBell as sleeve
import BuildGeminiToonFabric as fabric
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, read_json, write_json
from BuildGeminiToonPaint import NAME as PREVIOUS, stroke
from BuildGeminiToonShape import bell, ramp


NAME = "GeminiToonFit_25S"


def sweep(u, v, start, end, width, bend, peak=.38):
    """A loaded brush turning onto its edge, with a notch on the softer side."""
    x, y = start
    dx, dy = end[0]-x, end[1]-y
    t = np.clip(((u-x)*dx+(v-y)*dy)/(dx*dx+dy*dy), 0., 1.)
    d = ((u-x)*dy-(v-y)*dx)/np.hypot(dx, dy)-4*bend*t*(1.-t)
    radius = width*np.minimum(t/peak, (1.-t)/(1.-peak))
    lip = radius*(1.-.49*bell(t, peak+.13, .061)+.17*bell(t, peak-.08, .044))
    hard = ramp(0., .002+.15*radius, radius+d)
    soft = ramp(0., .003+.81*radius, lip-d)
    return hard*soft


def paint_sleeve(panel, side):
    """u=0 faces the outer elbow, u=.5 faces the front. v=.855 starts the piping."""
    h, w = panel.shape[:2]
    y, x = np.indices((h, w), dtype=np.float32)+.5
    u = (.5*x/w-.25)/(.25-sleeve.PAD)
    v = (.25*y/h-sleeve.PAD)/(.25-2*sleeve.PAD)
    # Stay clear of the underarm seam and preserve the top band and cuff line.
    active = ramp(.05, .166, v)*ramp(.855, .832, v)*ramp(.965, .75, abs(u))
    original = panel.astype(np.float32)/255.
    shade, light, fleck = original.transpose(2, 0, 1).copy()
    # Keep the sewn-in wrist gathers and the broad contact below the band.
    # Free up the elbow and the front of the sleeve for separate brushwork.
    front = ramp(-.29, .32, u)
    elbow = ramp(.09, .21, v)*ramp(.843, .48, v)
    shade *= 1.-(.49+.41*front)*elbow
    light *= .56-.33*front
    fleck *= .32-.24*front
    # Small pressure variations in the brush leave the actual seam fixed.
    u = u+.009*np.sin(27*v+6*u+side)+.003*np.cos(79*v-15*u)
    v = v+.006*np.cos(31*u-2*v+side)+.002*np.sin(73*u+11*v)
    if side == 0:
        # A long falling fold and a mostly quiet plane above the wrist.
        shade += .55*sweep(u, v, (.713, .124), (.367, .683), .085, -.027, .32)
        shade += .335*sweep(u, v, (.56, .314), (.197, .494), .065, .051)
        shade += .49*sweep(u, v, (-.315, .759), (-.048, .233), .085, -.057)
        shade += .33*stroke(u, v, .412, .685, .681, .735, .033, .022)
        light += .36*bell(u-.28*v, .18, .21)*bell(v, .46, .26)
        light += .28*stroke(u, v, .259, .196, .395, .363, .061, -.018)
        light += .43*sweep(u, v, (.557, .222), (.18, .659), .071, .053, .47)
        light += .31*sweep(u, v, (.033, .583), (-.193, .308), .049, -.018, .27)
        light += .47*sweep(u, v, (.167, .759), (.613, .716), .046, -.056)
        light += .39*stroke(u, v, .395, .799, .541, .776, .024, -.011)
        light += .24*bell(v, .771, .075)*bell(u, .086, .215)
        light += .47*sweep(u, v, (-.187, .81), (.206, .69), .056, -.04, .62)
        light += .39*stroke(u, v, .12, .794, .035, .836, .034, .017)
        fleck += .64*stroke(u, v, .393, .329, .269, .459, .012, .016)
        fleck += .8*stroke(u, v, .28, .423, .245, .478, .009, .006)
        fleck += .59*stroke(u, v, .229, .493, .218, .51, .008)
        fleck += .76*stroke(u, v, -.36, .81, -.162, .834, .009, .004)
        fleck += .92*stroke(u, v, .522, .756, .596, .724, .008, .003)
        fleck += .89*stroke(u, v, -.027, .818, .115, .812, .005, .006)
        fleck += .71*stroke(u, v, .093, .804, .185, .786, .004, .001)
        fleck += .79*stroke(u, v, .055, .818, .073, .79, .004)
        fleck += .79*stroke(u, v, .175, .799, .199, .789, .007)
    else:
        # A compressed elbow. Dark slivers bunch above the two wrist tucks,
        # then a pale broken edge turns back across the hem.
        shade += .39*sweep(u, v, (.384, .143), (.651, .403), .073, .025)
        shade += .36*stroke(u, v, .388, .091, .21, .376, .071, -.026)
        shade += .46*sweep(u, v, (.566, .445), (.09, .648), .068, -.021, .62)
        shade += .515*sweep(u, v, (-.14, .314), (.127, .554), .055, .028)
        shade += .51*stroke(u, v, .415, .654, .182, .705, .022, .028)
        light += .32*bell(u+.26*v, .683, .225)*bell(v, .592, .29)
        light += .48*sweep(u, v, (.385, .122), (.196, .47), .069, -.065, .26)
        light += .37*sweep(u, v, (.68, .553), (.196, .636), .057, -.019)
        light += .49*sweep(u, v, (.089, .711), (-.218, .626), .05, .032, .53)
        light += .45*sweep(u, v, (.329, .807), (.621, .715), .044, -.029)
        light += .28*bell(v, .782, .067)*bell(u, .124, .223)
        light += .4*stroke(u, v, .021, .799, .303, .615, .063, .032)
        light += .43*sweep(u, v, (-.355, .822), (.155, .807), .031, .024, .66)
        fleck += .92*stroke(u, v, -.278, .827, -.128, .813, .009, .006)
        fleck += .87*stroke(u, v, -.263, .811, -.233, .82, .008)
        fleck += .78*stroke(u, v, .364, .201, .478, .15, .01, .008)
        fleck += .76*stroke(u, v, .181, .258, .11, .245, .008, -.002)
        fleck += .7*stroke(u, v, .126, .233, .107, .215, .006)
        fleck += .82*stroke(u, v, .025, .602, -.125, .661, .013, -.014)
        fleck += .58*stroke(u, v, -.104, .64, -.162, .654, .008)
        fleck += .73*stroke(u, v, .32, .694, .422, .655, .011, -.005)
        fleck += .89*stroke(u, v, .521, .775, .282, .827, .012, -.012)
        fleck += .78*stroke(u, v, .398, .779, .365, .82, .009)
        fleck += .67*stroke(u, v, .302, .806, .268, .816, .007)
        fleck += .85*stroke(u, v, .163, .77, .062, .812, .007, -.003)
        fleck += .66*stroke(u, v, .12, .776, .101, .796, .005)
    updated = np.stack((shade, light, fleck), axis=2)
    panel[:] = pack(original+active[..., None]*(updated-original))


def pack(channels):
    return np.rint(255*np.clip(channels, 0., 1.)).astype(np.uint8)


def sleeves(atlas):
    for side, half in enumerate(np.hsplit(atlas[:atlas.shape[0]//4], 2)):
        paint_sleeve(half, side)


def waist(atlas):
    n, pad = fabric.TILE, fabric.PAD
    v, u = (np.indices((n, n), dtype=np.float32)+.5-pad)/(n-2*pad)

    def panel(name):
        row, col = divmod(fabric.TILES.index(name), 4)
        return atlas[row*n:(row+1)*n, col*n:(col+1)*n, :3]

    # The seams are fixed. Drift the interior reflections off the centreline.
    u += .012*np.sin(26*v+4*u)*np.sin(8*u+.41)
    v += .011*np.cos(27*u+3*v)+.004*np.sin(63*u-5*v)
    # Let the clasp cast a broken V, using one long shadow and two small
    # glints on the opposite slope. Retain the dark top and bottom seams.
    belt = panel("belt")
    shade, light, fleck = belt.transpose(2, 0, 1).astype(np.float32)/255.
    shade *= .43+.57*ramp(.25, .04, v)
    shade += .53*sweep(u, v, (.107, .072), (.498, .762), .047, .035, .68)
    shade += .6*sweep(u, v, (.495, .749), (.856, .144), .053, -.048)
    shade += .23*stroke(u, v, .921, .461, .826, .768, .032, .042)
    light *= .14
    light += .42*sweep(u, v, (.04, .759), (.183, .074), .089, .031)
    light += .29*stroke(u, v, .133, .77, .269, .297, .039, .031)
    light += .53*sweep(u, v, (.663, .51), (.93, .147), .066, -.019, .59)
    light += .27*bell(u-.13*v, .74, .13)*bell(v, .47, .34)
    light += .42*stroke(u, v, .647, .591, .916, .26, .027, .014)
    light += .32*sweep(u, v, (.433, .749), (.172, .306), .037, -.012)
    light += .24*bell(v, .65, .21)*bell(u, .285, .139)
    fleck *= .19
    fleck += .69*stroke(u, v, .754, .245, .792, .169, .015)
    fleck += .87*stroke(u, v, .088, .322, .163, .095, .016, .011)
    fleck += .68*stroke(u, v, .169, .189, .195, .126, .01)
    fleck += .93*stroke(u, v, .613, .51, .736, .237, .012, -.015)
    belt[:] = pack(np.stack((shade, light, fleck), axis=2))

    # This narrow lap partly occludes the front wrap, just above the chain.
    yoke = panel("yoke")
    shade, light, fleck = yoke.transpose(2, 0, 1).astype(np.float32)/255.
    shade += .43*sweep(u, v, (.03, .096), (.737, .379), .187, .048)
    light *= .38
    light += .39*sweep(u, v, (.911, .07), (.604, .925), .048, .029)
    light += .53*sweep(u, v, (.108, .688), (.361, .942), .076, -.051)
    fleck *= .44
    fleck += .72*stroke(u, v, .17, .78, .25, .839, .028)
    yoke[:] = pack(np.stack((shade, light, fleck), axis=2))

    # Keep a dark resting area below the chain. The broad return follows
    # the diagonal cut on the right, the short strokes catch the left seam.
    wrap = panel("wrap")
    shade, light, fleck = wrap.transpose(2, 0, 1).astype(np.float32)/255.
    shade *= 1.-.64*ramp(.33, .47, v)
    shade += .45*sweep(u, v, (.53, .289), (.179, .962), .043, -.029)
    shade += .29*sweep(u, v, (.414, .182), (.97, .523), .105, .027)
    shade += .39*stroke(u, v, .731, .968, .894, .558, .018, .022)
    light *= .2
    light += .39*bell(v, .77, .22)*bell(u, .893, .178)
    light += .39*stroke(u, v, .65, .76, .94, .422, .061, .022)
    light += .275*stroke(u, v, .276, .738, .717, .594, .134, .02)
    light += .55*sweep(u, v, (.627, 1.07), (.944, .506), .093, -.025, .57)
    light += .56*sweep(u, v, (.318, .352), (.226, .964), .062, -.047)
    light += .39*stroke(u, v, .166, .905, .265, .76, .025, .01)
    light += .4*stroke(u, v, .77, .855, .916, .584, .034, .043)
    light += .38*sweep(u, v, (.282, .874), (.519, .956), .071, -.049)
    fleck *= .14
    fleck += .84*stroke(u, v, .846, .695, .884, .623, .011, -.005)
    fleck += .66*stroke(u, v, .884, .594, .898, .566, .01)
    fleck += .71*stroke(u, v, .691, .927, .851, .733, .012, -.021)
    fleck += .79*stroke(u, v, .714, .872, .744, .884, .012)
    fleck += .69*stroke(u, v, .736, .828, .747, .808, .012)
    fleck += .84*stroke(u, v, .471, .846, .403, .911, .01)
    fleck += .79*stroke(u, v, .445, .909, .466, .899, .008)
    fleck += .65*stroke(u, v, .345, .459, .303, .702, .011, -.009)
    fleck += .91*stroke(u, v, .308, .709, .338, .819, .01)
    fleck += .54*stroke(u, v, .311, .793, .302, .814, .009)
    fleck += .82*stroke(u, v, .651, .921, .767, .844, .009, -.012)
    fleck += .62*stroke(u, v, .708, .86, .783, .815, .008)
    wrap[:] = pack(np.stack((shade, light, fleck), axis=2))


def build():
    preset = read_json(GEMINI / (PREVIOUS+".lookdev_preset.json"))
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    # The trim sheet is shared with the back ribbons in 25R. Only rebind
    # the two navy panels so that the ribbons keep the original texture.
    for source, name, paint in (("bell", "BrushSleeves", sleeves), ("outfit", "BrushWaist", waist)):
        panel, = (m for m in scene["materials"] if m["sourceId"] == source and m["sourceName"].endswith("_Navy"))
        asset = panel["materialAsset"]
        mat = read_json(ROOT / "Asset" / asset["uri"].removeprefix("asset://"))
        masks = mat["resources"]
        with Image.open(ROOT / "Asset" / masks["customTexture0"].removeprefix("asset://")) as image:
            atlas = np.array(image)
        paint(atlas)
        texture = name+"_Folds.png"
        Image.fromarray(atlas).save(TOON / "Textures" / texture)
        masks["customTexture0"] = fabric.URI+"Textures/"+texture
        write_json(fabric.MATERIALS / (name+".material"), mat)
        asset["uri"] = fabric.URI+"Materials/"+name+".material"

    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), read_json(SCENES / (PREVIOUS+".mcrig.json")))
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25S / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
