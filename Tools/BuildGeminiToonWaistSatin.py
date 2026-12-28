"""Stage 25V. Soften the navy satin gathered into the three waist settings."""

import numpy as np
from PIL import Image

import BuildGeminiToonFabric as fabric
from BuildGeminiToonBrush import pack, sweep
from BuildGeminiToonIvory import NAME as PREVIOUS
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, read_json, write_json
from BuildGeminiToonShape import bell, ramp


NAME = "GeminiToonFit_25V"
MATERIAL = "WaistSatin"


def pull(u, v, start, end, lift, width):
    """A tapered tension fold, with the satin return just above the valley."""
    t = np.clip((u-start[0])/(end[0]-start[0]), 0., 1.)
    span = 4.*t*(1.-t)
    offset = v-start[1]-(end[1]-start[1])*t-lift*span
    radius = width*(.29+.71*span)
    dark = bell(offset, 0., .49*radius)
    light = bell(offset, -radius, radius)
    return span*dark, span*light


def grain(u, v):
    """Short weft dashes grouped along the bowed grain of the cloth."""
    along = v+.066*np.sin(6.23*u+.61)+.21*(u-.5)**2+.026*np.cos(17*u+5*v)
    thread = np.sin(261*along+1.9*np.sin(12*u+24*v))
    thread += .48*np.sin(372*along+4.*np.cos(18*u-8*v))
    interrupted = .47+.24*np.sin(51*u-23*v)+.21*np.cos(34*u+49*v)
    return .125*thread*interrupted


def belt(u, v):
    # On the closed belt u is the projected width. v runs from the
    # pale piping to the lap. The side settings sit at u=.10 and .90.
    cloth = ramp(.04, .17, v)*ramp(1.06, .98, v)
    u = u+.007*np.sin(8*u+16*v)*cloth
    v = v+(.019*np.sin(18*u+5*v)+.006*np.cos(58*u-13*v))*cloth
    shade = .515*ramp(.233, .035, v)+.17*ramp(.809, 1., v)
    shade += .265*bell(v, .739, .31)*bell(u, .503, .31)
    shade += .46*bell(v, .44, .206)*bell(u, .496, .105)
    # Small cool contact patches keep the stone settings seated in the cloth.
    anchors = bell(u, .099, .068)+bell(u, .897, .065)
    shade += .392*anchors*bell(v, .887, .119)
    # Keep the satin broad and quiet between the two asymmetric fans.
    sheen = .22*bell(u+.115*v, .201, .113)+.25*bell(u-.128*v, .804, .156)
    for start, end, lift, width, depth, light in (
            ((.091, .88), (.418, .436), -.069, .09, .39, .327),
            ((.073, .73), (.305, .209), .046, .129, .31, .31),
            ((.102, .93), (.433, .894), .027, .087, .29, .32),
            ((.923, .865), (.539, .786), -.018, .117, .357, .307),
            ((.916, .851), (.778, .281), -.026, .109, .242, .205),
            ((.914, .86), (.709, .94), -.022, .067, .235, .25),
            ((.456, .615), (.241, .144), -.012, .087, .363, .215),
            ((.507, .618), (.792, .143), .001, .098, .395, .209)):
        dark, bright = pull(u, v, start, end, lift, width)
        shade += depth*dark
        sheen += light*bright

    shade += .34*sweep(u, v, (.074, .881), (.314, .418), .020, .048)
    shade += .314*sweep(u, v, (.921, .894), (.746, .537), .024, .018)
    shade += .293*sweep(u, v, (.864, .827), (.618, .715), .028, .019)
    shade += .29*sweep(u, v, (.581, .267), (.49, .636), .035, .028)
    shade += .249*sweep(u, v, (.287, .242), (.47, .474), .026, -.023)
    shade += .28*sweep(u, v, (.476, .621), (.32, .572), .029, -.003)
    shade += .169*sweep(u, v, (.534, .494), (.749, .187), .029, .026)
    sheen += .179*sweep(u, v, (.156, .518), (.295, .292), .042, -.013)
    sheen += .193*sweep(u, v, (.895, .763), (.774, .431), .029, .031)
    sheen += .20*sweep(u, v, (.813, .727), (.567, .603), .033, .017)
    sheen += .187*sweep(u, v, (.516, .965), (.28, .842), .039, -.014)
    sheen += .171*sweep(u, v, (.737, .221), (.805, .476), .039, .018)
    sheen += .213*sweep(u, v, (.842, .275), (.654, .481), .041, -.01)
    sheen += .227*sweep(u, v, (.348, .263), (.209, .118), .048, -.013)
    sheen += .176*sweep(u, v, (.09, .849), (.32, .724), .047, .004)
    silk = .21*sweep(u, v, (.094, .651), (.169, .342), .016, -.017)
    silk += .116*sweep(u, v, (.153, .464), (.182, .362), .008, -.002)
    silk += .12*sweep(u, v, (.844, .752), (.739, .695), .012, -.011)
    silk += .169*sweep(u, v, (.831, .621), (.769, .346), .014, .002)
    silk += .12*sweep(u, v, (.821, .457), (.799, .307), .007, .007)
    silk += .12*sweep(u, v, (.548, .422), (.613, .271), .011, .007)
    # The projected sides compress around the seam. Split the reflection
    # into a soft roll and a slim tuck below each side fastening.
    shade += .33*bell(u, .94+.04*v, .042)*bell(v, .66, .41)
    shade += .30*bell(u, .10-.072*v, .037)*bell(v, .48, .36)
    shade += .19*bell(u, .50, .35)*bell(v, .85-.15*u, .164)
    sheen += .235*bell(u, .912+.041*v, .051)*bell(v, .36, .295)
    sheen += .264*bell(u, .103-.062*v, .062)*bell(v, .259, .275)
    sheen += .186*sweep(u, v, (.97, .316), (.856, .746), .026, -.023)
    sheen += .267*sweep(u, v, (.049, .134), (.197, .443), .044, -.027)
    sheen += .183*sweep(u, v, (.826, .85), (.704, .932), .032, .009)
    silk += .127*sweep(u, v, (.892, .517), (.93, .245), .007, -.005)
    silk += .119*sweep(u, v, (.182, .241), (.283, .295), .013, -.008)
    sheen += .265*bell(u, .958-.047*v, .071)*bell(v, .626, .242)
    sheen += .20*sweep(u, v, (.964, .665), (.986, .247), .014, .004)
    sheen += .18*bell(u, .04+.068*v, .079)*bell(v, .759, .24)
    silk += .23*sweep(u, v, (.139, .738), (.249, .579), .014, .012)
    silk += .174*sweep(u, v, (.182, .627), (.238, .55), .01, -.002)
    silk += .167*sweep(u, v, (.785, .311), (.73, .185), .011, .003)
    silk += .128*sweep(u, v, (.77, .38), (.744, .286), .007, -.004)
    silk += .181*sweep(u, v, (.767, .695), (.628, .646), .017, .004)
    silk += .179*sweep(u, v, (.909, .652), (.949, .41), .012, .006)
    silk += .11*sweep(u, v, (.945, .529), (.962, .433), .01, -.002)
    silk += .139*sweep(u, v, (.273, .781), (.143, .875), .008, .004)
    # The closed sides are strongly foreshortened in the projected UV.
    # A narrow bias fold here wraps out from the side fastenings.
    side = ramp(1., .961, u)
    shade += side*.279*sweep(u, v, (.897, .911), (.989, .681), .023, -.006)
    shade += .22*sweep(u, v, (.095, .864), (.012, .506), .022, -.025)
    sheen += side*.235*sweep(u, v, (.912, .85), (.989, .52), .02, .002)
    sheen += side*.19*sweep(u, v, (.925, .832), (.991, .711), .012, .003)
    sheen += .27*sweep(u, v, (.127, .851), (.025, .371), .027, -.024)
    silk += side*.066*sweep(u, v, (.937, .777), (.974, .61), .005, .003)
    weft = grain(u, v)
    shade += .066*weft*cloth
    sheen *= 1.-.24*weft
    silk += .042*np.maximum(-weft, 0.)*ramp(.174, .569, sheen)
    return shade, sheen*cloth, silk*cloth


def lap(u, v):
    # The lap rolls back under the belt. Break the straight V below
    # the centre stone with a deeper tuck on the chain side.
    shade = .315*ramp(.43, .05, v)+.22*ramp(.72, 1., v)
    shade += .211*bell(v-.106*np.sin(10*u), .267, .2)
    shade += .352*(bell(u, .164, .061)+bell(u, .84, .06))*ramp(.49, .025, v)
    sheen = .31*bell(v-.225*np.sin(5*u+1), .654, .371)
    for start, end, lift, width, light in (
            ((.126, -.19), (.47, .93), .187, .278, .27),
            ((.862, .036), (.636, .83), -.08, .326, .37),
            ((.298, .153), (.583, .61), .114, .212, .109)):
        dark, bright = pull(u, v, start, end, lift, width)
        shade += .37*dark
        sheen += light*bright
    silk = .145*sweep(u, v, (.15, .32), (.257, .767), .021, -.018)
    silk += .13*sweep(u, v, (.827, .37), (.702, .774), .019, -.017)
    shade += .27*sweep(u, v, (.098, .145), (.34, .735), .034, -.037)
    shade += .31*sweep(u, v, (.962, .561), (.753, .196), .054, .047)
    sheen += .224*sweep(u, v, (.928, .377), (.702, .654), .066, .041)
    sheen += .276*sweep(u, v, (.291, .718), (.594, .83), .077, -.023)
    silk += .156*sweep(u, v, (.691, .669), (.801, .369), .018, .016)
    silk += .125*sweep(u, v, (.296, .693), (.403, .82), .019, -.007)
    sheen += .192*sweep(u, v, (.117, .303), (.19, .818), .032, -.024)
    return shade+.045*grain(u, v*.55), sheen, silk


def reflection(u, v, name):
    # The weft catches cool light on the left and a softer lilac on the right.
    sides = bell(u, .152, .133)+bell(u, .856, .151)
    violet = .125+.55*ramp(.37, .817, u+.064*v)
    if name == "belt":
        pool = .104+.456*sides+.29*bell(u, .63, .17)*bell(v, .75, .25)
        edge = .384*bell(u+.108*v, .178, .084)*bell(v, .38, .35)
        edge += .32*bell(u-.105*v, .785, .082)*bell(v, .575, .35)
        edge += .36*sweep(u, v, (.18, .149), (.31, .163), .042, -.012)
        edge += .39*sweep(u, v, (.951, .744), (.911, .174), .024, .013)
    else:
        pool = .125+.31*sides
        edge = .24*sides*bell(v, .55, .45)
    # Soft colour in the valleys. Keep the grazing catch off the broad
    # planes and concentrate it on the bowed weft at each side.
    return pool, violet, .315*edge


def paint(path, *, reflection_map):
    with Image.open(path) as image:
        sheet = np.array(image)
    n = sheet.shape[0]//4
    pad = fabric.PAD*n/fabric.TILE
    v, u = (np.indices((n, n))+.5-pad)/(n-2*pad)
    # The same draw also includes the dark wrap. Preserve all other
    # tiles and the dye selector in the fourth channel byte for byte.
    for name, painter in (("belt", belt), ("yoke", lap)):
        row, col = divmod(fabric.TILES.index(name), 4)
        if reflection_map:
            marks = reflection(u, v, name)
        else:
            valley, ridge, fleck = painter(u, v)
            # Place the ground in the existing indigo shadow ramp and
            # soften the specular response away from the tension folds.
            depth = .409+.151*valley+.219*ramp(.22, .592, valley)
            marks = depth, 1.047*ridge, .85*fleck
        sheet[row*n:(row+1)*n, col*n:(col+1)*n, :3] = pack(np.stack(marks, axis=-1))
    return sheet


def build():
    preset = read_json(GEMINI / (PREVIOUS+".lookdev_preset.json"))
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    panel, = (m for m in scene["materials"]
              if m["sourceId"] == "outfit" and m["sourceName"] == "GeminiToonDress_Navy")
    asset = panel["materialAsset"]
    mat = read_json(ROOT / "Asset" / asset["uri"].removeprefix("asset://"))
    resources = mat["resources"]
    for slot, kind in (("customTexture0", "Folds"), ("customTexture1", "Reflection")):
        source = ROOT / "Asset" / resources[slot].removeprefix("asset://")
        texture = MATERIAL+"_"+kind+".png"
        Image.fromarray(paint(source, reflection_map=kind == "Reflection")).save(TOON / "Textures" / texture)
        resources[slot] = fabric.URI+"Textures/"+texture
    write_json(fabric.MATERIALS / (MATERIAL+".material"), mat)
    asset["uri"] = fabric.URI+"Materials/"+MATERIAL+".material"

    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), read_json(SCENES / (PREVIOUS+".mcrig.json")))
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25V / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
