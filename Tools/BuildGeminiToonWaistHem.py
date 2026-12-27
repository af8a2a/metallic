"""Stage 25W. Drape the pointed waist lap and turn its two-colour hem.

All measurements are in bind-pose millimetres. Only replace the three
panels below the belt. The skirt and waist chain keep their original fit.
"""

from math import pi

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

import BuildGeminiToonBodice as bodice
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonRibbon as ribbon
import BuildGeminiToonWaistSatin as satin
from BuildGeminiToonBrush import pack, sweep
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, SOURCE, TOON, read_json, write_json, xyz
from BuildGeminiToonShape import bell, ramp


NAME = "GeminiToonFit_25W"
HEM = "GeminiToonWaistHem"
# 25D pattern numbers. The belt itself is Navy 5 and remains in the base.
CUTS = {"Navy": (23,), "Violet": (17,), "Ivory": (23,)}
# The old lap stopped at step 27 of the 144-point ring. Both side
# trains start at step 30. Keep the old fold coordinates between them.
SIDE = 30
SPAN = SIDE/27
WIDTH, HEIGHT, PAD = 512, 128, 8
FACE_HEIGHT = 96


def folds(s, t):
    """Pull the side folds towards the fastenings, fading into the top seam."""
    depth = 1.7*bell(s, -.11+.15*t, .275)*np.sin(pi*t)
    for start, end, width, lift in (
            (-.73, -.815, .064, 2.01),
            (-.65, -.40, .098, 3.45),
            (-.59, -.14, .078, 2.22),
            (.62, .205, .126, 3.71),
            (.67, .476, .059, 2.50),
            (.73, .816, .081, 2.25)):
        d = (s-start-(end-start)*(t+.28*t*(1.-t)))/width
        depth += 1.56*lift*(bell(d, 0., 1.)-.38*bell(d, 1.29, .73))
    return depth*ramp(0., .75, t)


def chart(u, v):
    # An eight-pixel gutter on the 512 x 128 lap. Leave room below
    # the face for the darker, inward-facing return.
    return np.column_stack(((PAD+(WIDTH-2*PAD)*u.ravel())/WIDTH, (PAD+FACE_HEIGHT*v.ravel())/HEIGHT))


def paint(cut):
    """Carry the cloth ridges into the cel shading, even under frontal light."""
    y, x = np.indices((HEIGHT, WIDTH))+.5
    u, v = (x-PAD)/(WIDTH-2*PAD), (y-PAD)/FACE_HEIGHT
    s = (2.*u-1.)*SPAN
    t = v*np.interp(u, np.linspace(0., 1., len(cut)), cut)
    relief = folds(s, t)
    shade, sheen, fleck = satin.lap(u, v)
    # The broad roll and the narrow blue reflected light follow the mesh.
    lit = ramp(.4, 4.6, relief)
    tucked = ramp(.0, -1.7, relief)
    shade += .46*tucked-.095*lit
    sheen = .78*sheen+.415*lit
    shade += .20*sweep(u, v, (.36, .24), (.58, .51), .043, .023)
    sheen += .112*sweep(u, v, (.433, .79), (.554, .66), .032, .018)
    fleck += .121*sweep(u, v, (.309, .65), (.383, .931), .011, -.004)
    fleck += .096*sweep(u, v, (.785, .49), (.652, .92), .017, -.004)
    shade += .19*sweep(u, v, (.82, .106), (.536, .67), .038, -.031)
    sheen += .221*sweep(u, v, (.704, .475), (.557, .647), .035, -.019)
    sheen += .192*sweep(u, v, (.197, .122), (.302, .619), .028, -.007)
    fleck += .078*sweep(u, v, (.718, .583), (.619, .77), .009, -.005)
    fleck += .085*sweep(u, v, (.346, .718), (.43, .878), .011, .008)
    shade += .275*sweep(u, v, (.236, .276), (.481, .81), .036, .018)
    shade += .182*sweep(u, v, (.713, .558), (.595, .90), .029, -.012)
    sheen += .256*sweep(u, v, (.252, .303), (.433, .79), .035, .023)
    sheen += .232*sweep(u, v, (.89, .637), (.946, .822), .041, -.009)
    fleck += .138*sweep(u, v, (.274, .466), (.387, .715), .009, -.002)
    fleck += .082*sweep(u, v, (.637, .723), (.53, .846), .01, -.006)
    face = ramp(1.05, .982, v)
    depth = .409+.151*shade+.219*ramp(.22, .592, shade)
    masks = depth+.33*(1.-face), sheen*face, .85*fleck*face, np.ones_like(u)
    pool, violet, edge = satin.reflection(u, v, "yoke")
    bounce = pool+.115*tucked, violet, face*(edge+.094*lit)
    mat = read_json(fabric.MATERIALS / (satin.MATERIAL+".material"))
    for slot, name, channels in (("customTexture0", "Folds", masks),
                                 ("customTexture1", "Reflection", bounce)):
        texture = "WaistHem_"+name+".png"
        Image.fromarray(pack(np.stack(channels, axis=-1))).save(TOON / "Textures" / texture)
        mat["resources"][slot] = fabric.URI+"Textures/"+texture
    write_json(fabric.MATERIALS / "WaistHem.material", mat)


def pattern(old):
    g = ribbon.Ribbon()
    g.label = HEM
    # Use the actual fitted belt ring, including the quantised centre tip.
    pins = old["Navy"][5][0][-144:][np.arange(-SIDE, SIDE+1)]
    u = np.linspace(0., 1., 2*len(pins)-1)
    s = (2.*u-1.)*SPAN
    top = np.empty((len(s), 3))
    top[::2] = pins
    top[1::2] = .5*(pins[:-1]+pins[1:])
    angle = s*(27*pi/72)
    axis = xyz(np.sin(angle), 0., np.cos(angle))
    # The highest point is just inside each star. Let the centre hang
    # slightly to the left, with a longer shallow scallop on the right.
    edge = CubicSpline(
        [-SPAN, -1., -.851, -.74, -.66, -.534, -.418, -.301, -.184, -.076, -.019, .065,
         .142, .231, .352, .487, .58, .673, .748, .823, 1., SPAN],
        [994., 997., 1007., 1011., 1017., 1019., 1011., 1004., 996., 985., 980., 986.,
         991., 997., 1008., 1018., 1019., 1014., 1013., 1007., 996., 991.],
        bc_type="natural")(s)
    drop = top[:, 1]-edge
    # The violet tape and ivory cord are cut in millimetres along the fall.
    tape = 3.32+.49*np.cos(7.*s+.52)-.64*bell(s, -.57, .13)+.41*np.sin(25*s+.11)
    cord = 1.385+.235*np.sin(11.*s)
    cut = 1.-(tape+cord)/drop

    def drape(t):
        reach = t*drop+29*(1.-(1.-t)**4)+9*np.sin(pi*t)
        relief = folds(s, t)+1.96*ramp(.21, .84, t)
        # Ease out the flare before the side cut to keep a slim profile.
        relief -= 4.35*bell(abs(s), .91, .081)*t**1.6
        p = top+axis*(reach[:, None]*[.48, 0., .44]+relief[:, None])
        pick = 1.82*bell(s, -.541+.134*t, .079)-1.9*bell(s, -.60+.272*t, .051)
        pick += 2.27*bell(s, .507-.173*t, .089)-1.27*bell(s, .54-.132*t, .035)
        pick -= 1.97*bell(s, -.04+.13*t, .19)
        p[:, 1] += 4.*t*(1.-t)*pick-t*drop
        # Wrap the upper corners over the side trains and release the
        # lower edge just outside the pleated skirt.
        turn = ramp(.87, 1.146, abs(s))*t
        p[:, 0] += 3.85*np.sign(s)*turn
        p[:, 2] -= (115.-75.*t)*turn
        return p

    # Each interval of the sewn edge fans out to two intervals of cloth.
    # Keeping the upper edge unsplit prevents a T-junction with the skirt.
    v = np.array([.088, .18, .30, .43, .56, .68, .79, .89, .958, 1.])
    rows = np.stack([drape(level*cut) for level in v])
    k = np.arange(len(pins)-1)
    a = len(pins)+2*k
    fan = np.column_stack((k, a, a+1, k, a+1, k+1, k+1, a+1, a+2))
    ids = np.arange(rows.size//3).reshape(rows.shape[:2])+len(pins)
    upper, lower = ids[:-1, :-1], ids[1:, :-1]
    faces = np.stack((upper, lower, upper+1, upper+1, lower, lower+1), axis=-1)
    uv = np.vstack((chart(u[::2], np.zeros(len(pins))), chart(*np.meshgrid(u, v))))
    g.add("Navy", np.vstack((pins, rows.reshape(-1, 3))),
          np.vstack((fan.reshape(-1, 3), faces.reshape(-1, 3))), 2, uv=uv)

    # Press the violet tape, round the ivory piping and fold a narrow
    # navy facing back inside. All material joins share the same samples.
    border = drape(1.-cord/drop)
    ridge = drape(cut+.54*tape/drop)+.53*axis
    finish = drape(np.ones_like(s))
    welt = .48*border+.52*finish+.46*axis
    turn = finish-.65*axis+xyz(0., -.16, 0.)
    for color, strip in (("Violet", [rows[-1], ridge, border]),
                         ("Ivory", [border, welt, finish, turn])):
        g.panel(color, strip, 2)
        g.uvs[color][-1] = np.full((len(s)*len(strip), 2), .125)
    g.panel("Navy", [turn, finish-1.38*axis+xyz(0., .31, 0.),
                     finish-2.13*axis+xyz(0., 1.76, 0.)], 2)
    g.uvs["Navy"][-1] = chart(*np.meshgrid(u, [1.06, 1.10, 1.146]))
    return g, cut


def build():
    preset = read_json(GEMINI / (satin.NAME+".lookdev_preset.json"))
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    rig = read_json(SCENES / (satin.NAME+".mcrig.json"))
    original = dress.pattern().groups
    payload = bytearray()
    layer, = (s for s in scene["sources"] if s["id"] == "outfit")
    retained = bodice.cut_view(SCENES / layer["path"], original, CUTS, payload)
    layer["path"] = SOURCE+HEM+"Base.gltf"
    garment, cut = pattern(original)
    paint(cut)
    hem = ribbon.garment_view(scene, rig, payload, retained["asset"]["copyright"], garment,
                              "waistHem", {"Navy": "WaistHem", "Violet": "FabricViolet", "Ivory": "VeilUnderlay"})
    (TOON / (HEM+".bin")).write_bytes(payload)
    for name, doc in ((HEM+"Base", retained), (HEM, hem)):
        doc["buffers"].append({"uri": HEM+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonWaistHem.py"
        write_json(TOON / (name+".gltf"), doc)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25W / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
