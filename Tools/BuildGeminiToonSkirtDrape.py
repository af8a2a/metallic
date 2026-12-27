"""Stage 25X. Cut the navy wrap on the bias and roll its lower edge.

Pattern coordinates are bind-pose millimetres. The belt, petticoat and
chains are the original 25W meshes. The wrap follows both skirt joints.
"""

from math import pi

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

import BuildGeminiToonBodice as bodice
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonRibbon as ribbon
import BuildGeminiToonWaistHem as waist
from BuildGeminiToonBrush import pack, sweep
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, SOURCE, TOON, blend, read_json, skin, unit, write_json, xyz
from BuildGeminiToonShape import bell, ramp
from BuildGeminiToonWaistSatin import grain


NAME = "GeminiToonFit_25X"
DRAPE = "GeminiToonSkirtDrape"
# Main cloth, dark lip, lilac inset and the intervening ivory stripe.
CUTS = {"Navy": (10, 11), "Iris": (3,), "Ivory": (16,)}
WIDTH, HEIGHT, PAD = 512, 256, 8
FACE_HEIGHT = 208
INSET = 37  # First shared stitch of the two dyes, counting from the long side.


def folds(s, v):
    """Broad falls on the long side. A shorter bias fold feeds the lifted corner."""
    depth = 3.9*bell(s, 19.5-3.4*v, 4.7)*np.sin(pi*v)
    for start, end, width, raise_mm in (
            (8.8, 5.9, 2.26, 4.9), (11.3, 9.6, 2.18, 2.6),
            (14.9, 16.6, 2.19, 6.7), (22.7, 19.8, 2.42, 6.4),
            (27.6, 25.6, 2.46, 5.6), (35.8, 29.4, 1.82, 6.3),
            (37.45, 34.8, 1.32, 4.9), (38.2, 38.9, 1.66, 5.1)):
        x = (s-blend(start, end, v+.24*v*(1.-v)))/width
        depth += raise_mm*(bell(x, 0., 1.)-.48*bell(x, 1.24, .83))
    return depth*ramp(.12, .92, v)


def curl(s):
    return .79*bell(s, 8.63, 3.32)+.35*bell(s, 25., 2.8)+bell(s, 39.6, 2.65)


def chart(s, v):
    return np.column_stack(((PAD+(WIDTH-2*PAD)*s.ravel()/40.)/WIDTH, (PAD+FACE_HEIGHT*v.ravel())/HEIGHT))


def paint():
    """Keep the indigo and lilac on one chart, following the lifted ridges."""
    y, x = np.indices((HEIGHT, WIDTH))+.5
    u, v = (x-PAD)/(WIDTH-2*PAD), (y-PAD)/FACE_HEIGHT
    s = 40.*u
    relief = folds(s, v)
    lit = ramp(1.2, 7.4, relief)
    tuck = ramp(.2, -2.8, relief)
    lift = curl(s)*ramp(.69, 1., v)
    shade = .442+.142*tuck+.232*ramp(.52, .19, v)-.109*lit+.042*grain(u, v)
    sheen = .11+.396*lit+.263*lift
    silk = .115*lift*bell(v, .954, .023)
    # Vary the length and angle of the reflected marks across the bias.
    shade += .18*sweep(u, v, (.231, .245), (.148, .912), .054, .015)
    shade += .16*sweep(u, v, (.33, .31), (.313, .97), .045, -.013)
    shade += .112*sweep(u, v, (.543, .318), (.387, .861), .039, -.03)
    shade += .15*sweep(u, v, (.93, .37), (.678, .97), .059, .031)
    sheen += .242*sweep(u, v, (.425, .194), (.389, .853), .033, -.023)
    sheen += .185*sweep(u, v, (.894, .452), (.587, .972), .041, .026)
    sheen += .15*sweep(u, v, (.67, .793), (.916, .49), .025, .027)
    sheen += .199*sweep(u, v, (.307, .57), (.37, .851), .02, -.008)
    silk += .155*sweep(u, v, (.813, .571), (.758, .68), .011, .012)
    silk += .18*sweep(u, v, (.235, .942), (.274, .856), .014, -.004)
    silk += .158*sweep(u, v, (.889, .885), (.959, .747), .011, .003)
    silk += .187*sweep(u, v, (.27, .562), (.283, .743), .009, -.004)
    silk += .163*sweep(u, v, (.651, .924), (.693, .88), .007, -.003)
    shade += .112*sweep(u, v, (.785, .253), (.529, .887), .037, -.017)
    # Short strokes break the two longer highlights along the fall.
    sheen += .166*sweep(u, v, (.558, .273), (.447, .935), .035, .008)
    sheen += .145*sweep(u, v, (.485, .69), (.625, .826), .042, .014)
    sheen += .216*sweep(u, v, (.683, .899), (.829, .622), .024, -.009)
    sheen += .185*sweep(u, v, (.912, .67), (.966, 1.06), .036, .015)
    silk += .135*sweep(u, v, (.381, .725), (.408, .638), .013, -.004)
    silk += .092*sweep(u, v, (.529, .769), (.621, .815), .009, -.008)
    silk += .154*sweep(u, v, (.693, .89), (.716, .85), .009, -.002)
    silk += .181*sweep(u, v, (.746, .819), (.798, .736), .013, .004)
    silk += .133*sweep(u, v, (.774, .808), (.789, .786), .007, -.001)
    # The last rows belong to the dark lip and its inward-facing return.
    outer = ramp(1.065, 1.005, v)
    masks = blend(.73, shade, outer), sheen*outer, 1.41*silk*outer, np.ones_like(s)
    pool = .12+.28*bell(u, .19, .23)+.23*tuck
    violet = .171+.523*ramp(.45, .907, u-.053*v)
    edge = .125*lit+.29*lift+.215*bell(s, 5., 3.)
    reflection = pool, violet, edge*outer

    mat = read_json(fabric.MATERIALS / "WaistHem.material")
    for slot, name, channels in (("customTexture0", "Folds", masks),
                                 ("customTexture1", "Reflection", reflection)):
        texture = "SkirtDrape_"+name+".png"
        Image.fromarray(pack(np.stack(channels, axis=-1))).save(TOON / "Textures" / texture)
        mat["resources"][slot] = fabric.URI+"Textures/"+texture
    write_json(fabric.MATERIALS / "SkirtDrape.material", mat)
    # Preserve the pale insert but let it catch the same light as the skirt.
    mat["valueParameters"].update({"11": [.321, .323, .798, 1.],
                                   "12": [.702, .624, 1., 1.], "10": [.61]*4})
    write_json(fabric.MATERIALS / "SkirtLilac.material", mat)


def sew(g, color, pins, steps, rows, binding, uv, top_uv):
    """Fan from each original waist interval to a finer skirt edge."""
    m, n = rows.shape[:2]
    k = len(pins)
    first = []
    for i in range(k-1):
        a = k+i*steps
        half = a+steps//2
        first.extend((i, j, j+1) for j in range(a, half))
        first.append((i, half, i+1))
        first.extend((i+1, j, j+1) for j in range(half, a+steps))
    a = k+np.arange((m-1)*n).reshape(m-1, n)[:, :-1]
    body = np.stack((a, a+n, a+1, a+1, a+n, a+n+1), axis=-1)
    vertices = np.vstack((pins, rows.reshape(-1, 3)))
    j, w = skin(k, (2, 1.), (68, 0.), (71, 0.))
    joints, weights = binding
    g.add(color, vertices, np.vstack((first, body.reshape(-1, 3))),
          (np.vstack((j, joints)), np.vstack((w, weights))), uv=np.vstack((top_uv, uv)))


def pattern(old):
    g = ribbon.Ribbon()
    g.label = DRAPE
    # s is the stitch number along the old 41-point cut. Undo the remap
    # from dress.angle_inset before sampling the fitted hem and its weights.
    index = np.arange(41)
    pins = old["Navy"][5][0][-144:][index-30]
    trim = old["Navy"][11]
    bottom = np.interp(index, [0, 24, 37, 40], [0, 24, 31.5, 40])
    waistline = CubicSpline(index, pins)
    rim = CubicSpline(bottom, trim[0][-41:], bc_type="natural")
    side_weights = trim[3][-41:, 1:3].T
    # Long loose fall into a softened point, then a shorter rising sweep.
    edge = CubicSpline(
        [0., 3.3, 5.7, 8.2, 10., 12., 14.1, 16.4, 19., 21.5, 23.7, 24.85,
         25.7, 27.5, 30.1, 31.9, 34.5, 36.7, 38.3, 39.42, 40.],
        [916., 905., 897., 893.9, 891.5, 884.1, 878., 874.3, 861., 852.4, 844.5, 840.2,
         840.5, 847.8, 857., 861., 878., 888., 893., 900., 908.],
        bc_type="natural")

    def binding(s, t):
        # As in the 47% skirt, the pelvis releases towards the two skirt
        # joints down the fall. The lining follows its last row exactly.
        sway = t.ravel()**1.6
        right, left = (np.interp(s.ravel(), bottom, w)*sway for w in side_weights)
        return skin(s.size, (2, 1.-right-left), (68, right), (71, left))

    def surface(s, t):
        a = (s-30.)*pi/72.
        axis = xyz(np.sin(a), 0., np.cos(a))
        top = waistline(s)
        p = blend(top, rim(s), t[..., None])
        turn = curl(s)
        relief = folds(s, t)+1.4*np.sin(pi*t)
        relief += (2.9+5.8*turn)*ramp(.62, 1., t)
        p += axis*relief[..., None]
        p[..., 1] = blend(top[..., 1], edge(s), t)
        p[..., 1] += (2.7*bell(s, 9.4, 2.3)-2.8*bell(s, 23.7, 4.))*np.sin(pi*t)
        p[..., 1] += 2.8*turn*ramp(.89, 1., t)
        p[..., 0] += 3.4*bell(s, 10.1, 2.34)*ramp(.53, 1., t)
        p[..., 0] -= 2.3*ramp(37.1, 40., s)*ramp(.83, 1., t)
        return p

    # Ease the inset into a curve as it widens from three waist intervals.
    # More samples across the short corner keep its density close to the navy.
    v = np.array([.074, .15, .23, .313, .4, .48, .55, .61, .668, .72, .77,
                  .82, .86, .9, .934, .962, .983, 1.])
    seam = INSET-5.27*ramp(.395, .985, v)+.543*bell(v, .545, .148)
    main_steps, inset_steps = 2, 6
    main = np.linspace(0., INSET, INSET*main_steps+1)
    inset = np.linspace(0., 1., (40-INSET)*inset_steps+1)[1:]
    s = np.stack([np.r_[np.interp(main, [0., 21., INSET], [0., 21., q]), blend(q, 40., inset)]
                  for q in seam])
    drop = waistline(s)[..., 1]-edge(s)
    stripe = 2.57+.35*np.sin(s*.661)+.54*bell(s, 20., 3.)
    lip = 4.47+.67*np.cos(.41*s)+1.29*curl(s)
    cut = 1.-(stripe+lip)/drop
    t = v[:, None]*cut
    cloth = surface(s, t)
    sections = (("Navy", slice(None, len(main)), slice(None, INSET+1), main_steps),
                ("Violet", slice(len(main)-1, None), slice(INSET, None), inset_steps))
    for color, sel, high, steps in sections:
        u = s[:, sel]
        sew(g, color, pins[high], steps, cloth[:, sel], binding(u, t[:, sel]),
            chart(u, np.broadcast_to(v[:, None], u.shape)), chart(index[high], np.zeros(len(pins[high]))))

    # Sew the light stripe across both dyes, then roll the blue lip under.
    # The turn is shallow at the point and deeper near the two tucked ends.
    q = s[-1]
    a = (q-30.)*pi/72.
    axis = xyz(np.sin(a), 0., np.cos(a))
    lift = curl(q)[:, None]
    tape = 1.-lip[-1]/drop[-1]
    mid = .5*(cut[-1]+tape)
    lower = surface(q, tape)
    band = [cloth[-1], surface(q, mid)+.39*axis, lower]
    g.panel("Ivory", band, binding(np.tile(q, (3, 1)), np.stack((cut[-1], mid, tape))))
    g.uvs["Ivory"][-1] = np.full((3*len(q), 2), .125)
    half = .5*(1.+tape)
    end = surface(q, np.ones_like(q))
    # Follow the local bias as it turns up the short side. Folding along
    # a radial direction would turn the facing through the lifted corner.
    tangent = unit(np.gradient(end, axis=0))
    inward = unit(np.cross(tangent, end-lower))
    up = np.cross(tangent, inward)
    roll = 1.15+1.13*lift
    border = [lower, surface(q, half)-(.42+.87*lift)*inward, end,
              end+roll*(.36*inward-.09*up), end+roll*(.85*inward+.34*up),
              end+roll*(1.18*inward+1.96*up)]
    grid = np.tile(q, (len(border), 1))
    g.panel("Navy", border, binding(grid, np.vstack((tape, half, np.ones_like(grid[2:])))))
    g.uvs["Navy"][-1] = chart(grid, np.broadcast_to(np.linspace(1.067, 1.137, len(grid))[:, None], grid.shape))
    return g


def build():
    preset = read_json(GEMINI / (waist.NAME+".lookdev_preset.json"))
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    rig = read_json(SCENES / (waist.NAME+".mcrig.json"))
    original = dress.pattern().groups
    payload = bytearray()
    layer, = (s for s in scene["sources"] if s["id"] == "outfit")
    retained = bodice.cut_view(SCENES / layer["path"], original, CUTS, payload)
    layer["path"] = SOURCE+DRAPE+"Base.gltf"
    garment = pattern(original)
    paint()
    wrap = ribbon.garment_view(scene, rig, payload, retained["asset"]["copyright"], garment,
                               "skirtDrape", {"Navy": "SkirtDrape", "Violet": "SkirtLilac", "Ivory": "VeilUnderlay"})
    (TOON / (DRAPE+".bin")).write_bytes(payload)
    for name, doc in ((DRAPE+"Base", retained), (DRAPE, wrap)):
        doc["buffers"].append({"uri": DRAPE+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonSkirtDrape.py"
        write_json(TOON / (name+".gltf"), doc)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25X / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
