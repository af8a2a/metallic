"""Stage 25H. Fan pleats and a gathered diagonal edge on the 25G skirt.

The new overskirt shares the waistband of the fitted ivory dress. Positions
are in millimetres until the glTF writer packs the draw and its native skin.
"""

from math import pi

import numpy as np
from PIL import Image

import BuildGeminiToonCouture as couture
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonRibbon as ribbon
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, blend, read_json, write_json, xyz
from BuildGeminiToonShape import ramp


NAME = "GeminiToonFit_25H"
PLEATS = "GeminiToonPleats"
MARKS = "Pleats_Folds.png"
PANEL = np.array([3, 2])*fabric.TILE

# Columns of the fitted 144-interval waistband. Widen the central fall
# under the chain and crowd the returns as the cloth turns over the hip.
START, END, STEPS = 64, 110, 4
DARTS = [64., 68., 72., 76., 79., 81.5, 86.6, 90.8, 93.2, 97.6, 100., 104.6, 107., 110.]
REACH = [3.42, 4.10, 4.74, 4.70, 4.38, 4.15, 4.01, 3.55, 3.18, 2.85, 2.87, 3.02, 3.14, 3.17]


def fold(u, t):
    """Pattern space for both the bias cuts and their painted shadows."""
    x = u*(END-START)+START
    sweep = np.interp(x, DARTS, [0., .6, .2, -.75, -1.5, -2.1, -1., 1.64, 1.3, 1.8, 1.45, .28, .26, 0.])
    x = x+sweep*(1.-t)+.33*np.sin(pi*t)*np.sin(7*pi*u)
    phase = np.interp(x, DARTS, np.arange(len(DARTS)))
    return phase % 1., np.interp(x, DARTS, REACH)


def gather(u, v):
    cycle = 26*u+.31*np.sin(10*pi*u)+.075*np.sin(28*pi*u)
    return (cycle+.12*v*np.sin(7*pi*u)) % 1.


def surface(grid, x, y):
    """Sample successive rows of the original pattern in cloth coordinates."""
    i, k = y.astype(int), x.astype(int)
    s, t = (x-k)[..., None], (y-i)[..., None]
    return blend(blend(grid[i, k], grid[i, k+1], s),
                 blend(grid[i+1, k], grid[i+1, k+1], s), t)


def uv(u, v):
    texel = fabric.PAD+(PANEL-2*fabric.PAD)*np.column_stack((u.ravel(), v.ravel()))
    return (texel+[0, 2*fabric.TILE])/(4*fabric.TILE)


def pattern(old):
    g = ribbon.Ribbon()
    g.label = PLEATS
    p, _, j, w, _ = old["Ivory"][15]
    base = p.reshape(6, 145, 3)
    weights = w.reshape(6, 145, 4)
    columns = (END-START)*STEPS+1
    x = np.linspace(START, END, columns)
    across = (x-START)/(END-START)
    u, t = np.meshgrid(across, np.linspace(0., 1., 17))
    phase, reach = fold(u, t)
    row = 1.+t*(reach-1.)
    a = pi*(x-72.)/72.
    axis = xyz(np.sin(a), 0., np.cos(a))
    # A long lit slope, a short fold-back and a narrow recessed edge.
    ridge = np.interp(phase, [0., .09, .19, .64, .77, .85, 1.],
                     [.04, 0., .33, .67, 1., .34, .04])
    spread = ramp(77., 86., x)*(1.-ramp(101., 111., x))
    fullness = .40+.60*ramp(73., 82., x)
    depth = 4.+4.*t + (4.+7.5*spread)*(.18+.82*t)*ridge*fullness
    # Widen the middle pleat as it falls away from the star mount.
    flare = ramp(84., 87., x)*(1.-ramp(93., 96., x))
    depth += 6.2*t**1.3*flare*ridge
    turn = ramp(94., 104., x)
    depth = blend(depth, 4.+3.6*t+2.*t*ridge, turn)
    shell = surface(base, x, row)+depth[..., None]*axis
    shell[:, :, 1] += t**1.7*(2.8*(1.-ridge)+1.9*np.cos(15*pi*u)-4.2*flare*ridge)
    skin = surface(weights, x, row)

    # Fan each original waist edge into four smaller intervals. The
    # original waist edges and their skin influences stay identical to 25G.
    top = np.arange(START, END+1)
    boundary = len(top) + np.arange(columns)
    left = np.repeat(np.arange(len(top)-1), STEPS)
    apex = left + (np.arange(columns-1) % STEPS >= STEPS//2)
    fan = np.column_stack((apex, boundary[:-1], boundary[1:]))
    corners = np.column_stack((top[:-1]-START, boundary[STEPS//2::STEPS], top[1:]-START))
    binding = (np.vstack((j[top], np.tile(j[START], (columns, 1)))), np.vstack((w[top], skin[0])))
    chart = uv(np.r_[across[::STEPS], across], np.r_[np.zeros(len(top)), np.full(columns, .14)])
    g.add("Ivory", np.vstack((p[top], shell[0])), np.vstack((fan, corners)), binding, uv=chart)

    def sew(rows, sw, marks):
        sw = sw.reshape(-1, 4)
        g.panel("Ivory", rows, (np.tile(j[START], (len(sw), 1)), sw))
        g.uvs["Ivory"][-1] = marks

    sew(shell, skin, uv(u, .14+.56*t))
    # The short gathered valance starts on the diagonal edge. Give
    # the pleats their own rhythm and turn the underside back inward.
    u, v = np.meshgrid(across, [0., .10, .22, .39, .68, .87, 1.])
    wave = gather(u, v)
    ruffle = np.interp(wave, [0., .16, .26, .65, .78, .94, 1.], [.15, 0., .59, 1., .91, .29, .15])
    step = np.interp(v, [0., .10, .22, .68, 1.], [0., 2., 1.8, 7., 9.])
    step += v*(8.5*ruffle-2.+1.5*np.sin(16*pi*u))
    # On the far hip the flounce turns down. Keep the exposed return
    # close to the underlayer instead of projecting its ends sideways.
    step = blend(step, 3.5*v+2.6*v*ruffle, turn)
    edge = shell[-1]+(step*fullness)[..., None]*axis
    lift = np.interp(wave, [0., .19, .40, .73, .93, 1.], [2., 4., 0., -2., 2., 2.])
    edge[:, :, 1] -= v*(17.5-lift*(1.-.63*turn)+2.8*np.sin(9*pi*u))
    k = x.astype(int)
    hem_skin = blend(weights[5, k], weights[5, k+1], (x-k)[:, None])
    lower = blend(skin[-1], hem_skin, (.48*v)[..., None])
    sew(edge, lower, uv(u, .70+.28*v))
    lip = edge[-1]-1.25*axis+xyz(0., -.38, 0.)
    sew(np.stack((edge[-1], lip)), np.stack((lower[-1], lower[-1])), uv(u[:2], .98+.15*v[:2]))
    return g


def fold_mask():
    """ToonFabric channels for crease, broad reflection and thread glint."""
    u, v = (np.indices(PANEL[::-1])[::-1]+.5-fabric.PAD)/(PANEL[:, None, None]-2*fabric.PAD)
    t = np.clip((v-.14)/.56, 0., 1.)
    phase, _ = fold(u, t)
    # Alternate the width and depth of the shadow on the short returns.
    x = u*(END-START)+START
    length = .74+.26*np.sin(9*pi*u+.8)
    length *= 1.-.72*ramp(85., 86., x)*(1.-ramp(88., 89., x))*ramp(.14, .64, t)
    notch = np.minimum(phase, 1.-phase)
    valley = .60*(1.-ramp(.014, .056, notch))*length
    valley += .57*(1.-ramp(.03, .33-.26*t, phase))*length
    valley += .24*ramp(.84, .97, phase)+.45*(1.-ramp(.15, .36, v))
    # Shadow of the yoke and the small darts pinched into the waistband.
    root = .23+.057*np.cos((x-85.)*.26)
    valley += .27*(1.-ramp(root-.085, root, v))
    # The side fold is exposed between the yoke and the rear train.
    side = ramp(93., 98., x)*(1.-ramp(.11, .29, v))
    valley += side*(.08-.39*ramp(.18, .64, phase)*(1.-ramp(.70, .90, phase)))
    valley += .29*(1.-ramp(.01, .075, abs(phase-.69+.4*t)))*(1.-ramp(.05, .56, t))
    # A sharp triangular underfold behind the crystal and two short
    # creases where the wider panels are sewn into the flounce.
    dart = ramp(86., 89., x)*(1.-ramp(94., 96., x))
    valley += .68*dart*ramp(.71+.10*t, .74+.10*t, phase)*ramp(.12, .52, v)
    pinch = .13*ramp(.68, .70, v)+.43*ramp(.51, .67, v)
    valley += pinch*(1.-ramp(.18, .26, abs(phase-.58+.35*(1.-t))+.58*(1.-t)))
    valley += .27*ramp(.67, .70, v)
    # Short edge creases tighten at the seam. Displace their tips along
    # the grain so the broken rhythm is independent of the main folds.
    wave = gather(u, 0.)
    weight = .5+.5*np.cos(21*pi*u+.45)
    slit = abs(wave-.15-(1.-2.5*weight)*(.70-v))+.27*(.70-v)
    valley += .69*(1.-ramp(.021, .071, slit))*ramp(.66-.17*weight, .69, v)
    ridge = .53*ramp(.17, .29, phase)*(1.-ramp(.71, .79, phase))*ramp(.19, .45, v)
    glint = .53*ramp(.55, .72, phase)*(1.-ramp(.73, .78, phase))*ramp(.1, .88, t)
    ridge *= 1.-ramp(.57, .70, v)
    glint *= 1.-ramp(.56, .64, v)
    r = np.clip((v-.70)/.28, 0., 1.)
    wave = gather(u, r)
    rim = .71*(1.-ramp(.009, .035, abs(r-.09)))
    shade = .79*(1.-ramp(.10, .25-.09*r, wave))+.51*ramp(.74, .85, wave)
    shade += .36*(1.-ramp(.24, .42, r))+rim
    tuck = abs(wave-.53+(.34-.56*weight)*r)+.07*r
    shade += (.26+.66*weight)*(1.-ramp(.011, .075, tuck))*(1.-ramp(.13, .69, r))
    shade += .46*ramp(.90, .99, r)
    red = np.where(r > 0, shade, valley)
    green = np.where(r > 0, .64*ramp(.23, .46, wave)*(1.-ramp(.62, .77, wave))*ramp(.19, .42, r), ridge)
    blue = np.where(r > 0, .61*ramp(.51, .81, wave)*ramp(.54, .81, r), glint)
    return np.rint(255*np.clip(np.stack((red, green, blue), axis=-1), 0., 1.)).astype(np.uint8)


def atlas():
    # 25G removed the plain flounce. The lower left 3x2 tiles are now
    # free on the ivory draw. The last column still holds the underskirt.
    sheet = fabric.fold_masks()
    tile, pad = fabric.TILE, fabric.PAD
    sheet[2*tile:, :3*tile] = fold_mask()
    under = sheet[2*tile:3*tile, 3*tile:]
    v, u = (np.indices((tile, tile))+.5-pad)/(tile-2*pad)
    x = 144.*u
    a = (x-START)/(END-START)
    _, reach = fold(a, 1.)
    # The gathered edge casts a broken lavender shadow on the lower tier.
    below = 5.*v-reach-.77+.095*np.cos(2*pi*gather(a, 1.))
    shadow = ramp(72., 77., x)*(1.-ramp(109., 112., x))*(1.-ramp(.06, .43, below))
    under[:, :, 0] = np.maximum(under[:, :, 0], np.rint(shadow*255))
    under[:, :, 1:] = np.rint(under[:, :, 1:]*(1.-shadow[..., None]))
    return sheet


def build():
    preset = read_json(GEMINI / (couture.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (couture.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (couture.NAME+".mcrig.json"))
    credit = read_json(TOON / (couture.COUTURE+".gltf"))["asset"]["copyright"]
    cloth = pattern(dress.pattern().groups)
    payload = bytearray()
    doc = ribbon.garment_view(scene, rig, payload, credit, cloth, "pleats", {"Ivory": "PleatsIvory"})
    doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonPleats.py"
    doc["buffers"].append({"uri": PLEATS+".bin", "byteLength": len(payload)})
    (TOON / (PLEATS+".bin")).write_bytes(payload)
    write_json(TOON / (PLEATS+".gltf"), doc)

    Image.fromarray(atlas()).save(TOON / "Textures" / MARKS)
    mat = read_json(fabric.MATERIALS / "FabricIvory.material")
    mat["resources"]["customTexture0"] = fabric.URI+"Textures/"+MARKS
    write_json(fabric.MATERIALS / "PleatsUnderlay.material", mat)
    under, = (m for m in scene["materials"] if m["sourceName"] == "GeminiToonDress_Ivory")
    under["materialAsset"]["uri"] = fabric.URI+"Materials/PleatsUnderlay.material"
    mat["valueParameters"].update({
        "0": [.476, .386, .633, 1.], "10": [.89]*4, "11": [.876, .816, .881, 1.],
        "13": [.66]*4, "14": [.21]*4,
    })
    write_json(fabric.MATERIALS / "PleatsIvory.material", mat)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25H / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
