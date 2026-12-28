"""Stage 25U. Paint lavender contact, thin edges and small facets on the ivory ruffles."""

from math import pi

import numpy as np
from PIL import Image

import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonFlounce as lace
import BuildGeminiToonPleats as pleats
from BuildGeminiToonBell import PAD
from BuildGeminiToonBrush import pack, sweep
from BuildGeminiToonIndigo import NAME as PREVIOUS
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, read_json, write_json
from BuildGeminiToonShape import bell, ramp


NAME = "GeminiToonFit_25U"
DEFINITION = "IvoryVeil.materialdef"


def veil(cast, thin, chip):
    """Linear RGB. Occlusion, warm return at the free edge, broken planes."""
    return pack(np.stack((cast, thin, chip), axis=-1))


def cuffs():
    # Each half wraps from the inside seam to the outer elbow, then the palm.
    # Rows 1 and 2 are the layered fold and its reverse. Leave the piping alone.
    size = 1280
    image = np.zeros((size, size, 3), dtype=np.uint8)
    y, x = (np.indices((size//4, size//2))+.5)/size
    u, v = (x-.25)/(.25-PAD), (y-PAD)/(.25-2*PAD)
    a = pi*u
    for side, sign in enumerate((1., -1.)):
        panel = image[:, side*size//2:(side+1)*size//2]
        wave = np.sin(6*a+.33*sign)+.48*np.sin(9*a-.53*sign)
        turn = np.cos(6*a+.4*sign+1.5*v)+.4*np.sin(9*a-3*v)
        load = .54+.26*np.cos(5*a+sign)+.17*np.sin(11*a-sign)
        # Broken projection under the binding, then a second, shorter cast
        # under the turned lip. Swing the pointed creases with the actual cut.
        limit = .071+.032*wave+.015*np.cos(17*a+2*sign)
        cast = .43*ramp(limit+.037, limit-.014, v)
        cast += .55*ramp(.714+.031*wave, .625, v)*ramp(.40, .58, v)
        cast += .20*ramp(-.08, -1.06, turn)*ramp(.22, .05, v)
        arm = u+.019*sign+.009*np.sin(13*a+3*v+sign)
        cast += .54*sweep(arm, v, (.22, -.012), (.38, .26), .047, .014)
        cast += .31*sweep(arm, v, (.283, .036), (.31, .177), .013, -.013)
        cast += .42*sweep(arm, v, (.564, .341), (.443, .135), .032, -.014)
        cast += .45*sweep(arm, v, (-.45, .026), (-.186, .248), .048, -.026)
        cast += .31*sweep(arm, v, (.31, .653), (.098, .843), .046, .024)
        cast += .49*sweep(arm, v, (-.23, .632), (-.466, .908), .041, -.008)
        # A few knife-edge light breaks on the broad planes. Each wrist
        # carries a different accent, separate from the specular lobe.
        chip = .87*sweep(arm, v, (-.08, .293), (.205, .113), .039, -.026)
        chip += .79*sweep(arm, v, (.279, .255), (.17, .133), .019, -.005)
        chip += .91*sweep(arm, v, (.56, .146), (.413, .32), .026, .015)
        chip += .85*sweep(arm, v, (-.431, .129), (-.14, .28), .028, -.014)
        chip += .83*sweep(arm, v, (-.084, .77), (-.25, .862), .019, .006)
        chip += .65*sweep(arm, v, (.20, .75), (.55, .83), .044, -.035)
        # Side view: the flap slopes down from the palm to the long
        # hanging point near u=-.5. Pinch the lower fold just before it.
        cast += .38*sweep(arm, v, (-.092, .076), (-.33, .185), .032, -.022)
        cast += .44*sweep(arm, v, (-.553, .07), (-.36, .236), .031, .016)
        cast += .48*sweep(arm, v, (-.104, .677), (-.012, .822), .019, -.013)
        cast += .29*sweep(arm, v, (.144, .679), (-.055, .803), .026, -.006)
        chip += .84*sweep(arm, v, (-.286, .197), (-.096, .123), .019, .012)
        chip += .86*sweep(arm, v, (-.154, .154), (-.098, .217), .013, .004)
        chip += .71*sweep(arm, v, (-.512, .168), (-.375, .259), .014, -.013)
        chip += .87*sweep(arm, v, (.055, .805), (.13, .713), .02, .008)
        if side == 0:
            chip += .82*sweep(arm, v, (.457, .195), (.327, .309), .013, .008)
            cast += .56*sweep(arm, v, (.075, .04), (-.035, .246), .031, .016)
            cast += .37*sweep(arm, v, (-.19, .333), (-.039, .164), .022, .008)
            chip += .93*sweep(arm, v, (.114, .115), (.021, .266), .022, .004)
        else:
            chip += .84*sweep(arm, v, (.10, .218), (-.04, .23), .018, .01)
            cast += .48*sweep(arm, v, (.36, .04), (.076, .176), .04, -.016)
            cast += .41*sweep(arm, v, (-.25, .195), (.075, .29), .021, .018)
            chip += .91*sweep(arm, v, (.105, .134), (-.031, .232), .018, .013)
        thin = (.34+.52*load)*bell(v, .313, .014+.035*load)
        thin += (.32+.56*load)*bell(v, .822, .032)+.73*bell(v, .977, .029)
        thin *= .53+.47*ramp(-1.02, .56, turn)
        thin += .42*bell(v, .26, .065)*ramp(.19, .99, turn)
        thin += .18*chip*ramp(.125, .25, v)
        panel[size//4:size//2] = veil(cast, thin, chip)
        # Inside the sleeve the wrist masks the light until the last turn.
        cast = .45*ramp(.79+.051*wave, .58, v)+.16*ramp(.11, -.93, turn)
        thin = (.29+.62*load)*ramp(.79, 1., v)
        chip = .53*bell(turn, .55, .27)*ramp(.72, .96, v)*load
        cast += .48*sweep(arm, v, (-.655, .627), (-.47, .933), .034, -.017)
        cast += .34*sweep(arm, v, (-.156, .713), (.047, .942), .037, .015)
        chip += .8*sweep(arm, v, (-.536, .949), (-.738, .639), .022, -.03)
        panel[size//2:3*size//4] = veil(cast, thin, chip)
    return image


def overskirt():
    """The oblique fall and its shallow gathered edge share one UV island."""
    size = pleats.PANEL[::-1]
    pad = fabric.PAD
    v, u = (np.indices(size)+.5-pad)/(size[:, None, None]-2*pad)
    t = np.clip((v-.14)/.56, 0., 1.)
    phase, _ = pleats.fold(u, t)
    x = pleats.START+(pleats.END-pleats.START)*u
    load = .55+.23*np.cos(21*pi*u+.45)+.18*np.sin(37*pi*u-.14)
    # Indent the yoke shadow between the long darts, retaining large quiet
    # areas either side of the crystal. The deeper facing catches the left.
    stop = .245+.038*np.cos((x-85.)*.26)+.053*bell(phase, .26, .25)
    cast = .39*ramp(stop+.049, stop-.034, v)
    cast += .34*ramp(.46, .385, u+.083*v)*ramp(.60, .37, v)
    cast += .49*sweep(u, v, (.507, .287), (.568, .624), .013, .008)
    cast += .44*sweep(u, v, (.63, .644), (.57, .409), .016, -.009)
    cast += .33*sweep(u, v, (.387, .642), (.45, .334), .028, .011)
    cast += .39*sweep(u, v, (.716, .208), (.786, .547), .018, .012)
    chip = .82*sweep(u, v, (.508, .575), (.453, .358), .017, -.007)
    chip += .76*sweep(u, v, (.612, .626), (.553, .403), .01, .003)
    chip += .8*sweep(u, v, (.725, .644), (.632, .375), .023, -.006)
    chip += .82*sweep(u, v, (.315, .666), (.435, .61), .013, -.016)
    cast += .47*sweep(u, v, (.49, .252), (.447, .503), .009, .006)
    cast += .43*sweep(u, v, (.547, .655), (.492, .555), .011, .003)
    cast += .41*sweep(u, v, (.644, .478), (.572, .246), .018, .009)
    chip += .86*sweep(u, v, (.48, .35), (.422, .581), .006, .003)
    chip += .84*sweep(u, v, (.655, .442), (.593, .214), .011, -.002)
    # Short diverging wedges near the sewn line, offset from the main darts.
    base = pleats.gather(u, 0.)
    cast += .55*load*ramp(.13, .021, abs(base-.22-.92*(.7-v))+.65*(.7-v))
    chip += .86*load*ramp(.21, .04, abs(base-.55+.72*(.7-v))+.94*(.7-v))
    thin = .39*bell(v, .669, .026)*ramp(.18, .65, base)+.19*chip*ramp(.45, .67, v)
    r = np.clip((v-.70)/.28, 0., 1.)
    turn = pleats.gather(u, r)
    lip = ramp(.13, .43, turn)*ramp(.93, .69, turn)
    under = (.19+.35*load)*ramp(.29+.18*load, .102, r)*(1.-.86*lip)
    under += .29*ramp(.32, .07, turn)
    under += .41*load*ramp(.16, .027, abs(turn-.74+.24*r)+.14*r)
    glint = (.54+.45*load)*ramp(.17, .02, abs(turn-.37-.29*r)+.12*(1.-r))
    backlight = lip*(.52+.48*load)*ramp(.58+.28*load, .984, r)
    mask = veil(np.where(v < .70, cast, under), np.where(v < .70, thin, backlight),
                np.where(v < .70, chip, glint))
    image = np.zeros((4*fabric.TILE, 4*fabric.TILE, 3), dtype=np.uint8)
    image[2*fabric.TILE:, :3*fabric.TILE] = mask
    return image


def petal_edges(u):
    # Read the sewn UVs, including the varying pitch and heights. Each
    # column has two fixed outer rails and one or two inner petal edges.
    uv = lace.pattern(dress.pattern().groups).uvs["Ivory"][-2]
    size = np.array([lace.WIDTH, lace.HEIGHT])
    s, t = ((uv*size-lace.PAD)/(size-2*lace.PAD)).T
    order = np.lexsort((t, s))
    knots, first, count = np.unique(s[order], return_index=True, return_counts=True)
    top, bottom = t[order[first+1]], t[order[first+count-2]]
    return np.interp(u, knots, top), np.interp(u, knots, bottom)


def flounce():
    """Light the exposed crest and the two sides of each open petal separately."""
    y, x = np.indices((lace.HEIGHT, lace.WIDTH))+.5
    u = (x-lace.PAD)/(lace.WIDTH-2*lace.PAD)
    v = (y-lace.PAD)/(lace.HEIGHT-2*lace.PAD)
    a = 2*pi*u
    phase = (lace.REPEATS*u+.065*(1.-v)*np.sin(13*a)) % 1.
    load = .52+.25*np.cos(7*a+.41)+.20*np.sin(13*a-.2)
    # A soft scalloped shadow below the tape, interrupted by high ridges.
    height = .14+.096*load+.079*np.cos(2*pi*phase+.18)
    cast = (.24+.27*load)*ramp(height+.075, height-.026, v)
    cast += .23*ramp(.18, .07, phase)*ramp(.81, .27, v)
    cast += (.24+.23*load)*ramp(.16, .04, abs(phase-.64+.49*v)+.27*v)
    # Separate the inset from the light-catching rim without outlining the holes.
    top, bottom = petal_edges(u)
    petal = ramp(.001, .037, bottom-top)
    cast += .56*petal*bell(v, top-.025, .021)
    crest = ramp(.11, .43, phase)*ramp(.84, .72, phase)
    thin = (.39+.59*load)*crest*ramp(.78+.10*load, .965, v)
    thin += .93*petal*bell(v, bottom+.021, .017)
    # Taper the little facets towards the binding. Never repeat a full
    # bright stroke on every pleat or carry a white line across a valley.
    bias = .19+.57*load
    chip = (.36+.63*load)*ramp(.17, .014, abs(phase-bias+.42*(v-.5))+.39*abs(v-.53))
    chip += .72*crest*ramp(.21, .024, abs(phase-.76+.38*(v-.76))+.64*abs(v-.82))
    cast += .43*load*ramp(.137, .023, abs(phase-bias+.17+.51*(v-.5))+.50*abs(v-.475))
    # The outer fall covers the left side of the tape. Give the shorter
    # right-hand pleats a few broader light breaks in its shadow.
    catch = ramp(.50, .524, u)*ramp(.691, .635, u)*ramp(.84, .32, v)
    chip += .53*catch*crest*bell(v, .29+.23*load, .083)
    cast *= 1.-.42*catch*crest
    thin += .2*chip*ramp(.59, .83, v)
    return veil(cast, thin, chip)


def backing():
    # The narrow turned edge uses the same collar tile as the veil behind
    # the cutouts. The broad lower tier remains cooler and quieter.
    tile, pad = fabric.TILE, fabric.PAD
    image = np.zeros((tile*4, tile*4, 3), dtype=np.uint8)
    v, u = (np.indices((tile, tile))+.5-pad)/(tile-2*pad)
    a = 2*pi*u
    load = .54+.23*np.cos(9*a+.41)+.16*np.sin(17*a-.53)
    cast = .35*ramp(.90, .74, v)+.17*ramp(.22, .94, np.cos(lace.REPEATS*a))
    thin = (.35+.62*load)*bell(v, .883, .013)
    chip = .76*load*bell(v, .93, .018)*ramp(.12, .91, -np.cos(lace.REPEATS*a))
    image[:tile, 2*tile:3*tile] = veil(cast, thin, chip)
    return image


def underlay(source):
    # The old draw also contains the socks. Only the pleats tile may change.
    with Image.open(source) as original:
        image = np.array(original)
    tile, pad = fabric.TILE, fabric.PAD
    panel = image[2*tile:3*tile, 3*tile:, :3]
    v, u = (np.indices((tile, tile))+.5-pad)/(tile-2*pad)
    x = 144.*u
    a = (x-pleats.START)/(pleats.END-pleats.START)
    _, reach = pleats.fold(a, 1.)
    below = 5.*v-reach-.77+.095*np.cos(2*pi*pleats.gather(a, 1.))
    cast = ramp(71., 76., x)*ramp(112., 109., x)*ramp(.61, .08, below)
    cast *= .69+.18*np.sin(15*pi*a)+.12*np.cos(41*pi*a)
    valley, ridge, fleck = np.moveaxis(panel.astype(float)/255., -1, 0)
    panel[:] = veil(valley+(1.-valley)*cast, ridge*(1.-cast), fleck*(1.-cast))
    return image


def build():
    preset = read_json(GEMINI / (PREVIOUS+".lookdev_preset.json"))
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    for name, painter in (("Cuff", cuffs), ("Pleats", overskirt), ("Lace", flounce), ("Backing", backing)):
        Image.fromarray(painter()).save(TOON / "Textures" / ("Veil"+name+"_Light.png"))

    palette = read_json(fabric.MATERIALS / DEFINITION)["defaults"]["valueParameters"]
    for source, color, name, mask in (("bell", "Ivory", "Cuff", "Cuff"),
                                      ("bell", "Lining", "CuffLining", "Cuff"),
                                      ("pleats", "Ivory", "Pleats", "Pleats"),
                                      ("flounce", "Ivory", "Lace", "Lace"),
                                      ("flounce", "Lining", "Backing", "Backing"),
                                      ("outfit", "Ivory", "Underlay", None)):
        panel, = (m for m in scene["materials"] if m["sourceId"] == source and m["sourceName"].endswith("_"+color))
        asset = panel["materialAsset"]
        mat = read_json(ROOT / "Asset" / asset["uri"].removeprefix("asset://"))
        resources = mat["resources"]
        if mask is None:
            original = ROOT / "Asset" / resources["customTexture0"].removeprefix("asset://")
            Image.fromarray(underlay(original)).save(TOON / "Textures" / "VeilUnderlay_Folds.png")
            resources["customTexture0"] = fabric.URI+"Textures/VeilUnderlay_Folds.png"
        else:
            mat["definition"] = fabric.URI+"Materials/"+DEFINITION
            resources["customTexture1"] = fabric.URI+"Textures/Veil"+mask+"_Light.png"
            # Use the same light scale across the two garments. Only the
            # recessed lining has a cooler dye than the exposed folds.
            mat["valueParameters"] = palette.copy()
            if color == "Lining":
                mat["valueParameters"]["11"] = [.754, .682, .799, 1.]
        file = "Veil"+name+".material"
        write_json(fabric.MATERIALS / file, mat)
        asset["uri"] = fabric.URI+"Materials/"+file

    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), read_json(SCENES / (PREVIOUS+".mcrig.json")))
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25U / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
