"""Stage 25T. Paint local indigo reflections over the unchanged 25S fold maps."""

import numpy as np
from PIL import Image

import BuildGeminiToonFabric as fabric
from BuildGeminiToonBell import PAD
from BuildGeminiToonBrush import NAME as PREVIOUS, pack, sweep
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, read_json, write_json
from BuildGeminiToonShape import bell, ramp


NAME = "GeminiToonFit_25T"
DEFINITION = "IndigoFabric.materialdef"


def reflect(pool, violet, edge, support):
    """Linear RGB: shadow tint amount, sky to lilac blend, broken edge reflection."""
    return pack(np.stack((pool*support, violet, edge*support), axis=-1))


def sleeves():
    # Same UVs as BrushSleeves. Keep the lining, cuff stripes and inner seam dark.
    image = np.zeros((768, 768, 3), dtype=np.uint8)
    y, x = (np.indices((192, 384))+.5)/768
    u, v = (x-.25)/(.25-PAD), (y-PAD)/(.25-2*PAD)
    support = ramp(.02, .14, v)*ramp(.852, .832, v)*ramp(.94, .68, abs(u))
    for side, panel in enumerate(np.hsplit(image[:192], 2)):
        # Cool along the upper arm, lavender where the hair and lining turn in.
        a = u+.014*np.sin(17*v+side+5*u)+.004*np.cos(53*v-7*u)
        t = v+.009*np.cos(15*u-7*v+side)
        outer = bell(a, .02, .23)
        wrist = bell(t, .759-.058*np.sin(6*a+side), .061)
        pool = .20+.29*outer+.18*wrist+.23*bell(a, -.51, .25)
        violet = .19+.54*ramp(.31, .79, t+.16*a)+.21*bell(a, -.32, .21)
        edge = .085*outer+.12*wrist*bell(a, .13, .38)
        edge += .51*sweep(a, t, (-.51, .32), (-.17, .767), .042, -.035)
        # Chain of short, uneven catches along the outside seam. The thin
        # reverse stroke stays inside the binding even at a grazing angle.
        edge += .63*sweep(a, t, (-.04, .14), (.036, .342), .021, -.015)
        edge += .44*sweep(a, t, (.0, .318), (-.03, .408), .021, .008)
        edge += .89*sweep(u, v, (-.32, .816), (-.064, .833), .014, -.008)
        edge += .82*sweep(u, v, (.32, .823), (.498, .814), .017, .008)
        # A few cooler accents on the backlit edge and a broken lilac turn
        # above the cuff. Offset their tints from the wrist's broad shadow.
        cool = bell(a, -.373, .147)*bell(t, .507, .216)
        violet -= .59*cool
        edge += .21*cool
        edge += .87*sweep(a, t, (-.314, .126), (-.465, .442), .056, .074)
        edge += .74*sweep(a, t, (-.308, .445), (-.189, .626), .029, .023)
        edge += .96*sweep(a, t, (-.386, .69), (-.212, .78), .018, -.026)
        edge += .89*sweep(u, v, (.098, .824), (.235, .789), .012, -.009)
        if side == 0:
            pool += .48*sweep(a, t, (.69, .195), (.23, .647), .16, -.046)
            violet += .36*sweep(a, t, (.6, .127), (.33, .582), .092, .044)
            edge += .62*sweep(a, t, (.058, .12), (.22, .542), .053, .044)
            edge += .47*sweep(a, t, (.146, .26), (.22, .417), .017, -.008)
            edge += .53*sweep(a, t, (.369, .705), (.609, .765), .025, -.028)
            edge += .71*sweep(a, t, (-.136, .811), (.214, .716), .021, -.023)
            edge += .78*sweep(a, t, (.018, .449), (.14, .672), .028, -.033)
            edge += .88*sweep(u, v, (.115, .776), (.264, .839), .018, .019)
            edge += .61*sweep(a, t, (.732, .314), (.846, .578), .066, .038)
            edge += .78*sweep(a, t, (.014, .367), (.12, .502), .019, .015)
        else:
            pool += .52*sweep(a, t, (.258, .232), (.522, .607), .158, -.058)
            violet -= .54*sweep(a, t, (.456, .668), (.08, .53), .106, .01)
            edge += .74*sweep(a, t, (.164, .217), (.042, .494), .061, .011)
            edge += .41*sweep(a, t, (.263, .187), (.121, .355), .034, -.027)
            edge += .47*sweep(a, t, (.366, .563), (.168, .703), .028, -.01)
            edge += .61*sweep(a, t, (.573, .714), (.228, .811), .033, -.018)
            edge += .72*sweep(a, t, (.056, .688), (-.18, .791), .039, -.009)
            edge += .87*sweep(a, t, (.019, .528), (.106, .763), .035, -.013)
            edge += .73*sweep(u, v, (.212, .805), (-.014, .834), .017, -.011)
            edge += .86*sweep(a, t, (.058, .385), (.216, .522), .026, .029)
            edge += .65*sweep(a, t, (.82, .238), (.737, .507), .053, .022)
        panel[:] = reflect(pool, violet, edge, support)
    return image


def bodice():
    # The upper swatch spans the entire torso, with the clasp at u=0.
    image = np.zeros((320, 640, 3), dtype=np.uint8)
    y, x = np.indices((160, 640))+.5
    u, v = (x/640-.5)/.488, (y/320-.014)/.472
    a = abs(u)
    support = ramp(.015, .105, v)*ramp(.99, .88, v)*ramp(.965, .72, a)
    pool = .18+.54*bell(a, .41, .15)+.47*bell(v, .846, .148)
    pool += .29*sweep(u, v, (-.142, .42), (-.41, .77), .101, -.045)
    violet = .245+.55*ramp(.29, .847, v+.16*u)+.23*bell(u, -.46, .12)
    edge = .23*bell(a, .42, .088)+.19*bell(v, .877, .056)
    edge += .57*sweep(u, v, (.425, .137), (.27, .708), .065, .034)
    edge += .64*sweep(u, v, (-.34, .561), (-.447, .167), .064, -.021)
    edge += .45*sweep(u, v, (-.09, .79), (-.355, .924), .044, -.02)
    edge += .39*sweep(u, v, (.284, .875), (.056, .761), .038, .017)
    edge += .69*sweep(a, v, (.075, .108), (.329, .101), .026, -.033)
    edge += .84*sweep(a, v, (.445, .346), (.497, .705), .039, .014)
    edge += .51*sweep(a, v, (.487, .547), (.53, .811), .024, .033)
    image[:160] = reflect(pool, violet, edge, support)
    return image


def tailoring():
    image = np.zeros((512, 512, 3), dtype=np.uint8)
    y, x = (np.indices((128, 512))+.5)/512
    u, v = (x-PAD)/(1-2*PAD), (y-PAD)/(.25-2*PAD)
    # Collar and shoulder straps have separate strips. Fade before each join.
    a = abs(u-.5)*2
    support = ramp(.04, .215, v)*ramp(.96, .765, v)
    collar = bell(a, .375, .27)
    image[:128] = reflect(.22+.45*collar, .18+.62*v,
                          .35*collar+.37*sweep(a, v, (.51, .18), (.139, .43), .062, .026), support)
    strap = bell(u, .685, .149)
    edge = .49*strap+.39*sweep(u, v, (.4, .11), (.71, .46), .08, .064)
    image[128:256] = reflect(.27+.34*strap, .18+.57*ramp(.27, .74, v), edge, support)
    return image


def panels(ribbons):
    # Reuse the 25E pattern grid at half resolution. The leg band uses the
    # belt cell on the ribbon mesh, so keep the two sheets independent.
    n, pad = fabric.TILE//2, fabric.PAD//2
    image = np.zeros((4*n, 4*n, 3), dtype=np.uint8)
    v, u = (np.indices((n, n))+.5-pad)/(n-2*pad)

    def fill(name, pool, violet, edge, support=1.):
        row, col = divmod(fabric.TILES.index(name), 4)
        image[row*n:(row+1)*n, col*n:(col+1)*n] = reflect(pool, violet, edge, support)

    if ribbons:
        # The fold on the bow turns out toward the hair. Stop the train
        # reflection short of the shared navy/violet dye transition at v=.74.
        side = bell(u, .18+.03*np.sin(v*9), .145)
        tip = ramp(.26, .87, v)
        # On a bow wing v runs from the clasp to the outer turn. The upper
        # lip borrows lilac from the hair and the lower edge faces the tail.
        edge = .68*sweep(u, v, (.12, .16), (.257, .894), .073, -.07)
        edge += .62*sweep(u, v, (.825, .91), (.546, .21), .052, .037)
        edge += .89*sweep(u, v, (.924, .28), (.746, .968), .071, -.023)
        edge += .84*sweep(u, v, (.368, .813), (.069, .974), .061, .053)
        edge += .55*bell(v, .897, .087)*bell(u, .42, .34)
        fill("bow", .38+.41*side+.27*tip, .05+.87*ramp(.17, .79, u),
             edge+.21*tip, ramp(.03, .22, v))

        edge = .57*sweep(u, v, (.93, .25), (.796, .905), .062, -.019)
        edge += .63*sweep(u, v, (.076, .434), (.38, .968), .087, .04)
        edge += .75*sweep(u, v, (.852, .372), (.916, .758), .055, .016)
        edge += .95*sweep(u, v, (.13, .183), (.193, .483), .053, .013)
        edge += .79*sweep(u, v, (.88, .893), (.485, .935), .034, -.024)
        fill("streamer", .21+.36*side+.22*tip, .15+.64*ramp(.32, .94, v+.245*(u-.5)),
             edge+.14*side)
        edge = .77*sweep(u, v, (.231, .17), (.075, .623), .068, .05)
        fill("train", .38+.42*side, .19+.7*u, edge+.41*side+.22*tip, ramp(.7, .51, v))
    else:
        # Keep a quiet centre under the chain and pick up lilac from the
        # flounce on the lower-right bias cut, with a cooler left return.
        sides = bell(u, .116, .13)+bell(u, .857, .139)
        edge = .62*sweep(u, v, (.042, .65), (.223, .082), .065, -.038)
        edge += .54*sweep(u, v, (.748, .368), (.87, .105), .034, -.018)
        edge += .76*sweep(u, v, (.306, .111), (.161, .07), .038, .016)
        edge += .59*sweep(u, v, (.893, .099), (.937, .635), .03, .012)
        fill("belt", .18+.58*sides, .1+.74*ramp(.35, .806, u+.09*v), edge+.18*sides)
        fill("yoke", .15+.61*sides, .11+.72*u, .34*sides+.19*bell(v, .80, .136))
        bias = bell(u+.5*v, 1.183, .114)
        edge = .58*sweep(u, v, (.628, 1.012), (.952, .493), .067, -.023)
        edge += .66*sweep(u, v, (.317, .296), (.177, .958), .048, -.021)
        edge += .48*sweep(u, v, (.253, .859), (.43, .973), .041, -.025)
        edge += .9*sweep(u, v, (.144, .921), (.288, .963), .025, .01)
        edge += .78*sweep(u, v, (.61, .971), (.73, .79), .027, -.016)
        edge += .57*sweep(u, v, (.947, .24), (.928, .462), .039, -.018)
        pool = .22+.44*bell(u, .214, .143)+.51*bias+.26*bell(v, .938, .151)
        violet = .23+.59*ramp(.24, .87, v+.055*u)-.21*bias
        fill("wrap", pool, violet, edge+.19*bias, ramp(.05, .274, v))
    return image


def build():
    preset = read_json(GEMINI / (PREVIOUS+".lookdev_preset.json"))
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    # Keep all prior dye, fold and lighting parameters, including the
    # separate fill strengths of the back bow, sleeves and bodice.
    for source, name, image in (("bell", "IndigoSleeves", sleeves()),
                                ("bodice", "IndigoBodice", bodice()),
                                ("tailoring", "IndigoCollar", tailoring()),
                                ("outfit", "IndigoWaist", panels(False)),
                                ("ribbon", "IndigoBow", panels(True))):
        panel, = (m for m in scene["materials"] if m["sourceId"] == source and m["sourceName"].endswith("_Navy"))
        asset = panel["materialAsset"]
        mat = read_json(ROOT / "Asset" / asset["uri"].removeprefix("asset://"))
        texture = name+"_Reflection.png"
        Image.fromarray(image).save(TOON / "Textures" / texture)
        mat["resources"]["customTexture1"] = fabric.URI+"Textures/"+texture
        mat["definition"] = fabric.URI+"Materials/"+DEFINITION
        write_json(fabric.MATERIALS / (name+".material"), mat)
        asset["uri"] = fabric.URI+"Materials/"+name+".material"

    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), read_json(SCENES / (PREVIOUS+".mcrig.json")))
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25T / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
