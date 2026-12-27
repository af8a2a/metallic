"""Stage 25R: one painted light scale for the 25Q costume, with the same cut and pose."""

import numpy as np
from PIL import Image

import BuildGeminiToonBell as sleeve
import BuildGeminiToonBodice as top
import BuildGeminiToonFabric as fabric
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, read_json, write_json
from BuildGeminiToonShape import bell, ramp
from BuildGeminiToonShoeSatin import NAME as PREVIOUS


NAME = "GeminiToonFit_25R"
TRIMS = "PaintTrims_Folds.png"
DEFINITION = "PaintedFabric.materialdef"
# Each fabric owns its shadow, transition, thread colour, dye and reflected light.
# The last tint is local fill on exposed folds. Deep seams get little of it.
NAVY = {
    0: [.454, .398, .655], 1: [.61, .545, .86], 2: [.795, .745, 1.],
    3: .84, 4: .46, 5: .064, 6: .055, 7: .023, 9: .79, 10: .84,
    11: [.083, .076, .241], 12: [.26, .264, .62], 13: .53, 14: .57,
    15: [.081, .077, .092],
}
VIOLET = {
    0: [.44, .309, .638], 1: [.85, .576, .916], 2: [1., .82, 1.],
    3: .71, 4: .46, 5: .065, 6: .108, 7: .039, 9: .54, 10: .82,
    11: [.329, .17, .74], 12: [.76, .406, .99], 13: .8, 14: .78,
    15: [.113, .085, .134],
}
IVORY = {
    0: [.656, .562, .772], 1: [.994, .831, .923], 2: [.935, .918, .93],
    3: .84, 4: .45, 5: .072, 6: .028, 7: .01, 9: .86, 10: .85,
    11: [.882, .834, .864], 12: [.909, .881, .897], 13: .8, 14: .29,
    15: [.105, .106, .09],
}
LINING = IVORY | {11: [.795, .705, .821], 12: [.879, .847, .928], 15: [.115, .11, .082]}

# Keep the 25Q footwear, socks, jewellery and ink, including shared trim instances.
# Only remap the garment pieces in this list. Each one retains its own UV chart.
PANELS = {
    "SatinBow": NAVY,
    "RibbonSatin": NAVY | {0: [.52, .484, .712], 10: .74, 11: [.113, .105, .304],
                           12: [.396, .366, .877], 13: .78, 14: .62, 15: [.208, .203, .243]},
    "FabricViolet": VIOLET | {10: .74, 15: [.157, .143, .188]},
    "FabricLining": LINING,
    "PleatsIvory": IVORY,
    "FlounceIvory": IVORY,
    "BodiceNavy": NAVY | {0: [.36, .298, .58], 10: .94, 13: .47, 14: .65, 15: [.04, .034, .05]},
    "BodiceViolet": VIOLET,
    "TailoringNavy": NAVY,
    "TailoringLining": LINING,
    "TailoringIvory": IVORY | {15: [.074, .079, .066]},
    "TailoringViolet": VIOLET | {11: [.591, .408, .834]},
    "BellNavy": NAVY | {10: .74, 13: .415, 15: [.219, .186, .214]},
    "BellViolet": VIOLET,
    "BellIvory": IVORY,
    "BellLining": LINING,
}


def stroke(u, v, x0, y0, x1, y1, width, bend=0.):
    """A tapered brush with a crisp leading edge and a softer return."""
    dx, dy = x1-x0, y1-y0
    t = np.clip(((u-x0)*dx+(v-y0)*dy)/(dx*dx+dy*dy), 0., 1.)
    d = ((u-x0)*dy-(v-y0)*dx)/np.hypot(dx, dy)-4*bend*t*(1.-t)
    r = width*np.minimum(t/.37, (1.-t)/.63)
    return ramp(0., .002+np.where(d < 0., .19, .61)*r, r-abs(d))


def trims(atlas):
    """The wrap and waist ribbon share the 25E pattern grid. Keep the plain cell empty."""
    n, pad = fabric.TILE, fabric.PAD
    v, u = (np.indices((n, n))+.5-pad)/(n-2*pad)

    def tile(name):
        row, col = divmod(fabric.TILES.index(name), 4)
        return np.s_[row*n:(row+1)*n, col*n:(col+1)*n]

    def panel(name):
        return atlas[tile(name)].transpose(2, 0, 1)

    # The skirt lies under the waistband. Let light return from the cut edge
    # on a few different diagonals without a continuous glossy stripe.
    shade, light, glint = panel("wrap")
    shade += .27*stroke(u, v, .66, .41, .94, .67, .076, -.023)
    light += .46*stroke(u, v, .46, .94, .75, .66, .11, -.031)
    light += .54*stroke(u, v, .91, .91, .99, .44, .069, -.012)
    glint += .78*stroke(u, v, .91, .875, .949, .78, .015)
    glint += .69*stroke(u, v, .936, .78, .952, .73, .009)
    glint += .85*stroke(u, v, .359, .638, .445, .766, .013, -.008)
    glint += .73*stroke(u, v, .409, .77, .438, .789, .008)
    shade, light, glint = panel("yoke")
    shade += .28*stroke(u, v, .27, .98, .86, .63, .14, .079)
    light += .52*stroke(u, v, .679, .948, .92, .197, .062, .056)
    light += .35*stroke(u, v, .088, .413, .36, .86, .088, -.03)
    glint += .61*stroke(u, v, .831, .539, .886, .366, .012)
    _, light, glint = panel("belt")
    light += .31*bell(v-.14*abs(u-.5), .41, .3)
    glint += .73*stroke(u, v, .265, .115, .351, .303, .018)
    glint += .59*stroke(u, v, .778, .204, .816, .094, .019)

    # The short double point crosses from dark cloth to violet at v=.74.
    # Lift it gradually before the turn and paint alternating hot/cool facets.
    shade, light, glint = panel("train")
    crease = .43+.047*np.sin(7*v)
    shade[:] = .28*shade+.63*bell(u, crease, .085)+.81*bell(u, .83-.095*v, .069)
    shade += .76*ramp(.65, .29, v)
    light[:] = (.12+.67*ramp(.42, .99, v))*(.7+.3*bell(u, .62, .22))
    light += .48*stroke(u, v, .38, .47, .614, 1.12, .14)
    light += .42*stroke(u, v, .22, .91, .295, .54, .07, -.022)
    # Carry one indigo underpainting over the two differently dyed panels.
    # Alpha controls the dye, never opacity. Stop before the piping at .915.
    turn = ramp(.51, .733, v)*ramp(.906, .745, v)
    light *= 1.-.84*turn
    alpha = np.ones(atlas.shape[:2], dtype=atlas.dtype)
    alpha[tile("train")] = 1.-turn
    glint[:] = .81*stroke(u, v, .567, .914, .647, .736, .025)
    glint += .68*stroke(u, v, .67, .862, .69, .803, .016)
    glint += .83*stroke(u, v, .292, .861, .191, .914, .012)
    glint += .69*stroke(u, v, .241, .884, .183, .89, .007)

    # Darken the roots behind the bow. Catch a cool wash well down the
    # streamer, then break it just above the mitred piping.
    shade, light, glint = panel("streamer")
    shade[:] = .41*shade+.81*ramp(.43, .09, v)+.44*bell(u, .674-.13*v, .1)
    light[:] = .13*light+.53*ramp(.35, .98, v)
    light += .47*stroke(u, v, .137, 1.05, .41, .421, .126, -.03)
    light += .34*stroke(u, v, .87, .77, .64, .979, .096)
    glint[:] = .91*stroke(u, v, .235, .867, .365, .911, .016)
    glint += .67*stroke(u, v, .34, .89, .414, .917, .009)
    glint += .58*stroke(u, v, .196, .806, .18, .851, .016)

    # On a loop v runs outwards from the clasp, u from bottom to top.
    shade, light, glint = panel("bow")
    shade[:] = .71*ramp(.38, .07, v)+.37*ramp(.27, -.01, u)
    shade += .79*stroke(u, v, .56, -.06, .29, .82, .134, .046)
    shade += .61*stroke(u, v, .54, -.04, .75, .64, .091, -.03)
    light[:] = .54*ramp(.05, .81, v)+.17*ramp(.45, .92, u)
    light += .35*stroke(u, v, .19, .83, .485, .054, .104, -.037)
    light += .48*stroke(u, v, .77, .854, .508, .134, .127, .019)
    glint[:] = .75*stroke(u, v, .692, .82, .664, .651, .021)
    glint += .62*stroke(u, v, .653, .744, .64, .686, .014)
    glint += .73*stroke(u, v, .162, .47, .062, .856, .022, -.018)
    return np.dstack((atlas, alpha))


def sleeves(atlas):
    """Break up the continuous cylinder highlight across the elbow and the cuff."""
    row, width = atlas.shape[0]//4, atlas.shape[1]
    y, x = np.indices((row, width), dtype=np.float32)+.5
    u = (x/width % .5-.25)/(.25-sleeve.PAD)
    v = (y/atlas.shape[0]-sleeve.PAD)/(.25-2*sleeve.PAD)
    # The visible side passes from the outer elbow (u=0) to the palm (u=.5).
    # Offset the two strokes while leaving the contact and binding in place.
    sign = np.where(x < width/2, 1., -1.)
    t = v+.019*sign*np.sin(6*u+4*v)
    shade, light, glint = atlas[:row].transpose(2, 0, 1)
    shade += .46*stroke(u, t, .46, .28, .68, .72, .088, .031)
    shade += .40*stroke(u, t, -.06, .32, -.32, .72, .091, -.044)
    light *= np.where(v < .855, .8, 1.)
    light += .51*stroke(u, t, .52, .48, .37, .803, .10, -.057)
    light += .47*stroke(u, t, -.23, .698, .21, .42, .063, .074)
    light += .39*stroke(u, t, .32, .39, .14, .144, .097, .012)
    light += .31*bell(v, .815, .049)*bell(u, .18, .43)
    glint *= np.where(v < .855, .7, 1.)
    # A short return at the wrist, with just a few points on the satin edge.
    glint += .69*stroke(u, t, .298, .572, .185, .65, .012, -.006)
    glint += .71*stroke(u, t, .258, .633, .23, .639, .007)
    glint += .87*stroke(u, v, .47, .806, .358, .834, .012, .003)
    glint += .75*stroke(u, v, .446, .818, .405, .847, .009)
    glint += .69*stroke(u, v, .395, .811, .382, .822, .006)
    glint += .73*stroke(u, v, .613, .794, .511, .826, .008)
    glint += .82*stroke(u, v, .558, .814, .56, .837, .007)
    glint += .83*stroke(u, v, -.233, .824, -.108, .835, .009)
    glint += .82*stroke(u, t, .419, .206, .305, .241, .014, .012)
    glint += .73*stroke(u, t, .367, .242, .325, .254, .009)
    glint += .49*stroke(u, v, -.22, .947, .539, .942, .009, .005)
    # The lining folds back into the roll. Stop the lavender shadow before
    # the hem to keep the second ivory lip legible in profile.
    shade, light, _ = atlas[row:2*row].transpose(2, 0, 1)
    shade += .37*stroke(u, t, .77, .536, .37, .811, .09)
    shade += .43*stroke(u, t, -.51, .11, -.177, .445, .093, .054)
    light += .44*stroke(u, t, .107, .74, -.299, .936, .143, .089)
    return atlas


def bodice(atlas):
    row, width = atlas.shape[0]//2, atlas.shape[1]
    y, x = np.indices((row, width), dtype=np.float32)+.5
    v = (y/atlas.shape[0]-.014)/.472
    u = (x/width-.5)/.488
    t = v+.027*np.sign(u)*np.sin(11*abs(u)+2*v)
    u = abs(u)
    # The satin turns twice as it passes through the clasp. Leave a deeper
    # violet sliver alongside each broken pale pink brush mark.
    shade, light, glint = atlas[row:].transpose(2, 0, 1)
    light *= .81
    shade += .39*stroke(u, t, .125, .238, .075, .797, .047, -.024)
    shade += .31*stroke(u, t, .217, .823, .312, .16, .052, .014)
    light += .45*stroke(u, t, .314, .166, .17, .531, .049, .024)
    glint += .8*stroke(u, t, .14, .74, .197, .318, .024, .009)
    glint += .85*stroke(u, t, .204, .447, .219, .27, .013)
    glint += .91*stroke(u, t, .27, .342, .249, .498, .009)
    glint += .71*stroke(u, t, .266, .546, .25, .617, .013)
    shade, light, glint = atlas[:row].transpose(2, 0, 1)
    light += .32*stroke(u, t, .306, .21, .369, .625, .061, -.027)
    glint += .71*stroke(u, t, .122, .313, .205, .178, .013, -.015)
    glint += .75*stroke(u, t, .196, .20, .219, .129, .012)
    glint += .55*stroke(u, t, .285, .515, .356, .627, .012)
    return atlas


def paint_atlases():
    textures = {}
    directory = fabric.URI+"Textures/"
    for name, paint in ((fabric.FOLDS, trims), (sleeve.MARKS, sleeves), (top.MARKS, bodice)):
        output = TRIMS if name == fabric.FOLDS else "Paint"+name
        with Image.open(TOON / "Textures" / name) as src:
            atlas = np.array(src, dtype=np.float32)/255.
        atlas = paint(atlas)
        packed = np.rint(255*np.clip(atlas, 0., 1.)).astype(np.uint8)
        Image.fromarray(packed).save(TOON / "Textures" / output)
        textures[directory+name] = directory+output
    return textures


def build():
    preset = read_json(GEMINI / (PREVIOUS+".lookdev_preset.json"))
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    directory = fabric.URI+"Materials/"
    definition = read_json(fabric.MATERIALS / DEFINITION)
    textures = paint_atlases()
    replacements = {}
    for name, palette in PANELS.items():
        mat = read_json(fabric.MATERIALS / (name+".material"))
        # 25Q's remaining SatinBow geometry is the waist and wrap. Their
        # charts still match 25E despite borrowing 25P's footwear atlas.
        masks = mat["resources"]
        source = fabric.URI+"Textures/"+fabric.FOLDS if name == "SatinBow" else masks["customTexture0"]
        if source in textures:
            masks["customTexture0"] = textures[source]
        params = definition["defaults"]["valueParameters"].copy()
        for slot, value in palette.items():
            params[str(slot)] = [*value, 1.] if isinstance(value, list) else [value]*4
        mat["definition"] = directory+DEFINITION
        mat["valueParameters"] = params
        output = "Paint"+name+".material"
        write_json(fabric.MATERIALS / output, mat)
        replacements[directory+name+".material"] = directory+output

    layers = {"ribbon", "pleats", "flounce", "bodice", "tailoring", "bell"}
    for panel in scene["materials"]:
        if panel["sourceId"] not in layers and panel["sourceName"] != "GeminiToonDress_Navy":
            continue
        asset = panel["materialAsset"]
        if asset["uri"] in replacements:
            asset["uri"] = replacements[asset["uri"]]

    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), read_json(SCENES / (PREVIOUS+".mcrig.json")))
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25R / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
