"""Stage 25E fabric shading and bodice jewellery on the Stage 25D fitting.

Keep 25D's geometry buffers, rig offsets and all other sources. Bind the
fold atlas in pattern space so the shaded marks travel with the cloth.
"""

from math import pi

import numpy as np
from PIL import Image

import BuildGeminiToonDress as dress
import BuildGeminiToonOutfit as fit
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, blend, read_json, unit, write_json
from BuildGeminiToonShape import ramp, read_source


NAME = "GeminiToonFit_25E"
FABRIC = "GeminiToonFabric"
BROOCH = "GeminiToonBrooch"
MATERIALS = TOON / "Materials"
FOLDS = "ToonFabric_Folds.png"
TILES = ("plain", "bell", "collar", "bodice",
         "ribbon", "bib", "puff", "facing",
         "belt", "yoke", "wrap", "pleats",
         "flounce", "train", "streamer", "bow")
TILE = 320
PAD = 16
URI = "asset://Characters/Gemini/Toon/"


def fold_masks():
    """RGB stores the cut shadow, broad reflected light and broken glints.

    Author each cut in its own pattern coordinates. The same fold can have
    a soft shoulder and an abrupt crease. Grading happens in ToonFabric.
    """
    v, u = (np.indices((TILE, TILE))+.5-PAD)/(TILE-2*PAD)
    tiles = {name: np.zeros((3, TILE, TILE)) for name in TILES}

    def stroke(layer, start, end, width, ink, bend=0., edge=.23, peak=.34):
        x, y = start
        dx, dy = end[0]-x, end[1]-y
        length = np.hypot(dx, dy)
        along = ((u-x)*dx + (v-y)*dy) / length**2
        t = np.clip(along, 0., 1.)
        # A narrow, curved wedge with two differently feathered sides.
        d = ((u-x)*dy - (v-y)*dx)/length - 4*bend*t*(1-t)
        span = width*np.minimum(t/peak, (1-t)/(1-peak))
        feather = .002 + np.where(d < 0., .23, 1.)*span*edge
        mark = 1-ramp(span-feather, span+feather, abs(d))
        mark *= (along >= 0) & (along <= 1)
        np.maximum(layer, ink*mark, out=layer)

    def crease(name, a, b, width, bend, weight, side=1):
        valley, ridge, spark = tiles[name]
        stroke(valley, a, b, width, weight, bend, .35)
        dx, dy = b[0]-a[0], b[1]-a[1]
        offset = side*unit(np.array([dy, -dx]))*width
        stroke(ridge, a+.63*offset, b+.44*offset, .86*width, .91*weight,
               bend+.83*side*width, .48, .39)
        stroke(spark, a+.83*offset, blend(np.array(a), np.array(b), .64)+offset,
               .21*width, .84*weight, .45*bend+.26*side*width, .31, .47)

    # Large shapes beneath the arm and in the lower bell, with much
    # shorter return folds just inside the bound edge.
    red, green, blue = tiles["bell"]
    red[:] = .28*ramp(.58, .93, v) + .34*(1-ramp(.0, .24, v))
    green[:] = .28*np.exp(-((u-.59+.32*v)/.18)**2)
    crease("bell", (.05, 1.08), (.35, .17), .068, -.056, .87)
    crease("bell", (.63, 1.03), (.56, .32), .099, -.044, .84, -1)
    crease("bell", (.82, .96), (.69, .28), .048, .013, .58)
    crease("bell", (.91, .02), (.47, .42), .033, -.03, .87)
    crease("bell", (.58, -.04), (.74, .28), .036, -.022, .82, -1)
    crease("bell", (.33, .99), (.4, .80), .025, -.02, .53)
    stroke(green, (.22, .76), (.52, .44), .066, .54, .037, .52)
    stroke(blue, (.37, .64), (.54, .46), .009, .56, .009)
    stroke(blue, (.43, .52), (.49, .44), .006, .48)
    stroke(blue, (.76, .9), (.66, .71), .013, .72, .014)
    stroke(green, (.02, .63), (.21, .26), .087, .69, .032, .63)
    stroke(blue, (.13, .42), (.26, .20), .016, .85, .012)
    stroke(blue, (.27, .2), (.29, .15), .011, .79)
    stroke(green, (.58, .81), (.78, .52), .052, .49, -.02, .35)
    stroke(blue, (.72, .76), (.8, .61), .012, .66, -.01)

    # Broken edge light: long angular strokes interrupted by short dabs.
    # The two edges of the bell meet at the half-turn of the sleeve.
    stroke(red, (.94, .85), (.87, .37), .046, .87, .018, .14)
    stroke(green, (.88, .96), (.91, .41), .043, .68, -.032, .33, .55)
    stroke(blue, (.85, .79), (.87, .68), .009, .71, -.003, .25)
    stroke(green, (.06, .91), (.34, .93), .018, .58, .008, .3)
    stroke(green, (.68, .92), (.99, .87), .014, .42, -.008, .22)
    stroke(blue, (.15, .92), (.26, .92), .006, .84, .003)
    stroke(blue, (.30, .926), (.33, .924), .005, .67)
    stroke(blue, (.76, .89), (.84, .882), .007, .54, .001)

    for name in ("puff", "facing"):
        red, green, blue = tiles[name]
        red[:] = .39*(1-ramp(.04, .38, v)) + .27*ramp(.72, .96, v)
        crease(name, (.08, .05), (.38, .84), .073, .062, .88)
        crease(name, (.78, .98), (.53, .23), .105, -.039, .82, -1)
        crease(name, (.85, -.02), (.75, .43), .061, -.022, .65)
        crease(name, (.24, 1.11), (.53, .69), .069, .017, .58)
    tiles["facing"][0] += .22*ramp(.65, .02, v)

    # Paint across the underlap, including the lower half of both straps,
    # in a single front projection. Adjacent panels meet within a few mm.
    red, green, blue = tiles["bodice"]
    red[:] = .58*(1-ramp(.03, .26, v))+.56*ramp(.69, .98, v)
    red[:] += .34*ramp(.39, .48, abs(u-.5))
    green[:] = .26*ramp(.22, .52, v)*(1-ramp(.56, .73, v))
    for s in (-1, 1):
        crease("bodice", (.5+s*.09, .04), (.5+s*.28, .43), .028, .012*s, .87, s)
        crease("bodice", (.5+s*.48, .41), (.5+s*.24, .59), .033, .013*s, .75, s)
        crease("bodice", (.5+s*.43, .52), (.5+s*.32, .86), .049, -.024*s, .65, -s)
        crease("bodice", (.5+s*.042, .75), (.5+s*.34, .60), .029, .022*s, .84, -s)
        stroke(green, (.5+s*.15, .68), (.5+s*.39, .56), .037, .54, .02*s, .44)
        stroke(blue, (.5+s*.37, .52), (.5+s*.26, .59), .008, .53, -.004*s)
        stroke(blue, (.5+s*.17, .22), (.5+s*.25, .39), .005, .62, .004*s)
    stroke(green, (.19, .55), (.42, .69), .021, .58, -.016, .18)
    stroke(blue, (.2, .55), (.26, .59), .008, .65, -.006)
    stroke(blue, (.268, .60), (.295, .607), .005, .56)
    stroke(blue, (.79, .58), (.81, .568), .006, .46)
    stroke(red, (.89, .61), (.77, .68), .024, .81, -.012)
    red, green, blue = tiles["collar"]
    red[:] = .51*ramp(.53, .72, v)
    crease("collar", (.25, .03), (.52, .29), .043, .034, .67)
    crease("collar", (.98, .51), (.64, .29), .066, -.009, .88, -1)
    stroke(green, (.72, .03), (.88, .64), .067, .56, -.025)
    red, green, blue = tiles["bib"]
    x = abs(u-.50)
    red[:] = .55*ramp(.40, .49, x+abs(v-.54)*.82) + .24*(1-ramp(.1, .42, v))
    # Soft shadow just under the mounted star, with a sharper contact at
    # the lower tip and the small jump rings.
    red[:] += .58*(1-ramp(.113, .172, abs(u-.516)+.62*abs(v-.502)))
    stroke(red, (.506, .12), (.535, .41), .015, .56, -.006, .87)
    stroke(red, (.546, .5), (.50, .73), .038, .66, .002, .71)
    stroke(red, (.84, .58), (.64, .75), .026, .46, -.01, .47)
    stroke(red, (.08, .59), (.38, .76), .037, .55, .009)
    stroke(red, (.81, .46), (.63, .32), .027, .44, -.017)
    stroke(green, (.16, .57), (.44, .28), .103, .72, .009, .79)
    stroke(green, (.74, .60), (.61, .51), .044, .55, .012)
    stroke(blue, (.64, .61), (.71, .55), .009, .69)
    for name in ("ribbon", "belt", "yoke"):
        red, green, blue = tiles[name]
        red[:] = .45*(1-ramp(.10, .32, v))+.23*ramp(.7, .93, v)
        if name == "yoke":
            crease(name, (.02, .45), (.41, .91), .084, -.062, .54, -1)
            crease(name, (.99, .32), (.63, .87), .077, .052, .79, 1)
            stroke(green, (.63, .75), (.84, .41), .045, .65, -.027)
            continue
        for s in (-1, 1):
            crease(name, (.5+s*.034, .74), (.5+s*.34, .21), .058, .018*s, .76, s)
            crease(name, (.5+s*.52, .14), (.5+s*.35, .87), .046, .033*s, .78, -s)
        stroke(green, (.12, .9), (.32, .04), .062, .64, .043, .86)
        stroke(green, (.68, .84), (.89, .28), .077, .51, .037, .61)
    stroke(tiles["belt"][2], (.04, .22), (.13, .14), .017, .55, .01)
    stroke(tiles["belt"][2], (.61, .53), (.70, .30), .009, .51, -.011)
    stroke(tiles["ribbon"][2], (.61, .69), (.78, .52), .019, .84, .032)
    stroke(tiles["ribbon"][2], (.59, .658), (.61, .652), .012, .77)
    stroke(tiles["ribbon"][0], (.53, .52), (.79, .2), .056, .92, -.022)
    stroke(tiles["ribbon"][0], (.49, -.17), (.52, .91), .064, .88, -.007, .41)
    # Broader, less regular cuts on the asymmetric front panel.
    red, green, blue = tiles["wrap"]
    red[:] = .61*(1-ramp(.26, .52, v))+.24*ramp(.8, .96, v)
    crease("wrap", (.09, .26), (.29, 1.03), .061, .014, .8)
    crease("wrap", (.39, .14), (.39, .92), .064, -.041, .76, -1)
    crease("wrap", (.98, .98), (.84, .34), .071, -.029, .71)
    stroke(green, (.34, .96), (.79, .39), .092, .46, -.037, .93)
    stroke(blue, (.31, .9), (.42, .81), .01, .51, .003)
    stroke(blue, (.58, .65), (.67, .58), .009, .57, .009)
    stroke(green, (.06, .76), (.24, .35), .041, .57, -.028, .16)
    stroke(blue, (.14, .61), (.21, .44), .010, .62, .002, .17)
    stroke(blue, (.12, .67), (.13, .64), .008, .48)

    # Lighter, finer pleats on the petticoat and the narrow turn below it.
    for name in ("pleats", "flounce"):
        red, green, blue = tiles[name]
        a = 2*pi*(u-.5)
        phase = (18*a+.65*np.sin(5*a) if name == "pleats"
                 else 35*a+.36*np.cos(5*a)-pi/2)
        red[:] = (.61*ramp(.22, .57, -np.cos(phase))+.23)*(1.-.32*v)
        red[:] += .24*(1-ramp(.0, .17, v))
        green[:] = .69*ramp(.1, .83, np.cos(phase-.38))
        blue[:] = .61*ramp(.89, .97, np.cos(phase))*ramp(.38, .85, v)
    for name in ("train", "streamer", "bow"):
        red, green, blue = tiles[name]
        red[:] = .63*(1-ramp(.04, .43, v))+.29*ramp(.75, .98, v)
        crease(name, (.21, -.02), (.48, 1.03), .12, .073, .76)
        crease(name, (.48, .04), (.87, .91), .092, -.04, .89, -1)
        crease(name, (.12, .98), (.28, .41), .064, .015, .62)
        stroke(blue, (.85, .24), (.93, .67), .024, .76, .038)
    atlas = np.stack(list(tiles.values())).reshape(4, 4, 3, TILE, TILE)
    packed = atlas.transpose(0, 3, 1, 4, 2).reshape(4*TILE, 4*TILE, 3)
    return np.rint(np.clip(packed, 0., 1.)*255).astype(np.uint8)


# Stage 25D pattern order, grouped by swatch. Each chart follows the rows
# sewn by Dress.cloth. Unlisted pieces (piping, collar, shoes) get plain dye.
CUTS = {
    "Navy": [("bodice", 80, (1,)), ("bodice", 17, (2, 3)), ("belt", 144, (5,)),
             ("bell", 56, (6, 8)), ("wrap", 38, (10,)), ("train", 27, (12, 13)),
             ("bow", 19, (14, 17)), ("streamer", 18, (15, 18)), ("yoke", 55, (23,)),
             ("bow", 13, range(24, 32))],
    "Ivory": [("bib", 17, (2,)), ("puff", 56, (5, 10)),
              ("facing", 56, (6, 7, 8, 9, 11, 12, 13, 14)), ("pleats", 145, (15,))],
    "Violet": [("ribbon", 80, (1,)), ("puff", 56, (3, 5)), ("train", 27, (7, 9)),
               ("bow", 19, (11, 14))],
    "Lining": [("puff", 56, (0, 5)), ("facing", 56, (3, 8)), ("flounce", 289, (11,))],
}
OLD_STARS = {"Ivory": 3, "Violet": 2}


def chart(name, u, v):
    tile = TILES.index(name)
    xy = np.column_stack((u.ravel(), v.ravel()))
    offset = np.array([tile % 4, tile // 4])*TILE
    return (offset+PAD+xy*(TILE-2*PAD))/(4*TILE)


def drape(color, pieces, p, f, n):
    cuts = {i: (name, count) for name, count, indices in CUTS[color] for i in indices}
    uv = np.full((len(p), 2), .125)
    tangent = np.column_stack((unit(np.cross(np.eye(3)[abs(n).argmin(1)], n)), np.ones(len(p))))
    first = 0
    for i, (points, faces, *_) in enumerate(pieces):
        ids = slice(first, first+len(points))
        first = ids.stop
        if i == OLD_STARS.get(color):
            # Leave the skin slices and vertex IDs intact. Only the two flat
            # motifs are retired, never draw the old faces below the settings.
            if (len(points), len(faces)) != (10, 16):
                raise ValueError(f"Expected a four-tip chest star at {color} {i}")
            f = f[(f[:, 0] < ids.start) | (f[:, 0] >= ids.stop)]
        elif color == "Navy" and i == 0:
            uv[ids] = chart("collar", .5+points[:, 0]/180., (1483.-points[:, 1])/77.)
        elif color == "Ivory" and i == 24:
            # The flounce fans out into two gathers for each seam interval.
            uv[ids] = np.vstack([chart("flounce", np.linspace(0., 1., m), np.full(m, y))
                                 for m, y in ((145, 0.), (289, .63), (289, 1.))])
        elif i in cuts:
            name, count = cuts[i]
            rows = points.reshape(-1, count, 3)
            u, v = np.meshgrid(np.linspace(0., 1., count), np.linspace(0., 1., len(rows)))
            # Project closed cuffs and torso onto the pattern from either
            # side. A periodic coordinate avoids an interpolation seam.
            theta = u*2*pi*(count-1)/count
            if name in ("puff", "bell", "facing"):
                # Piecewise linear arc length keeps the marks narrow on the
                # outer edge. Mirror at two existing columns to close the UVs.
                u = abs(2.*((theta/(2*pi)+2./count) % 1.)-1.)
                sign = np.sign(points[:, 0].mean())
                u += sign*.093*np.sin(pi*u)*np.sin(pi*v+.45)
                v += sign*.046*np.sin(pi*v)*np.sin(3*pi*u+.5)
            elif name == "bodice":
                u = .5+points[:, 0]/292.
                v = (1426.-points[:, 1])/241.
            elif name in ("ribbon", "belt"):
                u = .5+.5*np.sin(theta)
            elif name == "bib":
                u = .5+points[:, 0]/204.
                v = (1426.-points[:, 1])/173.
            uv[ids] = chart(name, u, v)
            warp = np.gradient(rows, axis=0).reshape(-1, 3)
            tangent[ids, :3] = unit(np.cross(warp, n[ids]))
    return uv, tangent, f


def fabric_view(payload):
    """Reference the 25D position and normal streams. Only append changed data."""
    doc, buffers = read_source(TOON / (dress.DRESS+".gltf"))
    pattern = dress.pattern()

    def stream(prim, key, array, check=False):
        indices = key == "indices"
        index = prim[key] if indices else prim["attributes"][key]
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        values = np.asarray(array, dtype="<u4" if indices else "<f4")
        if indices:
            values = values.ravel()
        kind = "SCALAR" if indices else "VEC"+str(values.shape[1])
        if (acc["type"] != kind or acc["componentType"] != (5125 if indices else 5126)
                or acc.get("byteOffset", 0) or "byteStride" in view):
            raise ValueError(f"Expected packed {key} stream in {dress.DRESS}")
        if check:
            pos = view["byteOffset"]
            if (acc["count"] != len(values) or
                    buffers[view["buffer"]][pos:pos+view["byteLength"]] != values.tobytes()):
                raise ValueError("Stage 25D pattern changed. Regenerate its assets before 25E.")
        else:
            view.update(buffer=len(buffers), byteOffset=len(payload), byteLength=values.nbytes)
            acc["count"] = len(values)
            payload.extend(values.tobytes())

    for mesh, (color, p, f, _, _, n) in zip(doc["meshes"], pattern.merged(), strict=True):
        if mesh["name"] != dress.DRESS+"_"+color:
            raise ValueError("Unexpected Stage 25D swatch order")
        if color in CUTS:
            prim, = mesh["primitives"]
            stream(prim, "POSITION", p/1000, check=True)
            stream(prim, "NORMAL", n, check=True)
            stream(prim, "indices", f, check=True)
            uv, tangent, faces = drape(color, pattern.groups[color], p, f, n)
            stream(prim, "TEXCOORD_0", uv)
            stream(prim, "TANGENT", tangent)
            if color in OLD_STARS:
                stream(prim, "indices", faces)
    return doc


def fabric_materials():
    definition = read_json(MATERIALS / "ToonFabric.materialdef")
    changes = {
        "Navy": {13: .64, 14: .24},
        "Ivory": {0: [.695, .62, .845], 1: [.96, .79, .93], 2: [1., .98, 1.],
                  3: .84, 4: .45, 5: .096, 6: .056, 7: .024, 9: .83,
                  10: .84, 11: [.902, .840, .900], 12: [1., .98, .95], 13: .87, 14: .22},
        "Lining": {0: [.53, .44, .76], 1: [.82, .65, .89], 2: [.96, .91, 1.],
                   3: .84, 4: .44, 5: .09, 6: .049, 7: .028, 9: .87,
                   10: .56, 11: [.72, .63, .856], 12: [.93, .84, .95], 13: .81, 14: .36},
        "Violet": {0: [.55, .42, .76], 1: [.74, .56, .94], 2: [1., .86, 1.],
                   4: .46, 5: .074, 6: .144, 7: .047, 9: .59,
                   10: .79, 11: [.34, .204, .711], 12: [.72, .47, .945], 13: .76, 14: .31},
    }
    for color, values in changes.items():
        mat = fit.swatch("Navy")
        mat["definition"] = URI+"Materials/ToonFabric.materialdef"
        mat["resources"] = {"customTexture0": URI+"Textures/"+FOLDS}
        params = definition["defaults"]["valueParameters"].copy()
        for slot, value in values.items():
            params[str(slot)] = [*value, 1.] if isinstance(value, list) else [value]*4
        mat["valueParameters"] = params
        write_json(MATERIALS / ("Fabric"+color+".material"), mat)
    crystal = read_json(MATERIALS / "ToonStarCrystal.material")
    crystal["resources"]["baseColorTexture"] = URI+"Textures/DressPearl_LUT.png"
    crystal["valueParameters"].update({"0": [.61, .58, .84, 1.], "6": [.084]*4, "11": [.78, .71, .957, 1.]})
    write_json(MATERIALS / "FabricCrystal.material", crystal)
    Image.fromarray(fold_masks()).save(TOON / "Textures" / FOLDS)


def jewellery():
    """Keep the collar pin. Hang a prism from it and pin the lower clasp to the sash."""
    g = dress.Dress()
    start = np.array([0., 1413., 62.])
    dress.chain(g, lambda u: start+u[:, None]*[0., -39., 31.], 5, 7.9, 1.17)
    # A narrow dark flange under the setting keeps the light bezel distinct
    # from the ivory bib at full-body scale. Use the existing outer loop.
    dress.plaque(g, [0, 1346, 114], [25, 40], 5, (0, .73, 1), point=.46, stud=17)
    rim = g.groups["Filigree"][-1][0].reshape(3, 8, 3)[0]
    radial = rim-rim.mean(0)
    g.cloth("Ink", [rim+radial*.078-[0, .92, .53], rim+radial*.065-[0, .29, .13], rim], 5, reverse=True)
    sash = tuple(a[0] for a in fit.trunk(np.array([1230.])))
    dress.plaque(g, [0, 1230, 161], [21, 24], sash, (0, -.13, 1), point=.49, stud=17)
    dress.plaque(g, [0, 1197, 154], [10, 14], sash, (0, -.36, 1), point=.63, pendant=True)
    return g


def brooch_view(scene, rig, payload, credit):
    g = jewellery()
    doc = fit.new_document(BROOCH, credit)
    weights, entries = bytearray(), []
    for i, (color, p, f, j, w, n) in enumerate(g.merged()):
        name = BROOCH+"_"+color
        prim = fit.append_mesh(doc, name, {
            "name": name, "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": [*dress.COLORS[color], 1.],
                                     "metallicFactor": .22, "roughnessFactor": .42},
        })
        if color == "Prism":
            # Discontinuous pearl hues on either side of each polished edge.
            # Split just the crystal fans, leaving the metal bezel continuous.
            ids = f.ravel()
            p, j, w, n = (a[ids] for a in (p, j, w, n))
            f = np.arange(len(p)).reshape(-1, 3)
            edge = np.array([.55, .89, .63, .92, .245, .34, .81, .24])
            ramp_uv = np.column_stack((edge, edge, edge+.11*(1.-edge)))
            uv = np.column_stack((np.tile(ramp_uv.ravel(), len(p)//24), np.full(len(p), .5)))
        else:
            uv = p[:, :2]/2000+[.5, 0.]
        entries.append(fit.write_streams(doc, prim, payload, weights, 0, name, p, f, j, w, n, uv))
        override = dress.material(color, i, name)
        override["sourceId"] = "brooch"
        if color == "Prism":
            override["materialAsset"]["uri"] = URI+"Materials/FabricCrystal.material"
        scene["materials"].append(override)
    (TOON / (BROOCH+".mcskin.bin")).write_bytes(weights)
    rig["sources"].append({"sourceId": "brooch", "skinBinary": fit.SOURCE+BROOCH+".mcskin.bin",
                           "meshes": entries})
    scene["sources"].insert(-1, {"id": "brooch", "path": fit.SOURCE+BROOCH+".gltf"})
    return doc


def build():
    preset = read_json(GEMINI / (dress.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (dress.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (dress.NAME+".mcrig.json"))
    outfit, = (s for s in scene["sources"] if s["id"] == "outfit")
    outfit["path"] = fit.SOURCE+FABRIC+".gltf"
    for material in scene["materials"]:
        if material["sourceId"] == "outfit":
            color = material["sourceName"].removeprefix(dress.DRESS+"_")
            if color in CUTS:
                material["materialAsset"]["uri"] = URI+"Materials/Fabric"+color+".material"
    payload = bytearray()
    cloth = fabric_view(payload)
    brooch = brooch_view(scene, rig, payload, cloth["asset"]["copyright"])
    (TOON / (FABRIC+".bin")).write_bytes(payload)
    for name, doc in ((FABRIC, cloth), (BROOCH, brooch)):
        doc["buffers"].append({"uri": FABRIC+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonFabric.py"
        write_json(TOON / (name+".gltf"), doc)
    fabric_materials()
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25E / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
