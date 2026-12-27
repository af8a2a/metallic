"""Stage 25P. Round the toe box, glaze the platforms and gather the ankle ribbons.

Work in bind-pose millimetres on the two 25O clothing views. The shared
foot and calf weights, toe contacts and all triangle indices stay in place.
"""

from functools import partial

import numpy as np
from PIL import Image

import BuildGeminiToonCouture as couture
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonLegs as legs
import BuildGeminiToonPleats as pleats
import BuildGeminiToonShape as shape
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, SOURCE, TOON, read_json, write_json
from BuildGeminiToonShape import bell, ramp


NAME = "GeminiToonFit_25P"
FOOTWEAR = "GeminiToonFootwear"
ATLAS = "Footwear_Folds.png"
PEARL = "Platform_Pearl.png"


def deform(streams, take, transform):
    pos, n, t = (streams[k] for k in ("POSITION", "NORMAL", "TANGENT"))
    p = pos[take]*1000.
    n[take], t[take] = shape.frame(transform, p, n[take], t[take])
    pos[take] = transform(p)*.001


def dome(p):
    x, y, z = p.T
    # Start ahead of the strap piping. Round the toe across the last,
    # keeping the lower welt and the edge of the contact patch stationary.
    dx = abs(x)-(173.+.05*(z-120.))
    toe = ramp(138., 155., z)
    top = ramp(49., 82., y)
    side = ramp(15., 51., y)
    q = p.copy()
    q[:, 0] += np.sign(x)*dx*toe*(.139*side-.19*top)
    arch = ramp(49., 75., y)*(1.-.42*ramp(70., 82., y))
    q[:, 1] += toe*arch*(4.3+5.4*bell(dx, 0., 31.))
    q[:, 2] += toe*(1.6*bell(y, 64., 10.)-2.1*top-.0029*side*dx**2)
    return q


def platform_uv(p):
    # Unwrap at the break in the outer arch. Both halves of the toe
    # meet at u=.75 and both halves of the heel at u=.25.
    x, y, z = p.T
    dx = abs(x)-(170.+.06*(z-70.))
    u = (.75+np.arctan2(2.55*dx, z-34.)/(2.*np.pi)) % 1.
    arch = ramp(-2., 17., z)*ramp(79., 40., z)
    floor = 6.7+21.*arch
    rim = 39.56+couture.heel_lift(z)
    return np.column_stack((u, .06+.88*(rim-y)/(rim-floor)))


def boot(streams, color):
    p = streams["POSITION"]
    shoe = p[:, 1] < .21
    if color == "Iris":
        streams["TEXCOORD_0"][:] = platform_uv(p*1000.)
    elif color == "Navy":
        # Move the 25G toe panel to an unused tile in the shoe atlas.
        uv = streams["TEXCOORD_0"]
        u, v = ((2.*uv[shoe]-1.-couture.PAD)/(1.-2.*couture.PAD)).T
        uv[shoe] = fabric.chart("collar", u, v)
    deform(streams, shoe & (p[:, 2] > .138) & (p[:, 1] > .005), dome)


def ribbon(p):
    # Work in the knot's basis and leave the stud seated in the shoe.
    x, y, z = p.T
    dx, h, dz = abs(x)-225., y-117., z-42.
    a = .64*dx-.768*dz
    d = .768*dx+.64*dz
    span = abs(a)
    drop = ramp(-24., -49., h)
    height = h-.24*a
    corners = ramp(12., 36., abs(height))
    fan = ramp(-29., -9., h)
    curl = ramp(24., 57., span)
    across = -np.sign(a)*(fan*curl*12.*corners+3.8*drop)
    # Turn the front loop away from the vamp and let the free ends hang
    # below the knot at slightly different lengths.
    out = 2.5+12.*drop-.26*a
    q = p.copy()
    q[:, 0] += np.sign(x)*(.64*across+.768*out)
    q[:, 1] += fan*curl*corners*(.15*height)-drop*(10.+.06*a)
    q[:, 2] += -.768*across+.64*out
    seat = (span < 5.) & (d < -13.)
    q[seat] = p[seat]
    return q


def ankle_bow(streams, pieces):
    # The bow spans several material slots, including the contrasting
    # tips of the tails. Their 48/52 attachment is unique below the cuff.
    p = streams["POSITION"]
    pos = np.vstack([part[0] for part in pieces])
    weights = np.vstack([part[3] for part in pieces])
    take = (pos[:, 1] < 180.) & np.isclose(weights[:, 0], .48) & np.isclose(weights[:, 1], .52)
    if not np.array_equal(p[take], (pos[take]/1000.).astype("<f4")):
        raise ValueError("The fitted ankle bow no longer matches the 25D pattern")
    deform(streams, take, ribbon)


def loft(p):
    # Inflate the fabric above each return. Pin it at the star clasp,
    # cuff and lower facing so the shoe still seats underneath the sock.
    x, y, z = p.T
    dx, dz = abs(x)-np.interp(y, [135., 220., 350.], [168., 168., 159.]), z+5.
    angle = np.arctan2(dx, dz)
    free = ramp(131., 173., y)*ramp(348., 296., y)
    free *= 1.-ramp(211., 273., y)*ramp(.52, .23, abs(np.sin(.5*(angle-.78))))
    turn = y+6.*np.sin(2.*angle+.4*np.sign(x))
    roll = 4.5*bell(turn, 293., 23.)+5.*bell(turn, 241., 22.)+4.5*bell(turn, 187., 18.)
    swell = free*(3.5+1.36*roll+.85*np.sin(3.*angle+.052*y))
    q = p.copy()
    q[:, 0] += swell*np.sign(x)*np.sin(angle)
    q[:, 2] += swell*np.cos(angle)
    return q


def socks(streams):
    y = streams["POSITION"][:, 1]
    deform(streams, (y > .131) & (y < .348), loft)


def pearl():
    """Lay long, cool reflections and short warm edges over the rolled platform."""
    v, u = (np.indices((128, 1024))+.5)/np.array([128., 1024.])[:, None, None]
    stops = [0., .12, .19, .245, .32, .39, .5, .565, .65, .727, .77, .838, .895, 1.]
    colors = [[132, 107, 211], [125, 119, 232], [189, 152, 249], [146, 179, 255],
              [181, 161, 244], [112, 104, 211], [139, 125, 231], [164, 185, 254],
              [145, 115, 227], [196, 157, 247], [151, 192, 255], [186, 175, 255],
              [131, 121, 226], [132, 107, 211]]
    s = u+.007*(v-.47)+.004*np.sin(v*3.14)
    rgb = np.stack([np.interp(s, stops, channel) for channel in zip(*colors)], axis=-1)
    stripe = np.zeros_like(s)
    for center, width in ((.098, .017), (.163, .018), (.268, .024), (.341, .009), (.411, .021),
                          (.565, .024),
                          (.68, .006), (.748, .014), (.815, .021), (.884, .008)):
        stripe += .76*bell(s, center, width)+.24*bell(s, center-.006, .003)
    rgb += stripe[..., None]*[98., 93., 48.]
    rgb += 13.
    rgb *= (1.-.13*ramp(.70, .99, v)-.13*ramp(.20, .02, v))[..., None]
    rgb += 24.*bell(v, .11, .024)[..., None]
    return np.rint(np.minimum(rgb, 255.)).astype(np.uint8)


def swatches():
    """Repack only the panels still in use on the three cloth draws."""
    t, pad = fabric.TILE, fabric.PAD
    v, u = (np.indices((t, t))+.5-pad)/(t-2*pad)
    sheet = np.zeros((4*t, 4*t, 3), dtype=np.uint8)
    sheet[2*t:3*t, :3*t] = fabric.fold_masks()[2*t:3*t, :3*t]
    sheet[2*t:3*t, 3*t:] = pleats.atlas()[2*t:3*t, 3*t:]

    def tile(name, channels):
        row, col = divmod(fabric.TILES.index(name), 4)
        values = np.stack(channels, axis=-1)
        sheet[row*t:(row+1)*t, col*t:(col+1)*t] = np.rint(255.*np.clip(values, 0., 1.))

    # A broken, curved window reflection following the new toe dome.
    x = u-.5
    arc = v-.94*x*x
    shade = .71*ramp(.55, .95, arc)+.55*ramp(.32, .53, abs(x))
    bounce = .66*bell(arc, .33, .24)*bell(x, 0., .39)
    bounce += .58*bell(arc, .29, .086)*bell(x, -.08, .21)
    gleam = .98*bell(arc, .36, .044)*bell(x, -.16, .088)
    gleam += .88*bell(arc, .32, .035)*bell(x, -.021, .031)
    gleam += .53*bell(arc, .37, .059)*bell(x, .32, .052)
    gleam += .24*bell(arc, .72, .021)*bell(x, .03, .31)
    tile("collar", (shade, bounce, gleam))

    # The ankle ribbons have a separate UV tile from the waist bow.
    x = u-.5
    fan = x/(.34+.66*v)
    shade = .88*ramp(.40, .035, v)+.53*bell(fan, -.14, .094)
    bounce = 1.02*bell(fan, .18, .16)*bell(v, .55, .51)+.63*bell(fan, -.38, .11)
    gleam = .68*bell(fan, .34, .046)*bell(v, .64, .25)+.32*bell(v, .93, .026)
    tile("bow", (shade, bounce, gleam))
    for name, sign in (("puff", 1), ("facing", -1)):
        shade, bounce, fleck = np.moveaxis(legs.folds(sign)/255., -1, 0)
        tile(name, (shade*.85, .92*bounce+.32*(1.-shade), fleck*.86))
    return sheet


def ivory_light(mat):
    # Only the second atlas row belongs to the gaiters. Keep the first
    # (plain cloth) and third (underskirt) at their original exposure.
    definition = read_json(fabric.MATERIALS / "ToonFabric.materialdef")
    graph = definition["surfaceProgram"]
    nodes = graph["nodes"]
    nodes["row"] = {"op": "swizzle", "components": "yyyy", "args": [{"op": "uv"}]}
    nodes["distance"] = {"op": "abs", "args": [{"op": "sub", "args": [{"ref": "row"}, .375]}]}
    nodes["gaiter"] = {"op": "oneMinus", "args": [{"op": "smoothstep", "args": [.125, .13, {"ref": "distance"}]}]}
    nodes["cotton"] = {"op": "mul", "args": [{"ref": "gaiter"}, {"op": "oneMinus", "args": [{"ref": "shade"}]}]}
    graph["outputs"]["emissive"] = {"op": "mul", "args": [{"ref": "cotton"}, [.145, .138, .091, 0.]]}
    write_json(fabric.MATERIALS / "PlushIvory.materialdef", definition)
    mat["definition"] = fabric.URI+"Materials/PlushIvory.materialdef"


def materials(scene):
    Image.fromarray(swatches()).save(TOON / "Textures" / ATLAS)
    Image.fromarray(pearl()).save(TOON / "Textures" / PEARL)
    for mesh, name in (("GeminiToonDress_Ivory", "PlushIvory"), ("GeminiToonDress_Navy", "SatinBow"),
                       ("GeminiToonCouture_Navy", "PolishedToe"), ("GeminiToonCouture_Iris", "PearlPlatform")):
        draw, = (m for m in scene["materials"] if m["sourceName"] == mesh)
        asset = draw["materialAsset"]
        mat = read_json(TOON / asset["uri"].removeprefix(fabric.URI))
        params = mat["valueParameters"]
        if name == "PearlPlatform":
            mat["resources"]["baseColorTexture"] = fabric.URI+"Textures/"+PEARL
            params.update({"0": [.81, .77, .97, 1.], "4": [.30]*4, "6": [.092]*4, "9": [.46]*4})
        else:
            mat["resources"]["customTexture0"] = fabric.URI+"Textures/"+ATLAS
            if name == "PlushIvory":
                ivory_light(mat)
            elif name == "PolishedToe":
                params.update({"6": [.071]*4, "9": [.50]*4, "13": [.82]*4, "14": [.94]*4})
        write_json(fabric.MATERIALS / (name+".material"), mat)
        asset["uri"] = fabric.URI+"Materials/"+name+".material"


def build():
    preset = read_json(GEMINI / (legs.NAME+".lookdev_preset.json"))
    base = ROOT / preset["wardrobe"]["outfitScenePath"]
    scene = read_json(base)
    rig = read_json(base.with_name(base.name.removesuffix(".metallic_scene.json")+".mcrig.json"))
    old = dress.pattern().groups
    boots = {k: partial(boot, color=k) for k in ("Ink", "Violet", "Navy", "Iris", "Filigree")}
    trim = {k: partial(ankle_bow, pieces=old[k]) for k in ("Navy", "Violet", "Iris", "Ink", "Filigree", "Prism")}
    trim["Ivory"] = socks
    payload = bytearray()
    views = {}
    for source, prefix, name, panels in (("couture", couture.COUTURE, FOOTWEAR, boots),
                                         ("outfit", dress.DRESS, FOOTWEAR+"Dress", trim)):
        layer, = (s for s in scene["sources"] if s["id"] == source)
        doc, buffers = shape.read_source(SCENES / layer["path"])
        for color, edit in panels.items():
            change_uv = source == "couture" and color in ("Navy", "Iris")
            legs.edit_mesh(doc, buffers, payload, prefix+"_"+color, edit, update_uv=change_uv)
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonFootwear.py"
        layer["path"] = SOURCE+name+".gltf"
        views[name] = doc
    for name, doc in views.items():
        doc["buffers"].append({"uri": FOOTWEAR+".bin", "byteLength": len(payload)})
        write_json(TOON / (name+".gltf"), doc)
    (TOON / (FOOTWEAR+".bin")).write_bytes(payload)
    materials(scene)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25P / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
