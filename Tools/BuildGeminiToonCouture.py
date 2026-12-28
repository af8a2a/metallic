"""Stage 25G. Tailored halter, pleated bib, openwork lace and split platforms.

Work in bind-pose mm on the fitted 47% pattern. Retain the 25F ribbons,
brooch and body, including the original pivots and animation clips.
"""

from math import pi

import numpy as np
from PIL import Image

import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonOutfit as fit
import BuildGeminiToonRibbon as ribbon
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, blend, read_json, write_json, xyz
from BuildGeminiToonShape import ramp


NAME = "GeminiToonFit_25G"
COUTURE = "GeminiToonCouture"
BASE = COUTURE + "Base"
# Indices in the 25D pattern, in addition to the pieces retired in 25F.
RECUT = {
    "Navy": (2, 3), "Ivory": (2, 24), "Lining": (11,),  # halter, bib and bottom ruffle
    "Ink": (16, 17), "Iris": (4,), "Violet": (18,),    # tread, upper, platform and welt
}


MARKS = "Couture_Folds.png"
PAD = fabric.PAD / fabric.TILE
TILES = ("halter", "bib", "lace", "cap")


def chart(name, u, v):
    tile = TILES.index(name)
    xy = np.column_stack((u.ravel(), v.ravel()))
    return (PAD+(1-2*PAD)*xy+[tile % 2, tile // 2])/2


def tailoring():
    """Paint the fold, bounce and glint channels of four fitted swatches."""
    size = fabric.TILE
    v, u = ((np.indices((size, size))+.5)/size-PAD)/(1.-2*PAD)
    tiles = {name: np.zeros((3, size, size)) for name in TILES}

    def dart(layer, a, b, width, intensity, bend=0.):
        dx, dy = b[0]-a[0], b[1]-a[1]
        t = np.clip(((u-a[0])*dx+(v-a[1])*dy)/(dx*dx+dy*dy), 0., 1.)
        distance = ((u-a[0])*dy-(v-a[1])*dx)/np.hypot(dx, dy) + 4*bend*t*(1.-t)
        w = width*np.minimum(t/.32, (1.-t)/.68)
        mark = ramp(0., .003+.37*w, w-abs(distance))
        np.maximum(layer, intensity*mark, out=layer)

    # The facing narrows into the pin at the neck and flares into a
    # diagonal bias fold below the corner of the pale diamond.
    red, green, blue = tiles["halter"]
    original_v = v
    v = v/.7
    red[:] = .52*(1.-ramp(.13, .27, u)) + .34*ramp(.72, .91, u)
    red[:] += .43*(1.-ramp(.14, .26, v))
    green[:] = .26*np.exp(-((u-.51+.13*v)/.33)**2)
    dart(green, (.33, .15), (.61, .52), .14, .79, -.07)
    dart(blue, (.37, .20), (.51, .35), .036, .45, -.021)
    dart(red, (.86, .49), (.48, .25), .14, .61, .03)
    # Below the bib the side seams meet the 25E bodice. Reuse its
    # pattern at the original scale, including the bounce and glint.
    v = original_v
    masks = fabric.fold_masks().reshape(4, size, 4, size, 3)
    row, col = divmod(fabric.TILES.index("bodice"), 4)
    lower = masks[row, :, col].transpose(2, 0, 1)/255.
    lower[2] *= .24/.64
    seam = v > .365
    tiles["halter"][:, seam] = lower[:, seam]

    # Paired tucks stop before the star. Keep a soft contact shadow
    # behind the jump rings and the projecting lower point of the stone.
    red, green, blue = tiles["bib"]
    x = 2.*abs(u-.5)
    red[:] = .52*ramp(.81, .94, x) + .30*(1.-ramp(.14, .42, v))
    red[:] += .70*(1.-ramp(.18, .32, abs(x-.034)+1.15*abs(v-.528)))
    red[:] += .33*(1.-ramp(.01, .08, x))*ramp(.22, .33, v)*(1.-ramp(.33, .50, v))
    green[:] = .27*(1.-ramp(.42, .76, x))
    for side in (-1., 1.):
        def point(x, y):
            return .5+.5*side*x, y
        dart(red, point(.95, .50), point(.35, .73), .034, .90, -.010*side)
        dart(green, point(.93, .50), point(.26, .69), .058, .73, .009*side)
        dart(red, point(.97, .43), point(.36, .28), .027, .68)
        dart(green, point(.74, .24), point(.60, .46), .079, .80)
        dart(red, point(.78, .28), point(.88, .58), .013, .72, .015*side)
    dart(red, (.55, .58), (.49, .82), .034, .68, -.02)

    # Gathered edging. The shorter marks register with the 48 eyelets.
    red, green, blue = tiles["lace"]
    phase = 2*pi*48*u+pi
    red[:] = .53*(1.-ramp(.11, .60, v)) + .45*ramp(.04, .80, np.cos(phase-.55*v))
    # An embroidered arch and a short highlight follow each scallop.
    cord = v-(.47+.11*np.cos(phase))
    red[:] += .54*(1.-ramp(.005, .056, abs(cord-.034)))
    red[:] += .25*ramp(.51, .86, v)
    green[:] = .61*ramp(.08, .82, -np.cos(phase-.68*v))
    blue[:] = .81*(1.-ramp(.012, .045, abs(cord+.017)))
    blue[:] += .78*ramp(.60, .97, -np.cos(phase))*ramp(.69, .93, v)

    # A single reflection on the polished vamp breaks at the sides.
    red, green, blue = tiles["cap"]
    arc = v-.54*(u-.5)**2
    red[:] = .66*ramp(.62, .95, arc) + .49*ramp(.35, .50, abs(u-.5))
    green[:] = .40*np.exp(-((arc-.40)/.25)**2)
    dart(green, (.09, .46), (.83, .39), .096, .99, -.095)
    dart(blue, (.17, .40), (.37, .33), .048, .98, -.013)
    dart(blue, (.40, .32), (.47, .31), .025, .85)
    dart(blue, (.81, .42), (.89, .49), .044, .86)
    dart(blue, (.06, .82), (.50, .75), .016, .66, -.034)
    atlas = np.stack(list(tiles.values())).reshape(2, 2, 3, size, size)
    packed = atlas.transpose(0, 3, 1, 4, 2).reshape(2*size, 2*size, 3)
    return np.rint(255*np.clip(packed, 0., 1.)).astype(np.uint8)


def materials():
    Image.fromarray(tailoring()).save(TOON / "Textures" / MARKS)
    adjustments = {
        "Navy": {"14": [.64]*4},
        "Ivory": {"10": [.92]*4, "11": [.867, .805, .894, 1.], "13": [.78]*4},
    }
    result = {}
    for color, params in adjustments.items():
        mat = read_json(fabric.MATERIALS / ("Fabric"+color+".material"))
        mat["resources"]["customTexture0"] = fabric.URI+"Textures/"+MARKS
        mat["valueParameters"].update(params)
        result[color] = "Couture"+color
        write_json(fabric.MATERIALS / (result[color]+".material"), mat)
    return result


def swatches(g, points, tile, u, v, bands, *, reverse=False):
    """Cut the front on the chest bone, sharing the seams between adjacent strips."""
    first = 0
    for color, last in bands:
        section = np.s_[:, first:last+1]
        g.panel(color, points[section], 5, reverse=reverse)
        if color in ("Navy", "Ivory"):
            g.uvs[color][-1] = chart(tile, u[section], v[section])
        elif color in ("Violet", "Lining"):
            g.uvs[color][-1] = fabric.chart("plain", u[section], v[section])
        first = last


def halter(g, old):
    # Each 25F strap shares nine landmarks with the ivory bib. Work from
    # the inside out so that the two shoulders use mirrored tailoring.
    for sign, index in ((-1, 2), (1, 3)):
        strip = old["Navy"][index][0].reshape(9, 17, 3)[:, ::sign]
        u, v = np.meshgrid(np.linspace(0., 1., 17), np.arange(9))
        x, y, z = np.moveaxis(strip, 2, 0)
        shoulder = 1.-ramp(3., 6., v)
        # Bound outer edge and a recessed channel along the facing. The
        # bottom half disappears into the original dark bodice.
        relief = np.interp(u, [0., .125, .25, .57, .81, .94, 1.], [0., .8, 3., 4.6, 1.8, 2.5, 0.])
        relief *= (.26+.74*shoulder)*ramp(0., 1., v)*(1.-ramp(5., 8., v))
        relief += 1.5*np.sin(pi*u)**2*np.sin(pi*(v-1.)/3.)*shoulder
        # Leave clearance for shoulder rotation along the bound armhole.
        relief += 2.8*ramp(.80, 1., u)*ramp(.25, 1.9, v)*(1.-ramp(4., 5., v))
        cloth = xyz(x+sign*.28*relief, y+.23*relief, z+relief)
        # Keep the narrow topstitch off the much wider lower pattern.
        bands = (("Ink", 1), ("Lining", 2), ("Navy", 14), ("Violet", 15), ("Ink", 16))
        swatches(g, cloth[:5], "halter", u[:5], v[:5]*.35/4, bands, reverse=sign<0)
        swatches(g, cloth[4:], "halter", .5+x[4:]/292., (1426.-y[4:])/241.,
                 (("Navy", 16),), reverse=sign<0)

    # Keep both centre tips, the bead chain and the socket under the
    # centre star. Shape two mirrored darts into the side of the bib.
    bib = old["Ivory"][2][0].reshape(9, 17, 3)
    x, y, z = np.moveaxis(bib, 2, 0)
    u, v = np.meshgrid(np.linspace(-1., 1., 17), np.arange(9))
    span = np.sin(v*pi/8)**1.5
    edge = np.interp(abs(u), [0., .25, .5, .625, .75, .875, 1.], [0., 0., 2.8, .4, 4.8, 1.65, 0.])
    relief = edge*span
    panel = xyz(x, y+.56*relief, z+relief)
    swatches(g, panel, "bib", .5+.5*u, v/8,
             (("Lining", 1), ("Ivory", 15), ("Lining", 16)))


def lace(g, old):
    """Scallop the last flounce, with an open eyelet in each repeat."""
    p, faces, j, w, _ = old["Ivory"][24]
    # The existing fan goes from 144 to 288 intervals. Its upper seam
    # must still meet both the pleats and the lilac band, even in motion.
    ridge = slice(145, 434)
    hem = slice(434, 723)
    a = np.linspace(-pi, pi, 289)
    outward = xyz(np.sin(a), 0., np.cos(a))
    top = p[ridge] + xyz(0, 7.6, 0)
    crest = np.vstack((p[:145], top))
    fan = faces[(faces < len(crest)).all(axis=1)]
    uv = np.vstack([chart("lace", np.linspace(0., 1., n), np.full(n, v))
                    for n, v in ((145, 0.), (289, .59))])
    g.add("Ivory", crest, fan, (j[:434], w[:434]), uv=uv)

    # Six intervals around each scallop. Reserve only the four centre
    # intervals for the eyelet and stitch the sides back into the cloth.
    phase = (np.arange(len(a))+3) % 6
    scallop = np.sin(pi*phase/6)**.86
    # Keep the back under the streamers and let the front drop a
    # little further below the apron point.
    forward = ramp(-112., 95., p[hem, 2])
    reach = .5+1.4*forward+3.85*forward*scallop
    drop = (6.3+4.4*forward)*scallop-5.3
    drop += 5.*np.exp(-(a/.24)**2)
    hemline = p[hem] + reach[:, None]*outward - xyz(0., drop, 0.)
    eye = np.array([0., 0., .68, 1., .68, 0.])[phase]
    t = np.array([np.zeros_like(eye), .38-.12*eye, .38+.26*eye,
                  np.full_like(eye, .83), np.ones_like(eye)])
    points = blend(top, hemline, t[..., None])
    points[1:3] += .58*outward
    weights = blend(w[ridge], w[hem], t[..., None])
    u = np.broadcast_to((a+pi)/(2*pi), t.shape)
    uv = chart("lace", u, .59+.41*t)
    border = fabric.chart("flounce", u, .59+.41*t)
    ids = np.arange(t.size).reshape(t.shape)
    # The upper and lower lips meet at the corners of each opening.
    ids[2, eye == 0] = ids[1, eye == 0]
    index = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[:-1, 1:],
                      ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]), axis=2)
    index = index.reshape(4, -1, 3)
    for color, part in (("Ivory", [0, 2]), ("Lining", [3])):
        keep, f = np.unique(index[part], return_inverse=True)
        g.add(color, points.reshape(-1, 3)[keep], f.reshape(-1, 3),
              (j[ridge][keep%len(a)], weights.reshape(-1, 4)[keep]),
              uv=(uv if color == "Ivory" else border)[keep])
    # Turn a nearly horizontal lip. A steep return folds through the
    # binding when the skirt swings forward on the walk cycle.
    lip = hemline - 2.15*outward + xyz(0., .20, 0.)
    g.panel("Ivory", [hemline, lip], (np.tile(j[hem], (2, 1)), np.tile(w[hem], (2, 1))))
    g.uvs["Ivory"][-1] = np.tile(uv[-len(a):], (2, 1))

    # The lace stands free of a second, shorter flounce. Its lining is
    # visible through the eyelets and follows the same animated gathers.
    lining = hemline - 3.15*outward + xyz(0., 2.2+.18*scallop, 0.)
    back = np.stack((top, blend(top, lining, .5)-.48*outward, lining))
    binding = np.vstack((w[ridge], .5*(w[ridge]+w[hem]), w[hem]))
    u, v = np.meshgrid((a+pi)/(2*pi), [.59, .79, 1.])
    # The lower part of the collar chart is a smooth lilac shadow ramp.
    g.cut("Lining", back, (np.tile(j[hem], (3, 1)), binding), "collar", u, v)


def heel_lift(z):
    return 19.*(1.-ramp(-18., 72., z))


def fitted_boot(old):
    """Raise the rear seam along the original shell, below the ankle bow."""
    p, f, j, w, n = old["Ink"][17]
    boot = p.copy().reshape(2, 26, 97, 3)
    rings = boot[:, 1:9]
    step = np.arange(8)[:, None]
    pitch = rings[0, 1, 0, 1]-rings[0, 0, 0, 1]
    z = rings[:, :1, :, 2]
    rise = heel_lift(z)/pitch
    # Compress the first few rings below the bow and leave its sockets in place.
    t = 1.+step+np.maximum(0., rise-.68*step)
    lo = t.astype(int)
    points = np.take_along_axis(boot, lo[..., None], axis=1)
    following = np.take_along_axis(boot, (lo+1)[..., None], axis=1)
    rings[:] = blend(points, following, (t-lo)[..., None])
    return boot.reshape(-1, 3), f, j, w, n


def midsole(g, rows, foot):
    """Split the pearl platform at the arch along a slanted, recessed insert."""
    # Two mirrored half rings. Take one interval off the opening at
    # each step toward the welt to give the platform a sloped back.
    half = np.arange(33)
    grid = np.arange(4)[:, None]*64
    patch = np.stack((grid+half, grid+(-half)%64))
    a, b = patch[:, :-1, :-1], patch[:, :-1, 1:]
    c, d = patch[:, 1:, :-1], patch[:, 1:, 1:]
    faces = np.stack((a, b, c, b, d, c), axis=-1).reshape(2, -1, 3)
    faces[1] = faces[1, :, ::-1]
    col = np.minimum(faces%64, 64-faces%64)
    edge = np.array([17, 17, 16, 15])[faces//64]
    inside = ((col >= 11) & (col <= edge)).all(axis=2)
    points = np.vstack(rows)
    for color, take in (("Iris", ~inside), ("Violet", inside)):
        ids, f = np.unique(faces[take], return_inverse=True)
        p = points[ids]
        if color == "Iris":
            # Separate glints on the toe and the heel, following their curves.
            x, y, z = p.T
            toe = np.exp(-((abs(x)-172+.12*(y-20))/26)**2)
            flank = np.exp(-((z+13)/24)**2) + .90*np.exp(-((z-130)/34)**2)
            tint = .29+.59*toe+.58*flank*(1.-toe)-.05*np.cos(.107*y)
            tint += .052*np.exp(-((abs(x)-176.)/7.)**2)
            uv = np.column_stack((tint, np.full(len(x), .5)))
        else:
            uv = fabric.chart("collar", p[:, 2]/95., np.full(len(p), .92))
        g.add(color, p, f.reshape(-1, 3), foot, uv=uv)


def platform(g, old, boot, foot):
    """Loft one shoe from the original contact ring up to the existing upper."""
    def rings(color, i):
        p, _, j, _, _ = old[color][i]
        return p[j[:, 0] == foot].reshape(3, 65, 3)[:, :-1]

    _, ground, bevel = rings("Ink", 16)
    _, mid, rim = rings("Iris", 4)
    _, welt, join = rings("Violet", 18)
    # Both sides of each section share the same Z coordinate. Pull up
    # the waist of the sole while retaining the original toe and heel.
    lift = xyz(0., heel_lift(join[:, 2]), 0.)
    rim, welt, join = rim+lift, welt+lift, join+lift
    z = ground[:, 2]
    arch = ramp(-2., 17., z)*(1.-ramp(40., 79., z))
    tangent = np.roll(mid, -1, axis=0)-np.roll(mid, 1, axis=0)
    outward = fit.unit(xyz(-tangent[:, 2], 0., tangent[:, 0]))
    rise = xyz(0., 21.*arch, 0.)
    floor = ground+rise
    # Bridge the left and right contact edges. Collapse the first and
    # last quads to single triangles at the heel and toe centre lines.
    left = np.arange(32)
    right = (-left) % 64
    bed = np.stack((left, right, left+1, left+1, right, (right-1)%64), axis=1)
    g.add("Ink", floor, bed.reshape(-1, 3)[1:-1], foot)

    tread = bevel+rise
    seat = tread+xyz(0, 1.7, 0)+1.2*outward
    lower = seat+xyz(0, 1.65, 0)+1.3*outward
    waist = mid+.68*rise+.41*lift+(2.1-5.3*arch)[:, None]*outward
    top = rim+outward*1.6
    g.cloth("Ink", [floor, tread, seat], foot, reverse=True)
    midsole(g, [seat, lower, waist, top], foot)
    crease = blend(rim, welt, .34) + .25*outward
    piping = blend(rim, welt, .62) + 2.45*outward
    g.cloth("Ink", [top, crease], foot, reverse=True)
    g.cloth("Filigree", [crease, piping], foot, reverse=True)
    lip = join+5.35*outward
    g.cloth("Violet", [piping, welt+4.8*outward, lip], foot, reverse=True)
    g.uvs["Violet"][-1] = np.full((3*len(welt), 2), .125)

    # Sew two intervals of the welt to three of the upper. The first
    # exposed boot ring becomes the shared top edge of the bevel.
    p, _, j, _, _ = boot
    upper_edge = p[j[:, 0] == foot][:194].reshape(2, 97, 3)[1, :-1]
    k = np.arange(32)
    a, b, c = 2*k, 2*k+1, (2*k+2)%64
    s = 64+3*k
    t = 64+(3*k+3)%96
    bridge = np.column_stack((a, b, s+1, a, s+1, s, b, s+2, s+1, b, c, t, b, t, s+2))
    g.add("Ink", np.vstack((lip, upper_edge)), bridge.reshape(-1, 3), foot)


def upper(g, boot):
    """Cut curved toe caps out of the fitted boots, preserving the strap seats."""
    p, f, j, w, normal = boot
    # The two shoes use identical 97-column rings. Split the shell along
    # existing edges so that no second surface lies on top of the leather.
    row, col = np.divmod(f % (26*97), 97)
    exposed = row.min(1) > 0
    front = (row.max(1) <= 6) & (col.min(1) >= 33) & (col.max(1) <= 63)
    for color, take in (("Ink", ~front), ("Navy", front)):
        ids, triangles = np.unique(f[exposed & take], return_inverse=True)
        uv = None
        shell = p[ids]
        if color == "Navy":
            row, col = np.divmod(ids % (26*97), 97)
            uv = chart("cap", (col-33)/30, (6.-row)/5)
            bevel = ramp(0., 2., 15-abs(col-48))*ramp(1., 3., row)
            bevel *= 1.-ramp(4., 6., row)
            shell += (1.9*bevel*ramp(118., 140., shell[:, 2]))[:, None]*normal[ids]
        g.add(color, shell, triangles.reshape(-1, 3), (j[ids], w[ids]), normal[ids], uv=uv)


def pattern(old):
    g = ribbon.Ribbon()
    g.label = COUTURE
    halter(g, old)
    lace(g, old)
    boot = fitted_boot(old)
    for foot in (18, 22):
        platform(g, old, boot, foot)
    upper(g, boot)
    return g


def build():
    preset = read_json(GEMINI / (ribbon.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (ribbon.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (ribbon.NAME+".mcrig.json"))
    outfit, = (s for s in scene["sources"] if s["id"] == "outfit")
    outfit["path"] = fit.SOURCE+BASE+".gltf"
    old = dress.pattern().groups
    replaced = ribbon.REPLACED.copy()
    for color, parts in RECUT.items():
        replaced[color] = replaced.get(color, ()) + parts
    payload = bytearray()
    base = ribbon.base_view(payload, old, replaced)
    garment = ribbon.garment_view(scene, rig, payload, base["asset"]["copyright"], pattern(old),
                                  "couture", materials())
    (TOON / (COUTURE+".bin")).write_bytes(payload)
    for name, doc in ((BASE, base), (COUTURE, garment)):
        doc["buffers"].append({"uri": COUTURE+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonCouture.py"
        write_json(TOON / (name+".gltf"), doc)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25G / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
