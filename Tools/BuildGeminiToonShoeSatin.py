"""Stage 25Q. Turn the ankle bows in real cloth and glaze the instep bands.

Bind-pose millimetres. Reuse the 25P pins, gold piping, rigid shoe seats
and calf/foot blend. A single small wardrobe layer carries the satin cuts.
"""

from math import pi

import numpy as np
from PIL import Image

import BuildGeminiToonBodice as bodice
import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonFootwear as shoe
import BuildGeminiToonRibbon as ribbon
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, SOURCE, TOON, read_json, write_json
from BuildGeminiToonShape import bell, ramp


NAME = "GeminiToonFit_25Q"
SATIN = "GeminiToonShoeSatin"
ATLAS = "ShoeSatin_Folds.png"
# 25D panel IDs. Remove the old thin faces, edge strips and returns
# together. The metal studs and both star settings stay in the base draw.
CUTS = {
    "Navy": range(24, 32),
    "Violet": (20, 21, 22, 24, 25, 26),
    "Ink": (23, 24, 25, 26, 33, 34, 35, 36),
    "Iris": (5, 6, 7, 8),
}


def knot(sign, across, height, depth):
    # Follow the turned setting in the 25P ankle frame, including its tilt.
    out = depth+2.5-.26*across
    return np.stack((sign*(225.+.64*across+.768*out), 117.+height,
                     42.-.768*across+.64*out), axis=-1)


def faced(g, cloth, lining, binding, tile, reverse):
    """Sew a closed ribbon, splitting normals and UVs at the four cut edges."""
    def panel(rows, chart, flip):
        u, v = np.meshgrid(np.linspace(0., 1., rows.shape[1]), np.linspace(0., 1., len(rows)))
        g.panel("Navy", rows, binding, reverse=flip)
        g.uvs["Navy"][-1] = fabric.chart(chart, u, v)

    panel(cloth, tile, reverse)
    panel(lining, "facing", not reverse)
    for i, flip in ((0, reverse), (-1, not reverse)):
        panel(np.stack((cloth[:, i], lining[:, i])), "wrap", flip)
        panel(np.stack((cloth[i], lining[i])), "wrap", not flip)


def loop(g, sign, side, binding):
    # Run from the pin over two pressed ridges, around a half-circle
    # and back under the pin. The inner arc has its own smaller radius.
    u = np.linspace(-1., 1., 17)[None, :]
    leg = np.linspace(0., 1., 11)
    t = np.r_[leg, np.ones(5), leg[::-1]][:, None]
    turn = np.r_[np.zeros(10), np.linspace(0., pi, 7), np.full(10, pi)][:, None]
    height = (6.5+(24.+2.*side)*t)*u + (13.+6.*side)*t
    height += 2.6*np.sin(pi*t)*(.8+u)
    reach = 3.+t*(48.+10.*side-6.*u*u+1.8*u)
    radius = 2.6+5.4*t+4.2*np.sin(pi*t)**2
    pinch = 2.7*bell(u, .35-.12*t, .32)-3.3*bell(u, -.12-.17*t, .19)
    center = 2.9+2.8*np.sin(pi*t)**2+(.13+.87*t)*pinch
    center += t*(3.-2.8*u*u+1.9*side)

    # Leave the visible facets of the mounted star clear of the folds.
    reveal = ramp(14., 26., reach)
    center = 2.9+reveal*(center-2.9)
    radius = 2.6+reveal*(radius-2.6)

    # Draw the back fold down to the cuff on the top of the stud.
    under = ramp(24., 8., reach)*ramp(-1.8, .6, height)*ramp(.55*pi, .88*pi, turn)

    def surface(inset):
        radius_mm = radius-inset
        a = side*(reach+radius_mm*np.sin(turn))
        d = center+radius_mm*np.cos(turn)-14.5*under
        return knot(sign, a, height, d)

    faced(g, surface(0.), surface(2.15), binding, "bow", sign*side < 0)


def tail(g, sign, side, binding):
    u, t = np.meshgrid(np.linspace(-1., 1., 17), np.linspace(0., 1., 13))
    # Layer the two tails behind the loop. V cuts and off-centre folds
    # open out towards the free ends without changing the stud position.
    a = side*(4.1+(32.+4.*side)*t-1.6*np.sin(pi*t))+(3.3+11.4*t)*u
    h = -2.-(65.+10.*side)*t + 8.5*t**3*(1.-abs(u)) + 2.2*u*t
    d = -4.4+(30.-2.*side)*ramp(.25, .90, t)+.9*np.sin(pi*t)
    d += t*(2.3*np.cos(pi*u)+side*2.8*u)
    front = knot(sign, a, h, d)
    back = knot(sign, a, h, d-1.9)
    faced(g, front, back, binding, "streamer", sign < 0)


def pattern(old):
    g = ribbon.Ribbon()
    g.label = SATIN
    for sign, first, strap in ((1, 24, 20), (-1, 28, 24)):
        _, _, joints, weights, _ = old["Navy"][first]
        binding = (joints[0], weights[0])
        for side in (-1, 1):
            loop(g, sign, side, binding)
            tail(g, sign, side, binding)
        # Retain the original sampled arch, even the stitches under the
        # gold lips. Measure across the band from the inside of each foot.
        p, f, j, w, n = old["Violet"][strap]
        u, v = np.meshgrid(np.linspace(0., 1., 37), (0., 8./23., 17./23., 1.))
        uv = fabric.chart("ribbon", u if sign > 0 else 1.-u, v)
        g.add("Violet", p, f, (j, w), n, uv=uv)
    return g


def folds():
    """Shadow, satin bounce and broken thread glints for ToonFabric."""
    size, pad = fabric.TILE, fabric.PAD
    v, u = (np.indices((size, size))+.5-pad)/(size-2*pad)
    out = np.zeros((4*size, 4*size, 3), dtype=np.uint8)

    def paint(chart, shadow, bounce, glint):
        y, x = divmod(fabric.TILES.index(chart), 4)
        mask = np.stack((shadow, bounce, glint), axis=-1)
        out[y*size:(y+1)*size, x*size:(x+1)*size] = np.rint(255.*np.clip(mask, 0., 1.))

    # The loop UV follows the actual fold. The last three eighths of the
    # swatch are the darker return underneath the outward-facing band.
    x = 2.*u-1.
    span = 2.6*np.minimum(v, 1.-v)
    ridge = x+.12*span
    crease = x+.12+.17*span
    roll = v+.018*x
    shadow = .74*ramp(.29, .04, v)+.46*ramp(.54, .70, v)+.63*bell(crease, 0., .18)
    shadow += .35*bell(ridge, .67, .14)
    bounce = (1.01*bell(ridge, .36, .193)+.86*bell(crease, -.47, .124))*bell(v, .26, .18)
    bounce += .88*bell(roll, .46, .042)+.26*bell(abs(x), .94, .075)
    glint = .84*bell(ridge, .46, .068)*bell(v, .28, .082)
    glint += .85*bell(roll, .425, .018)*(.27+.73*bell(x, .44, .38))
    shadow += .63*bell(roll, .389, .023)+.55*bell(roll, .58, .041)
    bounce += .45*bell(abs(x), .927, .056)*ramp(.13, .23, v)
    paint("bow", shadow, bounce, glint)

    wave = x+.18*np.sin(4.*v)
    shadow = .88*ramp(.58, .12, v)+.43*bell(wave, -.31, .18)
    bounce = .79*bell(wave, .13, .27)*bell(v, .61, .41)+.32*bell(abs(x), .94, .083)
    bounce += 1.15*bell(v, .865, .046)
    paint("streamer", shadow, bounce, .97*bell(v, .84, .024)+.23*bell(wave, .29, .055))
    paint("wrap", .16+.64*v, .81*bell(v, .27, .37), .27*bell(v, .16, .17))
    paint("facing", .82+.16*bell(x, 0., .5), .24*bell(abs(x), .87, .24), .05*bell(v, .5, .21))

    # Cross-grain lilac reflection over the arch, interrupted at the
    # recessed pin and rolled down before either gold border.
    s = u+.047*(v-.5)+.012*np.sin(pi*v)
    edge = abs(2.*v-1.)
    socket = bell(u, .5, .096)*bell(v, .53, .43)
    shadow = .86*ramp(.29, .06, np.minimum(u, 1.-u))+.58*socket+.56*ramp(.76, 1., edge)
    bounce = .96*bell(s, .34, .092)+.82*bell(s, .657, .114)+.34*bell(s, .805, .048)
    glint = 1.16*bell(s, .321, .027)+.86*bell(s, .701, .036)+.56*bell(s, .38, .012)
    glint *= .44+.56*bell(v, .47, .34)
    glint += .55*bell(edge, .78, .072)*bell(u, .5, .32)
    paint("ribbon", shadow, bounce*(1.-socket), glint)
    return out


def materials():
    Image.fromarray(folds()).save(TOON / "Textures" / ATLAS)
    for color, file, cloth, reflection in (
        ("Navy", "SatinLoop", [.094, .076, .242], [.462, .355, .802]),
        ("Violet", "SatinInstep", [.298, .175, .64], [.762, .606, .981]),
    ):
        mat = read_json(fabric.MATERIALS / ("Fabric"+color+".material"))
        mat["resources"]["customTexture0"] = fabric.URI+"Textures/"+ATLAS
        mat["valueParameters"].update({
            "0": [.34, .30, .57, 1.], "6": [.108]*4, "9": [.53]*4, "10": [.9]*4,
            "11": [*cloth, 1.], "12": [*reflection, 1.], "13": [.94]*4, "14": [.79]*4,
        })
        write_json(fabric.MATERIALS / (file+".material"), mat)


def build():
    preset = read_json(GEMINI / (shoe.NAME+".lookdev_preset.json"))
    base = ROOT / preset["wardrobe"]["outfitScenePath"]
    scene = read_json(base)
    rig = read_json(SCENES / (shoe.NAME+".mcrig.json"))
    old = dress.pattern().groups
    payload = bytearray()
    layer, = (s for s in scene["sources"] if s["id"] == "outfit")
    retained = bodice.cut_view(SCENES / layer["path"], old, CUTS, payload)
    layer["path"] = SOURCE+SATIN+"Base.gltf"
    satin = ribbon.garment_view(scene, rig, payload, retained["asset"]["copyright"], pattern(old),
                                "shoeSatin", {"Navy": "SatinLoop", "Violet": "SatinInstep"})
    (TOON / (SATIN+".bin")).write_bytes(payload)
    for name, doc in ((SATIN+"Base", retained), (SATIN, satin)):
        doc["buffers"].append({"uri": SATIN+".bin", "byteLength": len(payload)})
        doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonShoeSatin.py"
        write_json(TOON / (name+".gltf"), doc)
    materials()
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25Q / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
