"""Stage 25O. Shape the legs and regather the ankle warmers in the 25N stance.

The two glTF views share their original indices and native skin streams.
Dimensions are in bind-pose millimetres except at the glTF boundary.
"""

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

import BuildGeminiToonDress as dress
import BuildGeminiToonFabric as fabric
import BuildGeminiToonPleats as pleats
import BuildGeminiToonShape as shape
import BuildGeminiToonStance as stance
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, SOURCE, TOON, blend, circle, read_json, unit, write_json
from BuildGeminiToonShape import bell, ramp


NAME = "GeminiToonFit_25O"
LEGS = "GeminiToonLegs"
# Centre of the fitted 25B cross sections, from shin to lower thigh.
AXIS = PchipInterpolator([275, 350, 400, 450, 500, 525, 550, 600, 650, 700],
                         [[166, -6], [160, -5], [155, -4], [150, -1], [142, 5],
                          [134, 14], [128, 19], [120, 25], [116, 25], [111, 26]])


def section(p):
    x, y, z = p.T
    cx, cz = AXIS(y).T
    return x-np.sign(x)*cx, z-cz, ramp(275., 365., y)*ramp(687., 610., y)


def silhouette(p):
    x, y, _ = p.T
    dx, dz, fade = section(p)
    knee = bell(y, 520., 44.)
    calf = bell(y, 451., 48.)
    taper = .082*knee+.128*bell(y, 346., 80.)-.012*calf
    q = p.copy()
    # Narrow behind the kneecap and let the calf swell slightly higher on the outside.
    q[:, 0] += fade*(np.sign(x)*(1.1*calf-.5*knee)-dx*taper)
    q[:, 2] += fade*(2.6*knee*ramp(4., 36., dz)-dz*(.061*knee+.083*bell(y, 355., 73.)))
    return q


def reproject(tangent, normal):
    t = tangent[:, :3]
    t[:] = unit(t-normal*np.sum(normal*t, axis=1, keepdims=True))


def legs(streams):
    pos, normal, tangent = (streams[k] for k in ("POSITION", "NORMAL", "TANGENT"))
    region = (pos[:, 1] > .275) & (pos[:, 1] < .687)
    p = pos[region]*1000.
    n, t = shape.frame(silhouette, p, normal[region], tangent[region])
    dx, dz, fade = section(p)
    # Broaden the lit plane of the shin. Keep a short plane below the patella
    # and a little of the original modelling at the rear of the bend.
    y = p[:, 1]
    front = ramp(-20., 30., dz)
    slope = .15-.29*bell(y, 500., 13.)+.14*bell(y, 538., 20.)
    painted = unit(np.column_stack((dx*(.96-.26*front), 40.*slope, dz+8.*front)))
    n = unit(blend(n, painted, (fade*(.28+.47*front))[:, None]))
    reproject(t, n)
    pos[region], normal[region], tangent[region] = silhouette(p)*.001, n, t


def knee_tint():
    """Soft coral wash and a short under-plane on the two original body UV islands."""
    size = 1024
    v, u = (np.indices((size, size))+.5)/size
    bent = u > .38
    u = np.where(bent, u, .761061-u)
    x, y = (u-.518)*1000., (v-.7135)*1000.
    rose = bell(x, 1., 19.)*bell(y+.22*x, 1., 8.5)
    edge = bell(x, 3., 10.)*bell(y+.14*x-.015*x*x, 6., 1.7)
    hollow = bell(x, 76., 13.)*bell(y+.2*(x-76.), -3., 4.)
    shade = (rose+.74*edge+.66*hollow)*np.where(bent, 1., .72)
    rgb = 255.-shade[..., None]*[3., 23., 19.]
    return np.rint(rgb).astype(np.uint8)


# Fold crests have separate normals on their two sides. Both copies must
# follow the same curve, with a shared UV at each duplicated edge.
ROW = np.concatenate([np.arange(i, j+1) for i, j in
                      ((0, 1), (1, 3), (3, 7), (7, 11), (11, 15), (15, 19))])


def gather(p, sign):
    rows = p.reshape(-1, 64, 3)
    a = circle(64)
    s, c = np.sin(a), np.cos(a)
    y = rows[..., 1]
    r = ROW[:, None]
    # Tilt successive tucks in opposite directions and compress the lower
    # two towards the ankle. Pin the cuff, outer star clasp and boot seam.
    mount = ramp(.28, .66, abs(np.sin((a-.78)*.5)))
    # Space the returns by height, since the narrow edge rings are far
    # closer together than the spans carrying the drape between crests.
    phase = .39*sign
    anchors = [1, 3, 7, 11, 15, 18]
    axis = np.array([0., .4, 2.9, 5.1, 8.5, 9.])[:, None]
    swing = np.array([0., 7., 1., 0., .5, 0.])[:, None]
    lift = swing+4.6*np.sin(a+axis+phase)+2.4*np.sin(2*a-axis+phase)
    lift += 1.4*np.cos(3*a+.22*np.array(anchors)[:, None])
    lift *= np.stack([np.zeros_like(a), mount, .67+.33*mount, np.ones_like(a),
                      np.full_like(a, .45), np.zeros_like(a)])
    heights = y[np.searchsorted(ROW, anchors)]
    for col in range(64):
        y[:, col] += np.interp(-y[:, col], -heights[:, col], lift[:, col])

    weight = ramp(1., 3., r)*ramp(18., 13., r)*blend(mount, 1., ramp(5., 9., r))
    phase += np.interp(r, anchors, axis.ravel())
    pinch = 2.5+2.7*bell(r, 9., 4.)
    ridge = np.interp(r, [1, 3, 5, 7, 9, 11, 13, 15, 17], [0, 4, 0, 3, 0, 2, 0, 3, 0])
    shape_delta = weight*(ridge*ramp(-.35, .89, np.cos(2*a+phase))-pinch+.6*np.sin(a+phase))
    rows[..., 0] += sign*s*shape_delta
    rows[..., 2] += .64*c*shape_delta


def warmers(streams):
    pos, normal, tangent, uv = (streams[k] for k in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"))
    columns = len(ROW)*64
    for side, sign in enumerate((1, -1)):
        original = dress.Dress()
        dress.gaiter(original, sign, 17 if sign > 0 else 21)
        cut = original.groups["Ivory"]
        start = len(pos)-(2-side)*columns
        region = slice(start, start+columns)
        pattern = np.vstack([p for p, *_ in cut])
        if not np.array_equal((pattern/1000.).astype("<f4"), pos[region]):
            raise ValueError("Unexpected fitted gaiter order in the 25N ivory draw")
        gather(pattern, sign)
        offset = 0
        for p, faces, *_ in cut:
            ids = slice(start+offset, start+offset+len(p))
            panel = pattern[offset:offset+len(p)]
            offset += len(p)
            a, b, c = panel[faces].transpose(1, 0, 2)
            area = np.cross(b-a, c-a)
            n = np.zeros_like(panel)
            for corner in faces.T:
                np.add.at(n, corner, area)
            normal[ids] = unit(n)
        pos[region] = pattern*.001
        reproject(tangent[region], normal[region])
        u = .5+np.arcsin(np.sin(circle(64)))/np.pi
        u, v = np.meshgrid(u, ROW/19.)
        uv[region] = fabric.chart("puff" if sign > 0 else "facing", u, v)


def folds(sign):
    """In pattern coordinates the four split crests sit at rows 3, 7, 11 and 15."""
    size = fabric.TILE
    v, u = (np.indices((size, size))+.5-fabric.PAD)/(size-2*fabric.PAD)
    row = v*19.
    valley = .42*bell(row, 1.12, .35)
    light = .68+.3*bell(row, .52, .55)
    glint = .53*bell(row, .27, .16)
    for i, center in enumerate((.32, .71, .26, .60)):
        x = u-center-.096*sign*(-1)**i
        y = row-(3.+4*i)
        # Break the underside shadow before the pleat fades into the next.
        cut = ramp(.45, .06, abs(x))
        valley += 1.15*cut*bell(y, .82-.54*x, .8*cut+.15)
        wedge = ramp(.29, .01, abs(x-.11))
        valley += .86*wedge*ramp(.13+.5*wedge, .04, abs(y-1.55-4.5*x))
        light += .77*bell(y, -.53+2.1*x, .67)*bell(x, .03, .24)
        glint += .9*bell(y, -.25+4.2*x, .26)*bell(x, -.03, .16)
    # An oblique dart in the long upper panel and a short counter-fold.
    dart = row-2.32+sign*.14-1.26*(u-.48)
    taper = ramp(.29, .03, abs(u-.60))
    valley += .82*taper*ramp(.15*taper+.04, .09*taper, abs(dart))
    valley += .61*bell(row-1.3-2.7*(u-.20), 0., .11)*bell(u, .27, .128)
    light += .79*bell(dart, -.22, .18)*bell(u, .53, .20)
    valley += .57*bell(row+5.*u, 11., .34)*bell(u, .50, .16)
    valley += .56*bell(row-3.6*u, 12.2, .29)*bell(u, .36, .20)
    valley += .64*bell(row+5.8*u, 19.7, .36)*bell(u, .56, .22)
    light *= 1.-ramp(.04, .56, valley)
    channels = np.stack((valley, light, glint), axis=-1)
    return np.rint(np.minimum(channels, 1.)*255.).astype(np.uint8)


def materials(scene):
    # The retained petticoat uses the pleats tile. The sleeve cuts moved to
    # dedicated draws in 25K, leaving two free tiles for the warmers.
    sheet = pleats.atlas()
    for tile, sign in (("puff", 1), ("facing", -1)):
        row, col = divmod(fabric.TILES.index(tile), 4)
        t = fabric.TILE
        sheet[row*t:(row+1)*t, col*t:(col+1)*t] = folds(sign)
    for source, index, name, slot, texture in (
            ("main", 0, "LegSkin", "baseColorTexture", knee_tint()),
            ("outfit", 1, "GaiterIvory", "customTexture0", sheet)):
        draw, = (m for m in scene["materials"] if m["sourceId"] == source and m["materialIndex"] == index)
        uri = draw["materialAsset"]["uri"]
        mat = read_json(TOON / uri.removeprefix(fabric.URI))
        path = "Textures/"+name+".png"
        Image.fromarray(texture).save(TOON / path)
        mat.setdefault("resources", {})[slot] = fabric.URI+path
        write_json(fabric.MATERIALS / (name+".material"), mat)
        draw["materialAsset"]["uri"] = fabric.URI+"Materials/"+name+".material"


def edit_mesh(doc, buffers, payload, mesh_name, edit, *, update_uv=True):
    """Edit one draw in a glTF view, keeping all index and skin offsets intact."""
    mesh, = (m for m in doc["meshes"] if m["name"] == mesh_name)
    prim, = mesh["primitives"]
    streams = {}
    for key, index in prim["attributes"].items():
        if key == "TEXCOORD_0" and not update_uv:
            continue
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        width = {"POSITION": 3, "NORMAL": 3, "TANGENT": 4, "TEXCOORD_0": 2}[key]
        count = acc["count"]*width
        if (acc["componentType"] != 5126 or acc["type"] != f"VEC{width}" or "sparse" in acc
                or acc.get("byteOffset", 0) or "byteStride" in view or view["byteLength"] != 4*count):
            raise ValueError(f"Expected a packed {key} stream on {mesh_name}")
        data = np.frombuffer(buffers[view["buffer"]], "<f4", count, view.get("byteOffset", 0))
        streams[key] = data.reshape(-1, width).astype(float)
    edit(streams)
    for key, array in streams.items():
        acc = doc["accessors"][prim["attributes"][key]]
        view = doc["bufferViews"][acc["bufferView"]]
        stream = array.astype("<f4")
        if not np.isfinite(stream).all():
            raise ValueError(f"Invalid {key} on {mesh_name}")
        if key == "POSITION":
            acc.update(min=stream.min(axis=0).tolist(), max=stream.max(axis=0).tolist())
        view.update(buffer=len(buffers), byteOffset=len(payload))
        payload.extend(stream.tobytes())


def fit_view(scene, payload, source, mesh_name, name, edit):
    layer, = (s for s in scene["sources"] if s["id"] == source)
    doc, buffers = shape.read_source(SCENES / layer["path"])
    edit_mesh(doc, buffers, payload, mesh_name, edit, update_uv=source != "main")
    doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonLegs.py"
    layer["path"] = SOURCE+name+".gltf"
    return doc


def build():
    preset = read_json(GEMINI / (stance.NAME+".lookdev_preset.json"))
    base = ROOT / preset["wardrobe"]["outfitScenePath"]
    scene = read_json(base)
    rig = read_json(base.with_name(base.name.removesuffix(".metallic_scene.json")+".mcrig.json"))
    payload = bytearray()
    body = fit_view(scene, payload, "main", "Gemini_Body", LEGS, legs)
    socks = fit_view(scene, payload, "outfit", "GeminiToonDress_Ivory", LEGS+"Dress", warmers)
    for name, doc in ((LEGS, body), (LEGS+"Dress", socks)):
        doc["buffers"].append({"uri": LEGS+".bin", "byteLength": len(payload)})
        write_json(TOON / (name+".gltf"), doc)
    (TOON / (LEGS+".bin")).write_bytes(payload)
    materials(scene)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25O / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
