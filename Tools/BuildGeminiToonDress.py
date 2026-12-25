"""Stage 25D costume for the 25C silhouette. Pattern coordinates are bind-pose mm."""

from math import pi

import numpy as np
from PIL import Image

import BuildGeminiToonOutfit as fit
import BuildGeminiToonShape as shape
import BuildGeminiToonSilhouette as flow
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, blend, circle, read_json, skin, unit, write_json, xyz
from BuildGeminiToonShape import ramp


NAME = "GeminiToonFit_25D"
DRESS = "GeminiToonDress"
# Keep the fitted three-colour palette. These are the shadow, facing,
# piping and shoe values, shared across the different garment sections.
SWATCH = {
    "Ink": [.040, .037, .117],
    "Lining": [.740, .666, .900],
    "Filigree": [.989, .839, .724],
    "Iris": [.404, .365, .867],
}
COLORS = fit.PALETTE | SWATCH | {"Prism": [.625, .548, .966]}


class Dress(fit.Pattern):
    """Each swatch shares one draw. Keep the prism UVs in piece order."""

    def __init__(self):
        super().__init__(DRESS)
        self.uvs = {"Prism": [], "Iris": []}

    def add(self, color, pos, faces, binding, normal=None, *, uv=None):
        # Pendants share the four influences at the tip of the ribbon.
        if isinstance(binding, tuple) and binding[0].ndim == 1:
            count = np.asarray(pos).size//3
            binding = tuple(np.tile(v, (count, 1)) for v in binding)
        super().add(color, pos, faces, binding, normal)
        if color == "Iris" and uv is None:  # uniform lilac trim
            uv = np.tile([.1, .5], (np.asarray(pos).size//3, 1))
        if color in self.uvs:
            self.uvs[color].append(uv)

    def panel(self, color, rows, binding, *, reverse=False):
        self.cloth(color, rows, binding, closed=False, reverse=reverse)


def fit_piece(color, piece):
    """Run the 25B fitting on the same float32 pattern coordinates as 25A."""
    p, f, j, w, n = piece
    p = (p / 1000).astype("<f4").astype(float)*1000
    transform = shape.deformation("GeminiToonOutfit_" + color)
    p0 = transform(p)
    # The original skin and upper garment keep their authored shading normals.
    axis = np.eye(3)[np.argmin(abs(n), axis=1)]
    tangent = np.column_stack((unit(np.cross(axis, n)), np.ones(len(n))))
    normal, _ = shape.frame(transform, p, n.astype("<f4").astype(float), tangent)
    return p0, f, j, w, normal


def base_cloth(dress, base):
    # Preserve the cropped top, gloves seam, lining, and fitted waist. Only
    # the two old central star shells are superseded by the faceted clasp.
    top, belt = fit.Pattern("Top"), fit.Pattern("Belt")
    fit.bodice(top, base)
    fit.belt(belt, base)
    for pattern in (top, belt):
        for color, pieces in pattern.groups.items():
            for i, item in enumerate(pieces):
                if pattern is belt and (color == "Violet" or (color == "Ivory" and i == 1)):
                    continue
                p, f, j, w, n = fit_piece(color, item)
                dress.add(color, p, f, (j, w), n)


def plaque(dress, center, radius, joint, facing=(0, 0, 1), *, point=.378, stud=0., pendant=False, anchor=None):
    """Four-point metal setting, raised bevel and eight cut crystal facets."""
    out = unit(np.asarray(facing, dtype=float))
    right = unit(np.cross([0., 1., 0.], out))
    up = np.cross(out, right)
    angle = circle(8)
    scale = np.where(np.arange(8) % 2, point, 1)
    rim = xyz(scale*np.cos(angle), scale*np.sin(angle), 0.)
    motif = radius[0]*rim[:, :1]*right + radius[1]*rim[:, 1:2]*up
    h = .22*radius[0]
    center = np.asarray(center)
    def row(factor, depth):
        return center + factor*motif + depth*h*out
    a = np.arange(8)
    b = (a+1) % 8
    fan = np.stack((a, b, np.full(8, 8)), axis=1)
    uv = np.vstack([.5 + .452*rim[:, :2]*[1, -1], [.5, .5]])
    if pendant:
        dress.add("Prism", np.vstack([row(.82, -.85), center-1.80*h*out]), fan[:, ::-1], joint, uv=uv)
        dress.cloth("Filigree", [row(.82, -.85), row(1.06, -.52)], joint, reverse=True)
    else:
        dress.add("Ink", np.vstack([row(1.06, -.52), center-1.10*h*out]), fan[:, ::-1], joint)
    dress.cloth("Filigree", [row(1.06, -.52), row(1., .06), row(.82, .27)], joint, reverse=True)
    if stud or anchor is not None:
        socket = .29*min(radius)*(np.cos(angle[:, None])*right + np.sin(angle[:, None])*up)
        mount = center-stud*out if anchor is None else np.asarray(anchor)
        dress.cloth("Ink", [center+socket, mount+socket], joint)
    dress.add("Prism", np.vstack([row(.82, .27), center+1.36*h*out]), fan, joint, uv=uv)


def link(dress, center, tangent, vertical, joint, radius, wire, tilt):
    """An elliptical chain link with alternating planes through the neighbours."""
    axis = unit(np.asarray(tangent, dtype=float))
    z = unit(np.cross(axis, vertical))
    y = np.cos(tilt)*np.cross(z, axis) + np.sin(tilt)*z
    normal = np.cross(axis, y)
    t = circle(12)[:, None]
    path = center + radius*(np.cos(t)*axis + .62*np.sin(t)*y)
    outward = unit(.62*np.cos(t)*axis + np.sin(t)*y)
    a = circle(5)[None, :, None]
    tube = path[:, None] + wire*(np.cos(a)*outward[:, None]+np.sin(a)*normal)
    ids = np.arange(60).reshape(12, 5)
    nxt = np.roll(ids, -1, axis=0)
    r, s = np.roll(ids, -1, axis=1), np.roll(nxt, -1, axis=1)
    f = np.stack([ids, nxt, r, r, nxt, s], axis=-1).reshape(-1, 3)
    dress.add("Filigree", tube, f, joint)


def chain(dress, line, joint, spacing=9., wire=1.25):
    knots = line(np.linspace(0., 1., 101))
    at = np.r_[0., np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    count = round(at[-1]/spacing)
    u = np.interp(np.linspace(0, at[-1], count+1), at, np.linspace(0., 1., len(at)))
    pts = line(u)
    for i, (p, q) in enumerate(zip(pts, pts[1:])):
        tangent = q-p
        vertical = [0, 1, 0] if abs(tangent[1]) < .91*np.linalg.norm(tangent) else [1, 0, 0]
        link(dress, (p+q)/2, tangent, vertical, joint, .63*at[-1]/count, wire, (i % 2-.5)*1.34)


def waist_jewels(dress):
    # The chain follows the convex front of the waistband. Its middle clears
    # the raised apron as the upper thigh swings forward.
    plaque(dress, [0, 1089, 130], [27, 34], 4, (0, .39, 1), stud=22)
    for sign in (-1, 1):
        plaque(dress, [sign*124, 1059, 112], [18, 23], 2, (.71*sign, .56, 1), anchor=(123*sign, 1059, 79))
    def swag(u):
        v = 2*u-1
        return xyz(124*v, 1052-86*(1-v*v), 197-56*v*v-25*v**8)
    chain(dress, swag, 2, 10, 1.48)
    # A shorter, offset fall is visible over the light panel on the right.
    def drop(u):
        return xyz(126+22*u, 1053-75*u, 116+50*u+11*np.sin(pi*u))
    chain(dress, drop, 2)
    plaque(dress, [149, 961, 170], [27, 36], 2, (.38, .23, 1), pendant=True)
    # One tilted jump ring bridges the depth difference between the two tips.
    link(dress, [151.5, 921.5, 178.2], [1, -10, 4.7], [1, 0, 0], 2, 5., 1.21, .29)
    plaque(dress, [153, 905, 183], [7, 14], 2, (.38, .23, 1), pendant=True)
    plaque(dress, [0, 1053, -205], [46, 51], 2, (0, 0, -1), stud=20)


def sleeves(dress):
    # Preserve the original shoulder and elbow rings. The cuff folds fan out
    # from the elbow, then turn at the contrast piping into a lighter facing.
    source = fit.Pattern("Sleeves")
    fit.sleeves(source)
    a = circle(56)
    for side, (sign, bone) in enumerate(((1, 9), (-1, 13))):
        def rings(color, piece):
            items = source.groups[color]
            p, _, _, w, _ = fit_piece(color, items[len(items)//2*side+piece])
            return p.reshape(-1, len(a), 3), w[::len(a), 1]

        def sew(color, rows, forearm=1., inside=False):
            w = np.broadcast_to(np.array(forearm)[:, None] if np.ndim(forearm) else forearm, (len(rows), len(a)))
            binding = skin(w.size, (bone, 1-w.ravel()), (bone+1, w.ravel()))
            dress.cloth(color, rows, binding, reverse=(sign > 0) != inside)

        def pleat(ring, k, reach, gathers=False):
            radial = unit(ring - ring.mean(axis=0))
            if gathers:
                rise = 1.9*np.sin(9*a+.45*k) + .72*np.cos(15*a-k)
                return ring + reach*(radial*rise[:, None] + xyz(0, 1.75*np.sin(9*a+k), 0))
            # Reduce depth towards the palm and the back of the elbow.
            factor = .11+.89*ramp(-8, 99, ring[:, 2])
            phase = 5*a + .47*np.cos(3*a) + .68*k
            ridge = np.cos(phase) - .21*np.sin(2*phase+.9) + .28*np.cos(8*a-.7*k)
            shift = xyz(sign*.39*np.sin(phase), -.72*np.sin(phase+.8), .15*np.cos(phase))
            return ring + reach*factor[:, None]*(radial*ridge[:, None] + shift)

        cuff, _ = rings("Violet", 0)
        puff, _ = rings("Ivory", 0)
        band, _ = rings("Navy", 0)
        cap = [pleat(p, k*.28, amt, True) for k, (p, amt) in enumerate(zip(cuff, (.03, .79, 1, .85, .55)))]
        sew("Lining", cap[:3], 0.)
        sew("Violet", cap[2:], 0.)
        sew("Ivory", [cap[-1], pleat(puff[1], 1.2, .89, True), pleat(puff[2], 1.45, .61, True), puff[3]], 0.)
        sew("Iris", band[:2], 0.)
        sew("Ink", band[1:], 0.)
        plaque(dress, [sign*296, 1233, 47], [15, 22], bone, (.25*sign, .21, 1))

        bell, mix = rings("Navy", 1)
        trim, _ = rings("Violet", 1)
        lip, _ = rings("Ivory", 1)
        inside, _ = rings("Ivory", 2)
        dark, _ = rings("Navy", 2)
        outside = [pleat(p, i/6, amplitude) for i, (p, amplitude) in
                   enumerate(zip(bell, (0, 1.1, 3.7, 5.8, 7.9, 7.1, 5.2)))]
        sew("Navy", outside, mix)
        outer = pleat(trim[-1], 1.1, 5.1)
        seam = blend(outside[-1], outer, .58)
        sew("Ink", [outside[-1], seam])
        sew("Filigree", [seam, blend(outside[-1], outer, .77)])
        sew("Navy", [blend(outside[-1], outer, .77), outer])
        roll = pleat(lip[1], 1.12, 5.1)
        return_edge = pleat(lip[2], 1.08, 4.6)
        sew("Violet", [outer, roll])
        sew("Lining", [roll, return_edge])

        # The inner white cloth is turned under at an uneven, pointed edge.
        drift = 3.4*np.cos(9*a+.3) + 1.9*np.sin(13*a)
        point = pleat(lip[-1], 1.3, 6.3) + xyz(sign*.51*drift, -.69*drift, .41*drift)
        def cuff_edge(start, inside=False):
            # Short zig-zag at the contrast seam of the inset white facing.
            turn = blend(start, point, .73)
            trim = blend(start, point, .785)
            sew("Ivory", [start, turn], inside=inside)
            sew("Lining", [turn, trim], inside=inside)
            sew("Ivory", [trim, point], inside=inside)
        cuff_edge(return_edge)
        facing = pleat(inside[0], .77, 4.1)
        inner_start = dark[0] - 6.2*ramp(.14, .66, np.sin(a))[:, None]*unit(dark[0]-dark[0].mean(0))
        sew("Ink", [inner_start, facing], inside=True)
        inner = pleat(inside[1], 1., 4.5)
        fold = pleat(inside[2], 1.08, 5.4)
        sew("Lining", [facing, inner, fold], inside=True)
        cuff_edge(fold, inside=True)

        # Hang the little star from the lowest corner of the turned cuff.
        anchor = point[np.argmin(point[:, 1])]
        down = np.array([-3.*sign, -21., 12.])
        chain(dress, lambda u: anchor+u[:, None]*down, bone+1, 8.5)
        plaque(dress, anchor+down+[0., -14., 0.], [12, 18], bone+1, (.35*sign, 0, 1), pendant=True)


def flounce(points):
    """Deep flutes below the smooth waistband, breaking into finer gathers."""
    x, y, z = points.T
    a = np.arctan2(.83*x, z-12)
    f = 18*a + .65*np.sin(5*a)
    t = ramp(0, 1, (1025-y)/208)
    hem = ramp(0, 1, (890-y)/77)
    relief = 4.6*(np.cos(f)-.43*np.cos(2*f+.35))
    gathers = 4.7*np.sin(35*a+.36*np.cos(5*a)) + 1.9*np.sin(46*a+1.1)
    # Leave the fitted front point and its overlap with the navy panel.
    guard = 1-.79*ramp(112, 162, z)*(1-ramp(861, 906, y))
    bias = .62+.38*np.sin(a-.31)**2
    push = t*relief*bias*guard + hem*gathers
    drop = hem*(3.9*np.cos(35*a+.62) - 3.1*np.sin(23*a))*ramp(2, 37, abs(x))
    ease = .09+.91*ramp(-90., 45., z)
    ease *= 1-.46*ramp(193., 259., abs(x))
    return points + ease[:, None]*xyz(push*np.sin(a), drop, push*np.cos(a))


def angle_inset(parts):
    """Broaden the lilac return towards the short corner of the apron.

    Move its common seam in the 41-column pattern. Resample the two hem
    bands and their skin weights on exactly the same lower edge.
    """
    main, side = parts["Navy"][0], parts["Violet"][12]
    for stream in (0, 3):  # positions and weights, all on joints 2, 68, 71
        left = main[stream].reshape(6, 38, -1)
        right = side[stream].reshape(6, 4, -1)
        def cut(row, corner):
            at = np.arange(41)
            u = np.interp(at, [0, 24, 37, 40], [0, 24, corner, 40])
            return np.column_stack([np.interp(u, at, coord) for coord in row.T])
        bottom = 31.5
        for i, corner in ((4, 32.), (5, bottom)):
            row = cut(np.vstack((left[i], right[i, 1:])), corner)
            left[i], right[i] = row[:38], row[37:]
        for color, piece in (("Ivory", 2), ("Navy", 1)):
            for row in parts[color][piece][stream].reshape(2, 41, -1):
                row[:] = cut(row, bottom)


def skirt(dress):
    # Retain the fan, inset and back knot of the 47% pattern. Keep the
    # native flounce weights across all material borders.
    parts = flow.skirt().groups
    angle_inset(parts)
    for color, pieces in parts.items():
        for i, (p, f, j, w, n) in enumerate(pieces):
            if (color == "Ivory" and (i == 9 or i >= 11)) or (color == "Violet" and (i == 11 or i >= 14)):
                continue  # Replaced by the set stones.
            swatch = color
            if (color == "Ivory" and i in (0, 1, 5, 6)) or (color == "Violet" and i == 0):
                p = flounce(p)
                if color == "Violet":
                    swatch = "Iris"
                if color == "Ivory" and i == 1:
                    # The flounce below is a continuation of this facing.
                    # End here so its underside never cuts through the folds.
                    size = len(p)//2
                    p, j, w = p[:size], j[:size], w[:size]
                    f = f[(f < size).all(axis=1)]
                    swatch = "Lining"
            elif (color == "Navy" and i < 2) or (color, i) in (("Violet", 12), ("Ivory", 2)):
                # One shallow return across the solid front of the wrap.
                x, y, z = p.T
                q = np.arctan2(x, z)
                p = p + xyz(0, 0, ramp(0, 1, (1030-y)/184)*(2.5*np.sin(10*q+.43)+2.7))
                if color == "Violet":
                    swatch = "Iris"
            elif color == "Navy" and i in (2, 3):
                # A biased valley terminates above the split side panels.
                x, y, z = p.T
                v = np.tile(np.linspace(0, 1, 27), len(p)//27)
                crease = 6*np.sin(3*pi*v+.46)*ramp(0, 1, (820-y)/141)
                p = p + xyz(np.sign(x)*crease, 0, -.42*crease)
            dress.add(swatch, p, f, (j, w))

    # Gather a fine outer flounce at the bottom seam, with an alternating
    # lip and a short underturn. The lower edge carries the original weights.
    p, _, j, w, _ = parts["Ivory"][1]
    rings = flounce(p).reshape(4, 145, 3)
    seam = rings[1]
    a = np.linspace(-pi, pi, 145)
    axis = xyz(np.sin(a), 0, np.cos(a))
    gather = np.sin(36*a+.56*np.cos(5*a))
    reach = ((7.5+4.3*gather)*(.20+.80*ramp(-98, 60, seam[:, 2])))[:, None]
    lower = rings[-1] + axis*reach
    lower[:, 1] += (2.3*np.cos(36*a-.4) + 2.3*np.sin(19*a+.6))*ramp(-118, 10, seam[:, 2]) - 3.
    lower[:, 1] -= 2.*np.exp(-(a/.13)**2)

    def scallop(row, amount=0.):
        # Double the angular resolution. Round only the exposed
        # gathers and use simple midpoints between skin samples.
        ring = row[:-1]
        forward, behind = np.roll(ring, -1, axis=0), np.roll(ring, 1, axis=0)
        even = blend(ring, (forward+behind)/2, amount)
        odd = (ring+forward)/2
        return np.vstack((np.stack((even, odd), axis=1).reshape(-1, row.shape[1]), even[0]))

    end = scallop(lower, .38)
    ridge = scallop(rings[2]+.81*axis*reach, .25)
    lip = scallop(lower + xyz(0, 2., 0) - np.minimum(.56*reach, 3.5)*axis, .38)
    sj, sw = j.reshape(4, 145, 4), w.reshape(4, 145, 4)
    mid, bottom = scallop(sw[2]), scallop(sw[3])
    # Fan three triangles out of each original edge. Retain both seam
    # vertices and their weights without a T-junction on a moving fold.
    k = np.arange(len(seam)-1)
    r = len(seam)+2*k
    fan = np.column_stack((k,r,r+1, k,r+1,k+1, k+1,r+1,r+2))
    u = len(seam)+np.arange(len(end)-1)
    v = u+len(end)
    strip = np.column_stack((u,v,u+1, u+1,v,v+1))
    faces = np.vstack((fan.reshape(-1, 3), strip.reshape(-1, 3)))
    bottom_joints = np.repeat(sj[-1, :1], len(end), axis=0)
    dress.add("Ivory", np.vstack((seam, ridge, end)), faces,
              (np.vstack((sj[1], bottom_joints, bottom_joints)), np.vstack((sw[1], mid, bottom))))
    dress.panel("Lining", [end, lip], (np.tile(bottom_joints, (2, 1)), np.tile(bottom, (2, 1))))

    # Jewellery is sewn to each fishtail corner. The chain and crystal share
    # its attachment transform even at the back of a stride.
    for sign, panel in ((1, 6), (-1, 9)):
        p, _, j, w, _ = parts["Navy"][panel]
        k = np.argmin(p[:, 1])
        anchor = p[k]
        mount = j[k], w[k]
        down = np.array([sign*3., -33., -4.])
        chain(dress, lambda u: anchor+u[:, None]*down, mount, 10., 1.5)
        plaque(dress, anchor+[1., -5., -1.], [9, 12], mount, (.58*sign, 0, -1), pendant=True)
        plaque(dress, anchor+down+[sign*2., -21., 0.], [21, 30], mount, (.58*sign, 0, -1), pendant=True)


def ankle_bow(dress, sign, bone):
    # The knot lives on the outside of the shoe. The two fans tip away
    # from each other and the tails drop behind the instep.
    center = np.array([sign*225, 117, 42])
    out = np.array([sign*.768, 0., .64])
    across = np.array([.64*sign, 0., -.768])
    u = np.linspace(-1., 1., 13)
    for side in (-1, 1):
        def wing(t):
            half = 8 + t*(21 + 3*side)
            a = side*(6+t*(49 + 12*side + 4*u*u))
            y = half*u + t*(11 + 6*side)
            z = 11*np.sin(pi*t) + 4.1*np.cos(pi*u) - 4*t*t
            return center + a[:, None]*across + xyz(0, y, 0) + z[:, None]*out
        rows = [wing(t) for t in np.linspace(0., 1., 8)]
        dress.panel("Navy", rows, bone, reverse=sign*side<0)
        dress.panel("Violet", [rows[-1], wing(1.07)], bone, reverse=sign*side<0)
        dress.panel("Ink", [wing(1.07), wing(.94)-7*out, rows[0]-2*out], bone, reverse=sign*side<0)
        def tail(t):
            a = side*(5+35*t) + u*(7 + 8*t)
            y = -t*(58+9*side) + 10*t**3*(1-abs(u))
            h = 5*t + (14+6*side)*np.sin(pi*t*.63) + 1.7*np.cos(pi*u)
            return center + a[:, None]*across + xyz(0, y, 0) + h[:, None]*out
        dress.panel("Navy", [tail(t) for t in np.linspace(0, .84, 8)], bone, reverse=sign>0)
        dress.panel("Iris", [tail(.84), tail(.90)], bone, reverse=sign>0)
        dress.panel("Ink", [tail(.90), tail(1.)], bone, reverse=sign>0)
    plaque(dress, center+10*out, [15, 22], bone, out, stud=24)


def gaiter(dress, sign, calf):
    a = circle(64)
    s, c = np.sin(a), np.cos(a)
    def ring(y, radius, tilt=0, phase=0, gather=1.):
        cx = np.interp(y, [115, 210, 310, 375, 435], [168, 168, 163, 157, 153])
        cz = np.interp(y, [115, 210, 310, 375], [3, -5, -6, -5])
        # Diagonal alternating bunches. Vary the height around the inside
        # of the calf, using small tucks only on the compressed folds.
        f = 4*a + phase + .52*np.sin(3*a)
        volume = gather*(3.4*np.cos(f) + 1.8*np.cos(7*a+.3*phase) + .93*np.sin(11*a))
        h = y + tilt*np.sin(a+.37) + gather*(2.4*np.sin(f+.42)+2.7*np.sin(a-.2*phase))
        return xyz(sign*(cx + (radius+volume)*s), h, cz+(radius+4+volume)*c)

    def sew(color, rows):
        h = np.array(rows)[:, :, 1].ravel()
        t = np.clip((164-h)/68, 0., 1.)
        dress.cloth(color, rows, skin(len(t), (calf, 1-t), (calf+1, t)), reverse=sign<0)

    if sign > 0:
        sew("Ink", [ring(420, 47, 3, gather=0), ring(415, 49, 3, gather=0),
                    ring(374, 46, 2, gather=0), ring(339, 44, -1, gather=0)])
    top = ring(362, 52, 5, gather=.26)
    sew("Lining", [ring(354, 45, 6, gather=.18), top])
    last = ring(350, 53, 6, gather=.33)
    sew("Ivory", [top, last])
    # Each tuck varies around the leg. Split normals at the crests and
    # shade continuously through the valleys.
    folds = [last]
    for y, r, tilt, phase in ((285, 46, -15, .5), (239, 47, 8, 2.7),
                              (192, 48, -11, 4.6), (149, 50, 7, 6.1)):
        t = .5+.5*np.cos(2*a + phase + .19*sign)
        tuck = .17 + .83*ramp(.06, .84, t)
        peak = ring(y+1, r+10*tuck, tilt, phase, 1.08)
        sew("Ivory", [*folds, ring(y+14, r+2*tuck, .63*tilt, phase-.24, .86), peak])
        folds = [peak, ring(y-6, r+3*tuck, .96*tilt, phase, .9),
                 ring(y-11, r-1-tuck, .78*tilt, phase, .74)]
    folds.extend([ring(124, 54, -1, .89, .85), ring(116, 55, -5, .65, .5)])
    sew("Ivory", folds)
    seam = ring(110, 54, -7, .65, .40)
    sew("Lining", [folds[-1], seam])
    sew("Violet", [seam, ring(105, 53, -7, .72, .28), ring(106, 42, -7, .72, .25)])
    direction = (.74*sign, .03, .68)
    plaque(dress, [sign*201, 305, 36], [17, 25], calf, direction, stud=9)
    def run(u):
        return xyz(sign*(203+14*u), 287-51*u, 39+3*u+4*np.sin(pi*u))
    chain(dress, run, calf, 9., 1.4)
    plaque(dress, [sign*217, 226, 42], [9, 15], calf, direction, pendant=True)


def instep(dress, upper, faces, sign, foot):
    # Sample the actual shoe shell at each edge of the strap. Resampling
    # along the arch keeps the piping attached across the curved toe box.
    triangles = upper[faces]
    a = triangles[(triangles[:, :, 0]*sign > 0).all(axis=1)]
    b = np.roll(a, -1, axis=1)
    def arch(z):
        cut = (a[:, :, 2] < z) != (b[:, :, 2] < z)
        first, last = a[cut], b[cut]
        pts = blend(first, last, ((z-first[:, 2])/(last[:, 2]-first[:, 2]))[:, None])
        pts = pts[pts[:, 1] > 51]
        pts = pts[np.argsort(pts[:, 0])]
        offset = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        u = np.linspace(0, offset[-1], 37)
        line = np.column_stack([np.interp(u, offset, coord) for coord in pts.T])
        lift = 3.6*ramp(0, .14, np.minimum(u, u[-1]-u)/u[-1]) - 2.1
        return line + lift[:, None]*unit(line - [sign*172, 48, z])
    for color, zs in (("Filigree", [91, 94]), ("Violet", [94, 102, 111, 117]),
                      ("Filigree", [117, 120])):
        dress.panel(color, [arch(z) for z in zs], foot)
    plaque(dress, [sign*173, 91, 106], [13, 15], foot, (0, .96, .28), stud=7)


def pearl_ramp():
    """One sRGB lookup row for the lilac edging and pearly platform."""
    colors = [[169, 163, 236], [169, 163, 236], [133, 125, 214],
              [178, 168, 236], [212, 179, 240], [171, 201, 251], [215, 241, 255], [215, 241, 255]]
    stops = [0, .16, .23, .45, .57, .74, .90, 1]
    u = (np.arange(128)+.5)/128
    row = np.column_stack([np.interp(u, stops, channel) for channel in zip(*colors)])
    lut = np.tile(row.round().astype(np.uint8), (8, 1, 1))
    Image.fromarray(lut).save(TOON / "Textures/DressPearl_LUT.png")


def footwear(dress, base):
    boots = fit.Pattern("Shoes")
    fit.footwear(boots, base)
    # Separate the outsole, polished platform and welt at existing rows.
    # Keep the complete support polygon and all foot bindings unchanged.
    p, f, j, w, n = boots.groups["Violet"][0]
    height = p[f, 1].mean(axis=1)
    for color, mask in (("Ink", height < 5), ("Iris", (height >= 5) & (height < 41)),
                        ("Violet", height >= 41)):
        idx, remap = np.unique(f[mask], return_inverse=True)
        faces = remap.reshape(-1, 3)
        uv = None
        if color == "Iris":
            x, y, z = p[idx].T
            toe = np.exp(-((abs(x)-171+.075*(y-20))/27)**2)
            side = np.exp(-((z-15)/38)**2) + .69*np.exp(-((z-132)/23)**2)
            u = .245 + .64*toe + .49*side - .05*((y-20)/20)**2
            uv = np.column_stack((u, np.full(len(u), .5)))
        dress.add(color, p[idx], faces, (j[idx], w[idx]), n[idx], uv=uv)
    upper, faces, j, w, n = boots.groups["Navy"][0]
    dress.add("Ink", upper, faces, (j, w), n)
    for sign, calf in ((1, 17), (-1, 21)):
        gaiter(dress, sign, calf)
        instep(dress, upper, faces, sign, calf+1)
        ankle_bow(dress, sign, (np.array([calf, calf+1, 0, 0], dtype="<u2"), np.array([.48, .52, 0., 0.])))


def pattern():
    base = fit.FittedBase()
    dress = Dress()
    base_cloth(dress, base)
    sleeves(dress)
    skirt(dress)
    waist_jewels(dress)
    footwear(dress, base)
    return dress


def retain_flow(path, binding, overrides):
    """Keep the native tail and rear locks in-place, without the 25C skirt."""
    source = read_json(path)
    doc = fit.new_document(DRESS+"Flow", source["asset"]["copyright"])
    doc["buffers"] = source["buffers"]
    entries = []
    materials = []
    for mesh, entry in zip(source["meshes"], binding["meshes"], strict=True):
        name = mesh["name"]
        if name not in ("Gemini_Tail", flow.FLOW+"_Waves"):
            continue
        prim, = mesh["primitives"]
        old = prim["material"]
        if entry["meshName"] != name or overrides[old]["sourceName"] != name:
            raise ValueError(f"Stage 25C mesh binding mismatch for {name}")
        dest = fit.append_mesh(doc, name, source["materials"][old])
        for key, index in (prim["attributes"] | {"indices": prim["indices"]}).items():
            acc = source["accessors"][index]
            fit.append_stream(doc, dest, key, source["bufferViews"][acc["bufferView"]], acc)
        entries.append(entry)
        materials.append(overrides[old] | {"materialIndex": dest["material"]})
    if {entry["meshName"] for entry in entries} != {"Gemini_Tail", flow.FLOW+"_Waves"} or len(entries) != 2:
        raise ValueError("Expected one tail and one rear hair mesh from Stage 25C")
    binding["meshes"] = entries
    return doc, materials


def material(color, index, name):
    override = fit.override("outfit", index, name, color)
    if color == "Skin":
        override["properties"]["toonSurfaceMask"] = 170
    if color in SWATCH or color == "Prism":
        file = "ToonStarCrystal" if color == "Prism" else "Dress"+color
        override["materialAsset"]["uri"] = "asset://Characters/Gemini/Toon/Materials/"+file+".material"
    return override


def build():
    preset = read_json(GEMINI / (flow.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (flow.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (flow.NAME+".mcrig.json"))
    sources = {s["id"]: s for s in scene["sources"]}
    bindings = {s["sourceId"]: s for s in rig["sources"]}
    overrides = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == "skirt"}
    hair, materials = retain_flow(TOON / (flow.FLOW+".gltf"), bindings["skirt"], overrides)
    scene["materials"] = [m for m in scene["materials"] if m["sourceId"] not in ("skirt", "outfit")]
    scene["materials"].extend(materials)
    dress = pattern()
    doc = fit.new_document(DRESS, hair["asset"]["copyright"])
    data, weights, entries = bytearray(), bytearray(), []
    for i, (color, p, f, j, w, n) in enumerate(dress.merged()):
        name = DRESS+"_"+color
        uv = np.vstack(dress.uvs[color]) if color in dress.uvs else p[:, :2]/2000+[.5, 0.]
        prim = fit.append_mesh(doc, name, {
            "name": name, "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": [*COLORS[color], 1.], "metallicFactor": 0., "roughnessFactor": .86},
        })
        entries.append(fit.write_streams(doc, prim, data, weights, 0, name, p, f, j, w, n, uv))
        scene["materials"].append(material(color, i, name))
    doc["buffers"] = [{"uri": DRESS+".bin", "byteLength": len(data)}]
    bindings["outfit"].update(skinBinary=fit.SOURCE+DRESS+".mcskin.bin", meshes=entries)
    for source, suffix, view in (("outfit", "", doc), ("skirt", "Flow", hair)):
        file = DRESS+suffix+".gltf"
        view["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonDress.py"
        write_json(TOON / file, view)
        sources[source]["path"] = fit.SOURCE+file
    (TOON / (DRESS+".bin")).write_bytes(data)
    (TOON / (DRESS+".mcskin.bin")).write_bytes(weights)
    pearl_ramp()
    for color, base in SWATCH.items():
        mat = fit.swatch("Ivory")
        mat["valueParameters"]["11"] = [*base, 1.]
        if color == "Iris":
            mat["resources"] = {"baseColorTexture": "asset://Characters/Gemini/Toon/Textures/DressPearl_LUT.png"}
            mat["valueParameters"]["11"] = [1.]*4
        if color == "Filigree":
            mat["valueParameters"].update({"3": [.96]*4, "6": [.19]*4, "9": [.57]*4})
        write_json(flow.MATERIALS / ("Dress"+color+".material"), mat)
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25D / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
