"""Stage 25C. Sculpt the back silhouette of the fitted 25B model in bind-pose mm."""

from math import pi

import numpy as np

import BuildGeminiToonOutfit as fit
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, blend, circle, read_json, skin, unit, write_json, xyz
from BuildGeminiToonShape import frame, ramp, read_source


NAME = "GeminiToonFit_25C"
FLOW = "GeminiToonFlow"
MATERIALS = TOON / "Materials"


def curve(keys, steps):
    """Centripetal Catmull-Rom sweep, with an independent width at each knot."""
    k = np.array(keys, dtype=float)
    p = k[:, :3]
    widths = k[:, 3]
    dt = np.sqrt(np.linalg.norm(np.diff(p, axis=0), axis=1))[:, None]
    slope = np.diff(p, axis=0) / dt
    mid = (slope[:-1]*dt[1:] + slope[1:]*dt[:-1]) / (dt[1:] + dt[:-1])
    v = np.vstack((slope[0], mid, slope[-1]))
    t = np.linspace(0, 1, steps, endpoint=False)[None, :, None]
    control = p[:-1]+v[:-1]*dt/3, p[1:]-v[1:]*dt/3
    path = fit.cubic(p[:-1, None], control[0][:, None], control[1][:, None], p[1:, None], t)
    path = np.vstack((path.reshape(-1, 3), p[-1]))
    # Round the tight creases between spans before sweeping a thick section.
    for _ in range(4):
        path[1:-1] = .25*(path[:-2] + 2*path[1:-1] + path[2:])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s /= s[-1]
    w = np.interp(s, s[::steps], widths)
    return path, w, s


def moving_frame(path, axis):
    # Parallel transport avoids a flip when a curled end turns upwards.
    d = unit(np.gradient(path, axis=0))
    a = np.empty_like(d)
    a[0] = unit(axis - np.dot(d[0], axis)*d[0])
    for i in range(1, len(d)):
        h = d[i] + d[i-1]
        a[i] = a[i-1] - h * (np.dot(a[i-1], d[i]) / (1 + np.dot(d[i-1], d[i])))
    return a, np.cross(a, d)


def wave_binding(side, height):
    bones = np.array([7, 72, 73, 74] if side > 0 else [7, 75, 76, 77])
    x = np.interp(height, [685, 960, 1210, 1500], [2.91, 2.28, 1.29, 0])
    i = x.astype(int)
    return skin(len(x), (bones[i], 1-(x-i)), (bones[i+1], x-i))


def tail_binding(s):
    x = 11*s
    i = np.minimum(x.astype(int), 10)
    return skin(len(s), (54+i, 1-(x-i)), (55+i, x-i))


def tail_profile(angle, t):
    return 1 + .029*np.cos(8*angle + 3*t) + .016*np.sin(5*angle - 8*t)


def tail_uv(angle, t):
    return 8.41 + .087*np.cos(angle) + .039*np.sin(10*t), .093 + .758*t**1.78 + .022*np.sin(5*angle+8*t)


def sweep(pattern, uvs, keys, side, depth, *, is_tail=False, phase=0., thin=False, sagittal=False):
    """Flatten the locks into lenses, keeping real thickness in side view."""
    path, width, s = curve(keys, 7 if is_tail else 6)
    path[:, 0] *= side
    axis = [.33*side, 0., -.94] if sagittal else [side, 0., -.32]
    u, v = moving_frame(path, [1., 0., 0.] if is_tail else axis)
    angle = circle(32 if is_tail else 8 if thin else 14)
    m = len(angle)
    c, h = np.cos(angle)[None, :], np.sin(angle)[None, :]
    t = s[:, None]
    if is_tail:
        wave = tail_profile(angle, t)
    else:
        wave = 1 + .05*np.sin(2*angle+phase+6*t)
    w = width[:, None]*wave
    across = (c*w)[..., None]*u[:, None]
    rise = (h*w*depth)[..., None]*v[:, None]
    p = path[:, None] + across + rise
    # Bias normals towards each broad plane to avoid a tubular light streak.
    n = unit(across*depth**2 + rise)
    a = np.arange((len(s)-1)*m).reshape(-1, m)
    b = np.roll(a, -1, axis=1)
    f = np.stack([a, a+m, b, b, a+m, b+m], axis=-1).reshape(-1, 3)
    if is_tail:
        name = "Tail"
        binding = tail_binding(np.repeat(s, m))
        uv = tail_uv(angle, t)
    else:
        name = "Waves"
        binding = wave_binding(side, np.repeat(path[:, 1], m))
        # A wisp that starts halfway down the mane inherits its parent's
        # colour instead of restarting the dark root gradient.
        start = np.interp(path[0, 1], [930, 1080, 1240, 1430], [.705, .536, .316, .068])
        uv = 8.50 + .29*c + .115*np.sin(phase + 4*t), blend(start, .924, t**1.30) + .03*np.cos(angle+phase+5*t)
    pattern.add(name, p, f, binding, n.reshape(-1, 3))
    uvs.setdefault(name, []).append(np.stack(np.broadcast_arrays(*uv), axis=-1).reshape(-1, 2))


def fur_edges(pattern, uvs, keys):
    # Short pennants follow the same transported frame and the same 12 tail
    # bones as the core. Staggered tips make a broken, directional silhouette.
    path, radius, s = curve(keys, 7)
    a, b = moving_frame(path, [1., 0., 0.])
    def sample(values, t):
        return np.column_stack([np.interp(t, s, row) for row in values.T])
    count = 108
    for i in range(count):
        start = .11 + .827*(i/count) + .009*np.sin(i*3.4)
        theta = 2.399963*i + .15*np.sin(.85*i)
        length = (.044+.013*np.cos(i*.7))*(1-.44*ramp(.8,1.,start))
        t = start + np.array([0., .30, .68, 1.])*length
        axis = sample(path, t)
        left, up = unit(sample(a, t)), unit(sample(b, t))
        angle = theta + .135*np.sin(i*2.8)*np.arange(4)/3
        out = left*np.cos(angle[:, None]) + up*np.sin(angle[:, None])
        side = up*np.cos(angle[:, None]) - left*np.sin(angle[:, None])
        r = np.interp(t, s, radius)
        amount = (4.7 + 2.75*np.sin(i*.67))*ramp(.10, .41, start)
        profile = tail_profile(angle, t)
        peak = r*profile + np.array([-4., -.8, amount*.37, amount])
        edge = axis + peak[:, None]*out
        width = np.array([.9, 1., .55, .045])*(2.25 + 1.38*np.cos(i*1.88))
        lobe = edge[:, None] + width[:, None, None]*(side[:, None]*np.linspace(-1, 1, 5)[None,:,None]
                - out[:, None]*np.array([.45,.14,0.,.14,.45])[None,:,None])
        f = np.arange(15).reshape(3, 5)[:, :-1]
        faces = np.stack([f, f+5, f+1, f+1, f+5, f+6], axis=-1).reshape(-1, 3)
        normals = unit(out[:,None] + side[:,None]*np.linspace(-.10,.10,5)[None,:,None])
        pattern.add("Tail", lobe, faces, tail_binding(np.repeat(t, 5)), normals.reshape(-1, 3))
        u, v = tail_uv(angle, t)
        uvs["Tail"].append(np.column_stack(((u[:, None] + .006*np.linspace(-1, 1, 5)).ravel(), np.repeat(v, 5))))


def tail(pattern, uvs):
    # The spine of the tail sweeps out in profile, then crosses behind the legs.
    keys = [(0, 1016, -147, 12), (1, 970, -174, 26), (-20, 919, -233, 41),
            (-54, 855, -303, 53), (-77, 734, -386, 62), (-53, 633, -461, 66),
            (19, 530, -501, 71), (94, 459, -509, 74), (140, 409, -493, 75),
            (155, 354, -458, 72), (142, 317, -421, 56), (114, 296, -390, 37),
            (69, 284, -355, .4)]
    sweep(pattern, uvs, keys, 1, .96, is_tail=True)
    fur_edges(pattern, uvs, keys)


def drape(p):
    # Lift the original shaded underlayer into a shallow arch above the bow.
    x, y, z = p.T
    d = np.maximum(1490-y, 0) / 640
    side = ramp(67, 295, np.abs(x))
    return xyz(x*(1+.077*d - .16*side*d**2), y + d**1.6*(216-93*side), z + d*(83-162*side))


def waves(pattern, uvs):
    # Separate the long outer curls, the full inner return, and the fine wisps.
    # The sleeve passes in front of the deep bend near y=900 during backswing.
    # Each section specifies side-facing width, depth ratio and (x, y, z, half-width) controls.
    locks = [
        (False, .33, [(106, 1565, -75, 12), (160, 1445, -151, 49), (224, 1312, -238, 65),
               (300, 1198, -302, 71), (319, 1102, -341, 68), (279, 988, -425, 65),
               (269, 895, -503, 67), (306, 786, -496, 54), (314, 726, -435, 35),
               (275, 684, -383, 15), (234, 710, -388, .28)]),
        (False, .42, [(65, 1551, -117, 7), (121, 1381, -236, 55), (165, 1229, -314, 69),
               (237, 1074, -362, 66), (239, 973, -405, 60), (204, 874, -445, 56),
               (195, 795, -448, 47), (217, 731, -422, 26), (254, 719, -387, .31)]),
        (False, .27, [(145, 1490, -99, 8), (174, 1408, -160, 36), (244, 1290, -226, 57),
               (335, 1142, -279, 40), (372, 1032, -376, 46), (355, 945, -465, 49),
               (313, 861, -504, 40), (334, 778, -472, 24), (389, 740, -446, .36)]),
        (False, .29, [(98, 1552, -104, 7), (154, 1411, -195, 33), (215, 1327, -286, 46),
               (304, 1252, -352, 42), (347, 1193, -389, 32), (337, 1133, -416, 16),
               (304, 1110, -438, 7), (276, 1119, -456, .27)]),
        (False, .35, [(143, 1514, -80, 5), (173, 1434, -126, 12), (291, 1353, -181, 14),
               (348, 1282, -267, 14), (331, 1220, -319, 10), (275, 1202, -350, .2)]),
        (False, .27, [(112, 1475, -137, 4), (205, 1411, -210, 10), (315, 1324, -301, 10),
               (346, 1246, -373, 9), (318, 1210, -418, 5), (277, 1214, -439, .21)]),
        (False, .33, [(203, 1340, -214, 5), (287, 1248, -292, 16), (376, 1169, -366, 21),
               (402, 1108, -412, 13), (386, 1061, -437, 8), (350, 1054, -450, .24)]),
        (False, .29, [(302, 1198, -335, 7), (369, 1111, -359, 13), (415, 1025, -404, 12),
               (412, 950, -445, 10), (388, 911, -486, 7), (347, 917, -520, .28)]),
        (False, .34, [(328, 1108, -380, 7), (386, 984, -444, 22), (377, 889, -510, 20),
               (379, 801, -482, 17), (401, 759, -430, 9), (416, 762, -404, .35)]),
        (False, .33, [(255, 1005, -442, 9), (237, 901, -501, 19), (256, 823, -531, 20),
               (261, 768, -526, 16), (222, 728, -509, 8), (198, 741, -489, .2)]),
        (False, .29, [(278, 1111, -391, 4), (230, 1001, -440, 10), (181, 910, -461, 9),
               (172, 846, -459, 7), (188, 816, -438, .16)]),
        # Silk widths turn towards the side camera around the back of the head.
        (True, .42, [(114, 1504, -114, 10), (139, 1403, -210, 42), (186, 1309, -278, 68),
               (230, 1244, -370, 77), (247, 1149, -400, 78), (255, 1049, -417, 79),
               (226, 963, -486, 60), (243, 877, -533, 35), (282, 856, -563, .3)]),
        (True, .40, [(105, 1506, -115, 11), (141, 1340, -214, 40), (189, 1223, -311, 59),
               (220, 1114, -371, 65), (213, 1035, -422, 47), (159, 982, -442, 24),
               (149, 916, -420, .3)]),
        (True, .39, [(120, 1510, -135, 7), (140, 1397, -229, 15), (209, 1320, -332, 21),
               (241, 1293, -417, 18), (262, 1237, -459, 12), (244, 1195, -458, .18)]),
        (True, .32, [(159, 1374, -240, 7), (207, 1301, -330, 26), (243, 1260, -434, 26),
               (312, 1212, -481, 24), (339, 1132, -507, 18), (337, 1097, -550, 9),
               (305, 1106, -592, .26)]),
        (True, .26, [(156, 1401, -205, 5), (192, 1346, -323, 10), (202, 1301, -426, 10),
               (229, 1248, -473, 9), (242, 1208, -458, .18)]),
        (True, .30, [(184, 1315, -269, 6), (211, 1190, -357, 37), (316, 1112, -454, 50),
               (319, 1046, -507, 41), (344, 1029, -550, 24), (379, 1053, -589, .3)]),
        # Fill behind the shoulders while keeping the bow opening clear.
        (True, .57, [(100, 1533, -99, 8), (103, 1370, -173, 52), (122, 1254, -205, 74),
               (158, 1129, -284, 52), (179, 1033, -314, 46), (191, 965, -340, 21),
               (220, 932, -350, .2)]),
        (True, .36, [(92, 1470, -109, 4), (105, 1310, -172, 26), (110, 1205, -201, 32),
               (156, 1145, -275, 26), (196, 1098, -298, 11), (212, 1105, -265, .2)]),
        # The fine curls break away and return to the fuller locks.
        (True, .36, [(171, 1438, -169, 5), (224, 1378, -254, 8), (298, 1332, -374, 8),
               (310, 1280, -452, 5), (269, 1249, -473, .18)]),
        (True, .37, [(248, 1288, -273, 5), (329, 1229, -383, 12), (394, 1192, -470, 10),
               (402, 1137, -494, 7), (369, 1116, -464, .18)]),
        (False, .31, [(275, 1150, -351, 6), (377, 1098, -437, 10), (425, 1004, -499, 9),
               (451, 972, -519, 4), (487, 973, -502, .21)]),
        (False, .36, [(337, 1063, -450, 4), (397, 993, -466, 14), (421, 918, -473, 13),
               (437, 866, -491, 10), (420, 843, -508, 6), (400, 841, -522, .16)]),
        (False, .46, [(286, 960, -470, 4), (339, 901, -483, 16), (341, 811, -502, 11),
               (306, 738, -511, 9), (321, 693, -496, 6), (344, 686, -467, .18)]),
        (False, .39, [(211, 1024, -418, 5), (171, 964, -457, 14), (149, 891, -448, 11),
               (151, 837, -419, 5), (176, 797, -413, 3), (211, 782, -421, .17)]),
        (True, .33, [(304, 1075, -488, 5), (342, 987, -557, 8), (322, 911, -568, 7),
               (320, 861, -579, 6), (343, 852, -595, .17)]),
        (False, .32, [(31, 1585, -115, 6), (29, 1432, -197, 39), (31, 1272, -261, 58),
               (44, 1185, -301, 53), (76, 1127, -326, 39), (118, 1104, -336, 17),
               (169, 1089, -322, .28)]),
        (False, .27, [(47, 1456, -178, 8), (40, 1313, -258, 24), (27, 1208, -286, 29),
               (33, 1142, -324, 19), (59, 1104, -347, 7), (91, 1096, -356, .21)]),
        (False, .41, [(136, 1464, -120, 6), (191, 1380, -176, 12), (282, 1311, -219, 15),
               (345, 1254, -227, 11), (374, 1195, -279, 9), (357, 1146, -303, .24)]),
        (False, .47, [(204, 1332, -250, 1), (271, 1265, -279, 8), (378, 1238, -328, 7),
               (436, 1171, -355, 5), (429, 1119, -390, .21)]),
        # Loose loops lift clear of the main silhouette behind each ear.
        (False, .39, [(129, 1503, -123, 4), (193, 1435, -192, 10), (287, 1383, -263, 10),
               (321, 1333, -306, 8), (316, 1304, -329, 5), (272, 1291, -348, .18)]),
        (True, .41, [(156, 1456, -143, 3), (205, 1394, -228, 8), (238, 1359, -335, 9),
               (235, 1313, -387, 8), (203, 1268, -398, 4), (182, 1261, -366, .17)]),
        (False, .34, [(177, 1389, -221, 2), (250, 1314, -308, 8), (375, 1265, -365, 12),
               (414, 1198, -421, 10), (400, 1158, -449, 5), (354, 1153, -462, .15)]),
        (True, .38, [(320, 1052, -438, 3), (346, 995, -497, 11), (382, 954, -557, 13),
               (411, 912, -582, 8), (428, 885, -572, 5), (439, 880, -544, .18)]),
        # Inner turns follow the back in profile and clear the bow wings.
        (True, .34, [(121, 1480, -121, 8), (128, 1347, -154, 39), (132, 1222, -155, 45),
               (163, 1141, -231, 56), (184, 1053, -260, 52), (197, 968, -306, 59),
               (220, 900, -365, 43), (258, 862, -424, 23), (290, 877, -460, .21)]),
        (True, .42, [(121, 1396, -149, 5), (141, 1264, -168, 13), (174, 1123, -229, 22),
               (184, 1011, -262, 29), (220, 929, -315, 21), (194, 890, -381, 9),
               (167, 898, -399, .21)]),
        (True, .39, [(64, 1477, -137, 14), (66, 1322, -152, 35), (69, 1229, -154, 42),
               (73, 1176, -187, 39), (89, 1130, -254, 30), (127, 1082, -271, 12),
               (153, 1087, -289, .19)]),
    ]
    for side in (-1, 1):
        for i, (sagittal, depth, knots) in enumerate(locks):
            k = np.array(knots, dtype=float)
            t = np.linspace(0, 1, len(k))
            k[:, 0] += side*t*(13*np.sin(5*t+i)+9*np.cos(i))
            k[:, 1] += side*t*(20*np.cos(3*t+2*i)+10*np.sin(i))
            k[:, 2] += side*t*8*np.sin(3*t+i)
            sweep(pattern, uvs, k, side, depth, phase=i*.74, thin=k[:, 3].max() < 32, sagittal=sagittal)


def yoke(pattern):
    # A second, pointed layer breaks up the transition from the dark belt
    # to the wrap. Sew it to the same waist ring, with a narrow folded edge.
    theta = np.arange(-27, 28)*pi/72
    seam = fit.waist_seam(theta)
    a = np.abs(theta)
    drop = np.interp(a, [0., .52, .87, 1.18], [52., 21., 32., 64.])
    def row(t):
        p = seam.copy()
        p[:, 1] -= t*drop
        w = t*drop + 29*(1-(1-t)**4) + 9*np.sin(pi*t)
        p[:, 0] += np.sin(theta)*w*.48
        p[:, 2] += np.cos(theta)*w*.44
        return p
    for color, levels in (("Navy", [0., .14, .65, .80]), ("Violet", [.80,.94]), ("Ivory", [.94,1.])):
        pattern.cloth(color, [row(t) for t in levels], 2, closed=False)
    for side in (-1, 1):
        fit.star(pattern, "Violet", (side*128, 1047, 120), 16, 22, 2, 3, -.39)
        fit.star(pattern, "Ivory", (side*128, 1047, 127), 11, 16, 2, 2, -.39)


def skirt():
    # Retain the fitted waist seam, asymmetric 47% front point, and the
    # flounce rig. Open out the hem and deepen its scallops towards the sides.
    base = fit.skirt(47)
    cloth = fit.Pattern(FLOW)
    for color, items in base.groups.items():
        for i, (p, f, j, w, _) in enumerate(items):
            x, y, z = p.T
            a = np.arctan2(x, z-12)
            hem = ramp(0, 1, (1030-y)/221)
            fold = np.cos(16*a+.6*np.sin(3*a)) + .33*np.cos(29*a)
            lift = hem*(4.5*fold + 5*np.sin(5*a))
            train = i >= {"Ivory": 3, "Violet": 1, "Navy": 2}[color]
            if train:
                drop = ramp(0, 1, (974-y)/405)
                lift -= 46*drop - (26-5*np.sign(x))*ramp(0, 1, (735-y)/160)
            flare = hem*(.102 + .027*fold)
            q = xyz(x*(1+flare), y+lift, z*(1+.038*hem))
            if train:
                q[:, 2] += 46*ramp(0, 1, (930-y)/123)*ramp(0, 1, (-z-98)/75)
                # Narrow the upper edge where the fingers sweep behind it.
                clearance = 21*np.exp(-((y-844)/69)**2)*ramp(160, 223, np.abs(x))*ramp(0, 1, (1030-y)/80)
                q[:, 0] += np.sign(x)*(12*ramp(0, 1, (735-y)/160) - clearance)
            if (color == "Navy" and i < 2) or (color == "Ivory" and i == 2):
                # The navy tabard has a straight crease and a coloured return
                # on its shorter side. Retain every original flounce weight.
                q[:, 1] = y + hem*(7*np.abs(np.sin(a)) - 6)
                q[:, 2] += 10*hem
                if color == "Navy" and i == 0:
                    pleat = (f % 41).min(axis=1) >= 37
                    def split(sel):
                        used, index = np.unique(f[sel], return_inverse=True)
                        return q[used], index.reshape(-1,3), (j[used], w[used])
                    fold_mesh = split(pleat)
                    cloth.add(color, *split(~pleat))
                    continue
            cloth.add(color, q, f, (j, w))

    # A short over-ruffle starts on the violet seam, growing away from the
    # petticoat. Keep the centre open for the pointed navy front.
    p, _, j, w, _ = cloth.groups["Ivory"][1]
    p = p.reshape(4, -1, 3)
    j, w = j.reshape(4, -1, 4), w.reshape(4, -1, 4)
    for section in (slice(0, 42), slice(83, 145)):
        a = np.linspace(-pi, pi, 145)[section]
        r = xyz(np.sin(a), np.zeros_like(a), np.cos(a))
        a0, a1 = p[0, section], p[1, section]
        rows, sj, sw = [], [], []
        for t in (0., .34, .72, 1.):
            length = t*(.95+.28*np.sin(19*a+.3))
            edge = blend(a0, a1, length[:, None])
            edge += t*(16+4*np.sin(25*a))[:, None]*r
            edge[:, 1] -= t*(2 + 1.8*np.cos(12*a))
            rows.append(edge)
            sj.append(j[0, section])
            sw.append(blend(w[0, section], w[1, section], length[:, None]))
        cloth.cloth("Ivory", rows, (np.vstack(sj), np.vstack(sw)), closed=False)

    bow(cloth)
    cloth.add("Violet", *fold_mesh)
    yoke(cloth)
    return cloth


def bow(pattern):
    # Separate folded bow wings and tapered streamers, with a passage down
    # the centre of the back for the moving tail.
    for sign, joint in ((1, 66), (-1, 69)):
        u = np.linspace(-1., 1., 19)
        def wing(t, layer):
            size = 17 + t*(76-25*t)
            crease = (7*np.cos(2*pi*u) - 13*np.cos(pi*u))*np.sin(t*pi)
            return xyz(sign*(16+119*t+10*t*u*u), 1053+9*t + size*u,
                       -167+20*t - 34*np.sin(pi*t) + crease + layer)
        front = [wing(t, 0) for t in np.linspace(0, 1, 11)]
        pattern.cloth("Navy", front, 2, closed=False, reverse=sign<0)
        pattern.cloth("Violet", [front[-1], wing(1.044, 7), wing(.96, 17)], 2,
                      closed=False, reverse=sign<0)
        def streamer(t):
            x = 29 + 197*t + 30*ramp(.38, .97, t) + u*(16 + 37*np.sin(.86*pi*t))
            y = 1053 - 455*t - 75*t**3*(1-np.abs(u)) + 16*t*u - 85*ramp(.62, 1., t)
            z = -136 - 117*t - 62*ramp(.34, .75, t) + (7 + 27*ramp(.48, .96, t))*u + np.sin(pi*u)*4
            z += 25*ramp(.42, .60, t)*(1 - ramp(131, 176, x))
            return xyz(sign*x, y, z)
        for color, ts in (("Navy", np.linspace(0, .83, 15)), ("Violet", [.83, .92]),
                          ("Ivory", [.92, .935]), ("Navy", [.935, 1.])):
            t = np.repeat(ts, len(u))
            lower = .55*ramp(.39, 1., t)
            upper = .55*ramp(0, .39, t)
            skinning = skin(len(t), (2, 1-upper), (joint, upper-lower), (joint+1, lower))
            rows = np.array([streamer(t) for t in ts])
            # Keep a narrow violet return along the outside fold. Use
            # neighbouring columns of the cloth, sharing their edge weights.
            if ts[0] == 0:
                slices = (("Navy", slice(None, -1)), ("Violet", slice(-2, None)))
            else:
                slices = ((color, slice(None)),)
            for swatch, columns in slices:
                binding = tuple(s.reshape(len(ts), len(u), 4)[:, columns].reshape(-1, 4) for s in skinning)
                pattern.cloth(swatch, rows[:, columns], binding, closed=False, reverse=sign<0)
    # Pleat the centre of the waistband into a box knot. Start on the
    # existing 144-sample back waist seam so the two layers stay anchored.
    angles = circle(144)[67:78]
    upper = fit.oval(angles, 1091, 140, 124, -90)
    u = np.linspace(-1., 1., len(angles))
    bridge = [upper, xyz(-37*u, 1097-9*u*u, -136+5*u*u),
              xyz(-25*u, 1084-6*u*u, -174+3*u*u),
              xyz(-22*u, 1052-4*u*u, -193+4*u*u),
              xyz(-26*u, 1021+8*u*u, -174+2*u*u),
              xyz(-37*u, 1019+6*u*u, -139+3*u*u), fit.waist_seam(angles)]
    # The upper row moves with the spine. Share the exact belt weights on
    # this seam and the rigid pelvis weights below it, including the end caps.
    count = len(bridge)
    j, w = fit.rigid(count*len(u), 2)
    j[:len(u)], w[:len(u)] = fit.trunk(upper[:, 1])
    pattern.cloth("Navy", bridge, (j, w), closed=False)
    ring = np.arange(count)
    faces = np.stack([ring, (ring+1)%count, np.full(count, count)], axis=1)
    for i in (0, -1):
        outline = np.array([k[i] for k in bridge])
        cap_j, cap_w = fit.rigid(count+1, 2)
        cap_j[0], cap_w[0] = j[0], w[0]
        pattern.add("Navy", np.vstack([outline, outline.mean(0)]), faces if i else faces[:, ::-1], (cap_j, cap_w))
    fit.star(pattern, "Violet", (0, 1053, -191), 49, 51, 2, 13)
    fit.star(pattern, "Ivory", (0, 1053, -204), 37, 41, 2, 8)


def flow_material(name):
    mat = read_json(MATERIALS / "ToonBackHair.material")
    end = [1.45, 1.27, 1.39, 1.] if name == "Waves" else [.65, .62, 1.60, 1.]
    root = [1.32, 1.34, 1.26, 1.] if name == "Waves" else [1.67, 1.92, 1.70, 1.]
    mat["parameters"]["normalScale"] = 0.
    mat["valueParameters"].update({
        "0": [.65, .65, .89, 1.], "6": [.05]*4, "7": [.012]*4, "10": [.14]*4,
        "11": root, "12": end, "13": [.418]*4,
    })
    return mat


def form_view(path):
    # Replace only the old velvet tail. The four retained meshes reference
    # their original streams and exact native weight slices.
    doc = read_json(path)
    view = fit.new_document(FLOW+"Form", doc["asset"]["copyright"])
    view["buffers"] = doc["buffers"]
    for mesh in doc["meshes"]:
        if mesh["name"] == "Gemini_Tail":
            continue
        src, = mesh["primitives"]
        prim = fit.append_mesh(view, mesh["name"], doc["materials"][src["material"]])
        for key, index in (src["attributes"] | {"indices": src["indices"]}).items():
            acc = doc["accessors"][index]
            fit.append_stream(view, prim, key, doc["bufferViews"][acc["bufferView"]], acc)
    return view


def hair_view(path, data):
    doc, buffers = read_source(path)
    mesh, = (m for m in doc["meshes"] if m["name"] == "Gemini_ToonBackHair")
    attrs = mesh["primitives"][0]["attributes"]
    def read(key, width):
        acc = doc["accessors"][attrs[key]]
        view = doc["bufferViews"][acc["bufferView"]]
        if (acc["componentType"] != 5126 or acc["type"] != f"VEC{width}" or "sparse" in acc or
                acc.get("byteOffset", 0) or "byteStride" in view or view["byteLength"] != acc["count"]*width*4):
            raise ValueError(f"Invalid 25B hair stream {key}")
        raw = np.frombuffer(buffers[view["buffer"]], "<f4", acc["count"]*width, view.get("byteOffset", 0))
        return raw.reshape(-1, width).astype(float)
    # Only UV tile 9 carries the long rear locks. Protect everything above
    # the nape, including the 25B crown used to measure head height.
    u = read("TEXCOORD_0", 2)[:, 0]
    p, n, t = read("POSITION", 3), read("NORMAL", 3), read("TANGENT", 4)
    mask = (u >= 9) & (u < 10) & (p[:, 1] < 1.49)
    selected = p[mask]*1000
    n[mask], t[mask] = frame(drape, selected, n[mask], t[mask])
    p[mask] = drape(selected)/1000
    for key, values in (("POSITION", p), ("NORMAL", n), ("TANGENT", t)):
        acc = doc["accessors"][attrs[key]]
        arr = values.astype("<f4")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite hair {key}")
        doc["bufferViews"][acc["bufferView"]].update(buffer=len(buffers), byteOffset=len(data))
        data.extend(arr.tobytes())
        if key == "POSITION":
            acc.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
    doc["buffers"].append({"byteLength": len(data), "uri": FLOW+".bin"})
    return doc


def build():
    preset = read_json(GEMINI / "GeminiToonFit_25B.lookdev_preset.json")
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    rig = read_json(SCENES / "GeminiToonFit.mcrig.json")
    sources = {s["id"]: s for s in scene["sources"]}
    bindings = {s["sourceId"]: s for s in rig["sources"]}
    def source_path(source):
        path = (SCENES / sources[source]["path"]).resolve(strict=True)
        if path.parent != TOON:
            raise ValueError(f"Unexpected source {path}")
        return path

    form = form_view(source_path("main"))
    bindings["main"]["meshes"] = [m for m in bindings["main"]["meshes"] if m["meshName"] != "Gemini_Tail"]
    overrides = {m["sourceName"]: m for m in scene["materials"] if m["sourceId"] == "main"}
    scene["materials"] = [m for m in scene["materials"] if m["sourceId"] not in ("main", "skirt")]
    for i, material in enumerate(form["materials"]):
        scene["materials"].append(overrides[material["name"]] | {"materialIndex": i})

    pattern = skirt()
    uvs = {}
    tail(pattern, uvs)
    waves(pattern, uvs)
    doc = fit.new_document(FLOW, form["asset"]["copyright"])
    data, weights, entries = bytearray(), bytearray(), []
    for i, (color, p, f, j, w, n) in enumerate(pattern.merged()):
        name = "Gemini_Tail" if color == "Tail" else FLOW+"_"+color
        override = fit.override("skirt", i, name, color)
        if color in uvs:
            uv = np.vstack(uvs[color])
            base = [.31, .33, .88]
            override["materialAsset"]["uri"] = f"asset://Characters/Gemini/Toon/Materials/Flow{color}.material"
            override["properties"]["toonSurfaceMask"] = 159
        else:
            uv = p[:, :2]/2000 + [.5, 0.]
            base = fit.PALETTE[color]
        prim = fit.append_mesh(doc, name, {
            "name": name, "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": [*base, 1.], "metallicFactor": 0., "roughnessFactor": .88},
        })
        entries.append(fit.write_streams(doc, prim, data, weights, 0, name, p, f, j, w, n, uv))
        scene["materials"].append(override)

    hair = hair_view(source_path("toonHair"), data)
    doc["buffers"] = [{"uri": FLOW+".bin", "byteLength": len(data)}]
    bindings["skirt"].update(skinBinary=fit.SOURCE+FLOW+".mcskin.bin", meshes=entries)
    for sid, suffix, output in (("main", "Form", form), ("toonHair", "Hair", hair), ("skirt", "", doc)):
        file = FLOW+suffix+".gltf"
        output["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonSilhouette.py"
        write_json(TOON / file, output)
        sources[sid]["path"] = fit.SOURCE+file
    (TOON / (FLOW+".bin")).write_bytes(data)
    (TOON / (FLOW+".mcskin.bin")).write_bytes(weights)
    for color in uvs:
        write_json(MATERIALS / ("Flow"+color+".material"), flow_material(color))
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)
    preset["name"] = "Gemini / Stage 25C / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
