"""Stage 25K. Gathered silk sleeves above the original elbow cuffs, in bind-pose mm."""

from math import pi

import numpy as np
from scipy.interpolate import CubicSpline

from BuildGeminiToonOutfit import blend, circle, unit
from BuildGeminiToonShape import ramp


# Sleeve cap lining, outer ruffle, and short ivory sleeve in the 25D pattern.
CUTS = {"Lining": (0, 5), "Violet": (3, 5), "Ivory": (5, 10)}
PAD = .007
LIP = .12
SEAM = .34
# Extra support at the turned lip and where the fabric bunches above the band.
CAP = np.array([0., .04, .12, .32, .58, .82, 1.])
SILK = np.array([0., .043, .095, .165, .25, .36, .445, .53, .60,
                 .65, .70, .75, .79, .84, .91, 1.])


def gathers(a, t, sign):
    """Irregular flutes in the flared cap, easing out against the white silk."""
    phase = 10*a + .73*np.sin(3*a+.45*sign) + .32*sign + .55*t
    return np.cos(phase) + .24*np.sin(2*phase-.25) + .32*np.sin(6*a+.65*sign)


def tucks(a, t, sign):
    """Pinches from the cuff and loose diagonal folds below the gathered seam."""
    phase = 5*a + .64*np.sin(3*a+.53*sign) + .29*sign
    drift = phase + 2.8*t - 1.3*t*t
    upper = np.cos(drift) + .24*np.sin(2*drift-.6)
    lower = np.sin(6*a-3.6*t-.52*np.cos(2*a)+.24*sign)
    dart = t-.61+.135*np.sin(3*a-.5*sign)
    crease = np.exp(-(dart/.068)**2)*(.56+.44*np.cos(4*a-.15*sign))
    return upper, lower, crease


def sleeve(old, side):
    def rings(color):
        return old[color][CUTS[color][side]][0].reshape(-1, 56, 3)

    sign = 1-2*side
    a = circle(56)
    lining, cap, silk = map(rings, ("Lining", "Violet", "Ivory"))
    axis = unit(silk[-1].mean(0)-silk[0].mean(0))
    radial = unit(silk[1]-silk[1].mean(0))

    # A rolled edge, with the return close to the top on the visible side.
    # Keep the original aperture under the cap and the sleeve end under the cuff.
    outer = .28*cap[1]+.72*cap[0]
    outer += (2.35*gathers(a, 0., sign))[:, None]*radial
    outer += (1.45*np.sin(10*a+.61*sign))[:, None]*axis
    crest = outer - .83*axis - .71*radial
    back = outer - .22*axis - 1.65*radial
    inner = np.stack((lining[0], blend(lining[0], back, .65), back, crest))
    t = CAP[:, None]
    ruffle = blend(outer, silk[0], t[..., None])
    wave = (2.25+.78*gathers(a, t, sign))*np.sin(pi*t)
    ruffle += wave[..., None]*radial
    ruffle[0] = crest
    ruffle[-1] = silk[0]

    t = SILK[:, None]
    cloth = CubicSpline([0., .30, .76, 1.], silk)(SILK)
    upper, lower, crease = tucks(a, t, sign)
    volume = 3.4+2.2*upper*(1.-t)+2.65*lower*t-2.85*crease
    volume += 2.8*np.exp(-((t-.68)/.112)**2)
    volume *= ramp(.0, .30, t)*ramp(.87, .70, t)
    # Keep the inner arc clear of the bodice as the elbow swings back.
    cloth += (volume*(.25+.75*ramp(-.83, .16, np.cos(a))))[..., None]*radial
    cloth[-1] = silk[-1]
    return inner, ruffle, cloth


def sew(g, old):
    for side in (0, 1):
        inner, cap, silk = sleeve(old, side)
        _, _, j, w, _ = old["Ivory"][CUTS["Ivory"][side]]
        for color, rows, v in (("Lining", inner, np.linspace(0., LIP, len(inner))),
                               ("Violet", cap, blend(LIP, SEAM, CAP)),
                               ("Ivory", silk, blend(SEAM, 1., SILK))):
            # Split the UVs behind the arm. Both copies keep the same upper arm
            # joint and the original zero-weight forearm slot at the two ends.
            cols = np.arange(-14, 43) % 56
            g.panel(color, rows[:, cols], (j[0], w[0]), reverse=side == 0)
            normal = g.groups[color][-1][4].reshape(len(rows), len(cols), 3)
            normal[:, 0] = normal[:, -1] = unit(normal[:, 0]+normal[:, -1])
            u = np.linspace(.5*side+PAD, .5*(side+1)-PAD, len(cols))
            v = .75+PAD+(.25-2*PAD)*v
            g.uvs[color][-1] = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)


def masks():
    """Paint each sleeve on a half of the bottom quarter of the shared atlas."""
    y, x = np.indices((512, 2048))+.5
    sign = np.where(x < 1024, 1., -1.)
    a = ((x % 1024/2048-PAD)/(.5-2*PAD)-.25)*2*pi
    v = (y/2048-PAD)/(.25-2*PAD)
    t = (v-SEAM)/(1.-SEAM)
    upper, lower, crease = tucks(a, t, sign)
    shade = .42*ramp(.22, .0, t)+.51*ramp(.65, .88, t)+.37*crease
    shade += .38*ramp(-.22, -1., upper)*(1.-t)+.34*ramp(-.31, -.98, lower)*t
    light = .51*ramp(.1, 1., upper)*(1.-t)+.48*ramp(.02, .94, lower)*t
    glint = .45*ramp(.78, 1.12, upper)*ramp(.53, .16, t)

    # Long and short strokes fan out from the two gathered edges. Leave the
    # middle open so the ivory still reads as one broad field in a full shot.
    angle = a + .093*sign*np.cos(2*a+2.7*t)

    def tuck(y, start, end, root, tip, arch, width):
        s = np.clip((y-start)/(end-start), 0., 1.)
        bow = 4*s*(1.-s)
        delta = angle-blend(root, tip, s)-arch*bow
        span = width*bow**.73
        return ramp(0., .012+.37*span, span-abs(delta))

    shade += .77*tuck(t, -.05, .38, .88, .45, .028, .11)
    shade += .54*tuck(t, .01, .20, .91, 1.07, -.02, .041)
    shade += .62*tuck(t, -.03, .32, 2.28, 1.86, -.034, .087)
    shade += (.83+.09*sign)*tuck(t, .92, .48-.047*sign, 1.29, 1.91+.12*sign, -.054, .126+.019*sign)
    shade += (.64-.18*sign)*tuck(t, .83, .59+.022*sign, 1.36, .96, .05, .075)
    shade += .68*tuck(t, .81, .53, -.44, .42, .032, .14)
    shade += .64*tuck(t, .88, .66, 2.66, 2.09, -.07, .118)
    light += .7*tuck(t, .77, .41-.047*sign, 1.29, 1.96+.12*sign, -.07, .12)
    glint += .83*tuck(t, .14, .38, .88, .59, .024, .035)

    # Break up the light on the short flutes of the lavender ruffle.
    h = (v-LIP)/(SEAM-LIP)
    wave = gathers(a, h, sign)
    shadow = .50*ramp(.57, 1., h)+.47*ramp(.08, -1., wave)
    shadow += .72*ramp(-.49, -.68, wave)*ramp(.75, .02, h)
    shadow += .75*tuck(h, .99, .34, 1.48, 1.18, -.003, .072)
    shadow += .77*tuck(h, .92, .10, .95, 1.19, .04, .075)
    shadow += .68*tuck(h, .88, .24, 1.97, 1.81, .02, .059)
    shadow += .72*tuck(h, .98, .32, 2.54, 2.69, -.006, .07)
    shadow += .7*tuck(h, 1.08, .44, .28, .69, .04, .105)
    shine = .68*np.exp(-((h-.115)/.049)**2)+.58*ramp(.73, 1.1, wave)
    shine += .76*tuck(h, .83, .09, .85, 1.09, .04, .074)
    shade = np.where(v < SEAM, shadow, shade)
    light = np.where(v < SEAM, .74*ramp(-.23, 1., wave), light)
    glint = np.where(v < SEAM, shine, glint)
    rgb = np.stack((shade, light, glint), axis=-1)
    return np.rint(255*np.clip(rgb, 0., 1.)).astype(np.uint8)
