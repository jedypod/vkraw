"""Independent, deliberately direct ARI2 oracle (NumPy, float32 states/f64 fits).

Equations: Monno et al., Sensors 2017; Jin, Guo, Morel, IPOL 2021,
Algorithms 7-10. Cross-checked against the supplied MATLAB ARI2 and official
IPOL source (BSD-2-Clause, Copyright 2021 Qiyu Jin, Yu Guo, Gabriele Facciolo).
This implementation uses direct reflected stencil sums, no production code.
Adaptations: signed floats, epsilon=1e-4/255**2, inverse RMS, CFA-preserving
reflection, symmetric chroma criterion and separate saved best estimates.
"""
import numpy as np

EPS = 1e-4 / 255**2
RMS = 1e-3 / 255
WS = 1e-4 * 255
CG = 1e-10 / 255**3
BG = 1e-32 * 255**3
PATTERNS = {"RGGB": [0, 1, 1, 2], "GRBG": [1, 0, 2, 1],
            "GBRG": [1, 2, 0, 1], "BGGR": [2, 1, 1, 0]}


def shift(a, dx, dy):
    def reflected(n, d):
        if n == 1:
            return np.zeros(n, dtype=int)
        p = (np.arange(n) + d) % (2 * (n - 1))
        return np.minimum(p, 2 * (n - 1) - p)
    return a[np.ix_(reflected(a.shape[0], dy), reflected(a.shape[1], dx))]


def offsets(rx, ry, diagonal=False):
    return [(u + v, u - v) if diagonal else (u, v)
            for v in range(-ry, ry + 1) for u in range(-rx, rx + 1)]


def total(a, taps):
    # No sliding recurrences: each window is independently accumulated.
    xs, ys = sorted({x for x, _ in taps}), sorted({y for _, y in taps})
    if len(xs)*len(ys) == len(taps):
        row = sum(shift(a.astype(float), x, 0) for x in xs)
        return sum(shift(row, 0, y) for y in ys)
    out = np.zeros(a.shape, dtype=np.float64)
    for dx, dy in taps:
        out += shift(a.astype(np.float64), dx, dy)
    return out


def gaussian(a):
    g = np.exp(-np.arange(-2, 3, dtype=float)**2 / 8)
    g /= g.sum()
    row = sum(g[k + 2] * shift(a.astype(float), k, 0) for k in range(-2, 3))
    return sum(g[k + 2] * shift(row, 0, k) for k in range(-2, 3))


def lap(a, step):
    x, y = step
    # Match f32 arithmetic boundaries of the iterative image states.
    return (2 * a - shift(a, 2*x, 2*y) - shift(a, -2*x, -2*y)).astype('f4')


def guided(i, p, mask, taps, slope=None):
    i, p, m = i.astype(float), p.astype(float), mask.astype(float)
    n = np.maximum(total(m, taps), 1)
    si, sp = total(m*i, taps), total(m*p, taps)
    sii, sip, spp = total(m*i*i, taps), total(m*i*p, taps), total(m*p*p, taps)
    if slope is None:
        a = (sip/n - (si/n)*(sp/n)) / (np.maximum(sii/n-(si/n)**2, 0) + EPS)
    else:
        li, lp, f = (v.astype(float) for v in slope)
        nf = np.maximum(total(f, taps), 1)
        a = (total(f*li*lp, taps)/nf) / (total(f*li*li, taps)/nf + EPS)
    b = (sp - a*si)/n
    cost = (sii*a*a + b*b*n + spp + 2*a*b*si - 2*b*sp - 2*a*sip)/n
    d = 1 / np.maximum(np.sqrt(np.maximum(cost, 0)), RMS)
    den = total(d, taps) + WS
    return ((total(a*d, taps)/den)*i + total(b*d, taps)/den).astype('f4')


def criterion(previous, tentative, step, mask=None):
    err = [(a-b).astype('f4') for a, b in zip(previous, tentative)]
    if mask is not None:
        err = [(a*mask).astype('f4') for a in err]
    x, y = step
    m = sum(np.abs(a) for a in err).astype('f4')
    d = sum(np.abs(shift(a, x, y)-shift(a, -x, -y)) for a in err).astype('f4')
    m, d = gaussian(m), gaussian(d)
    if mask is not None:
        den = np.maximum(gaussian(mask), 1e-30)
        m, d = m/den*mask, d/den*mask
    return (m*m*d).astype('f4')


def blend(runs, base, targets):
    num = [np.zeros_like(base[0], dtype=float) for _ in base]
    den = np.zeros_like(num[0])
    for selected, best in runs:
        w = 1/(best.astype(float) + CG)
        den += w
        for n, s in zip(num, selected):
            n += w*s
    return [np.where(t, n/(den+BG), b).astype('f4')
            for n, b, t in zip(num, base, targets)]


def green(raw, colors):
    gmask = colors == 1
    runs = []
    for mlri in (False, True):
        for step in ((1, 0), (0, 1)):
            x, y = step
            avg = ((shift(raw, x, y)+shift(raw, -x, -y))/2).astype('f4')
            state = [np.where(gmask, raw, avg), np.where(gmask, avg, raw)]
            # A green site belongs to the adjacent line colour.
            lines = np.where(gmask, shift(colors, x, y), colors)
            selected = state[0].copy()
            best = np.full(raw.shape, np.inf, dtype='f4')
            for k in range(11):
                a, b = ((4+k, k) if mlri else (2+k, 1+k))
                taps = offsets(a, b) if x else offsets(b, a)
                tentative = [np.zeros_like(raw), np.zeros_like(raw)]
                laps = [lap(s, (-x, -y)) for s in state] if mlri else None
                for color in (0, 2):
                    mask = lines == color
                    for target in (0, 1):
                        slope = (laps[1-target], laps[target], mask & (gmask if target == 0 else ~gmask)) if mlri else None
                        q = guided(state[1-target], state[target], mask, taps, slope)
                        tentative[target][mask] = q[mask]
                c = criterion(state, tentative, step)
                next_state = []
                for target, q in enumerate(tentative):
                    measured = gmask if target == 0 else ~gmask
                    r = np.where(measured, raw-q, 0).astype('f4')
                    next_state.append(np.where(measured, raw, q+(shift(r, x, y)+shift(r, -x, -y))/2).astype('f4'))
                choose = (~gmask) & (c < best)
                selected[choose], best[choose] = next_state[0][choose], c[choose]
                state = next_state
            runs.append(([selected], best))
    return blend(runs, [raw], [~gmask])[0]


def chroma_stage(g, base, colors, diagonal):
    ng = colors != 1
    mask = ng if diagonal else np.ones_like(ng)
    targets = [colors == 2, colors == 0] if diagonal else [~ng, ~ng]
    steps = [(1, 1), (1, -1)] if diagonal else [(1, 0), (0, 1)]
    runs = []
    for mlri in (False, True):
        for direction, step in enumerate(steps):
            x, y = step
            state = [np.where(t, (shift(b, x, y)+shift(b, -x, -y))/2, b).astype('f4')
                     for b, t in zip(base, targets)]
            selected = [s.copy() for s in state]
            best = np.full(g.shape, np.inf, dtype='f4')
            guide = np.where(mask, g, 0).astype('f4')
            lg = lap(guide, step)
            for k in range(2):
                a, b = (2+k, k) if mlri else (2+k, 2+k)
                taps = offsets(b, a, diagonal) if direction else offsets(a, b, diagonal)
                tentative = []
                for color, s in zip((0, 2), state):
                    slope_mask = (colors == color) if diagonal else ng
                    slope = (lg, lap(s, step), slope_mask) if mlri else None
                    tentative.append(guided(guide, s, mask, taps, slope))
                c = criterion(state, tentative, step, mask if diagonal else None)
                next_state = []
                for q, b, t in zip(tentative, base, targets):
                    r = np.where(mask & ~t, b-q, 0).astype('f4')
                    next_state.append(np.where(t, q+(shift(r, x, y)+shift(r, -x, -y))/2, b).astype('f4'))
                choose = c < best
                for s, n in zip(selected, next_state):
                    s[choose] = n[choose]
                best[choose] = c[choose]
                state = next_state
            runs.append((selected, best))
    return blend(runs, base, targets)


def demosaic(raw, pattern='RGGB', intermediates=False):
    raw = np.asarray(raw, dtype='f4')
    y, x = np.indices(raw.shape)
    colors = np.asarray(PATTERNS[pattern])[(y % 2)*2+x % 2]
    g = green(raw, colors)
    base = [np.where(colors == c, raw, 0).astype('f4') for c in (0, 2)]
    diag = chroma_stage(g, base, colors, True)
    final = chroma_stage(g, diag, colors, False)
    rgb = np.stack([final[0], g, final[1]], axis=-1)
    if intermediates:
        return rgb, g, np.stack(diag, axis=-1)
    return rgb


def fixture_input(width, height, pattern, kind):
    y, x = np.indices((height, width))
    f = np.float32
    colors = np.asarray(PATTERNS[pattern])[(y % 2)*2+x % 2]
    if kind == 0:
        return (((x*17+y*31) % 97).astype('f4')/f(63)-f(.3)).astype('f4')
    if kind == 1:
        return np.asarray([-.1, .6, 1.3], dtype='f4')[colors]
    if kind == 2:
        return (f(.5) + ((x*17+y*31) % 7).astype('f4')*f(1e-7)).astype('f4')
    if kind == 3:
        return (f(-.2)+x.astype('f4')*f(.013)+y.astype('f4')*f(.007)).astype('f4')
    if kind == 4:
        return np.where(x > y, f(1.4), f(-.25)).astype('f4')
    if kind == 5:
        return np.where((x//2+y//2) % 2, f(2), f(-.5)).astype('f4')
    return (((x*17+y*31) % 97).astype('f4')/f(7)-f(1)).astype('f4')


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cases = [(2,2,0),(3,5,0),(27,25,0),(137,133,0)]
    cases += [(17,15,k) for k in range(1,7)]
    with args.output.open('w') as out:
        out.write('# Independent adapted ARI2 oracle: pattern,width,height,kind,x,y,R,G,B\n')
        for pattern in PATTERNS:
            for w,h,kind in cases:
                rgb = demosaic(fixture_input(w,h,pattern,kind), pattern)
                if not np.isfinite(rgb).all():
                    raise ValueError((pattern,w,h,kind))
                points = [(x,y) for y in range(h) for x in range(w)] if w < 30 else [(x,y) for y in [0,1,63,64,65,126,127,128,129,h-1] for x in [0,1,63,64,65,126,127,128,129,w-1]]
                for x,y in points:
                    out.write(','.join(map(str, [pattern,w,h,kind,x,y,*rgb[y,x]]))+'\n')
                print(pattern,w,h,kind,flush=True)
