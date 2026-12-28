"""
three_links.py
--------------
Impact, nonlinearity and dispersion curve in one relation. Derived in THEORY.md, part 5. Nothing is fitted.

    n = d ln w / d ln E = (p / 2) [1 - 2 tan(kappa/2) v_g / w] = (p / 2) * (share of the wave's elastic energy in the contact)

p: energy exponent of the contact stiffness (impact 1, z^3 1/2, linear 0). W = 2 sin(kappa/2).

  0. algebra (sympy), and the same relation for the complex frequencies of the kinetic formula
  1. simulation: n from three energies against n from the slope of the curve at one energy
  2. the way back: speed of the internal masses read from the dispersion curve

Units k = m = D = 1, N = 50, no loss.
Run from the repository root (needs numba, sympy):
    python Case_Comparison/three_links.py
Output (Results_Case_Comparison/three_links/): one figure, printed tables
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import branches as br
import compare_cases as cc
import impact_dispersion as gas
import law_study as ls
import nonlinearity_law as nl
import solve_cases as sc
from compare_cases import INK, plt

N, FACTOR, HALF = 50, 1.15, 0.15                                  # containers, step of the speed, half window in ln W
BARE, Q = br.modes(N)
W = BARE[1:]
EXPONENT = {0: 1.0, 4: 0.5}                                       # contact -> p
CUBE = br.spring_size(4, br.energy_scale(0.3, 0.5))
CASES = [(0, e, s) for e in (0.3, 1.0) for s in (0.2, 0.35, 0.6, 1.0, 1.7)] + [(4, 0.3, s) for s in (0.2, 0.6, 1.7)]
COLORS = ['#0e3d7e', '#257de0', '#00b894', '#f47230', '#b23a8f']


def index(w, W, eps, c):
    """Nonlinearity index over p/2 from the law, c = contact stiffness / m_r."""
    return c * (w**2 - W**2 / (1 + eps)) / (w**2 * (2 * w**2 - W**2 - c))


def algebra():
    import sympy as sp
    w, W, c, e = sp.symbols('w W c epsilon', positive=True)
    law = w**4 - w**2 * (W**2 + c) + c * W**2 / (1 + e)
    by_c = -sp.diff(law, c) * c / (sp.diff(law, w) * w)           # d ln w / d ln c
    by_W = -sp.diff(law, W) * W / (sp.diff(law, w) * w)           # d ln w / d ln W
    on = sp.solve(law, c)[0]                                      # stiffness read from a point of the curve
    z = ((1 + e) * w**2 - W**2) / (e * w**2)                      # relative / container amplitude, exact
    share = (e / (1 + e) * c * z**2) / (e / (1 + e) * c * z**2 + W**2)
    print('0. d ln w/d ln W + 2 d ln w/d ln c = 1:', sp.simplify((by_W + 2 * by_c - 1).subs(c, on)) == 0,
          '; 2 d ln w/d ln c = energy share of the contact:', sp.simplify((2 * by_c - share).subs(c, on)) == 0)
    print('   stiffness from the curve: c =', sp.factor(on))


def kinetic(eps, s, W, w):
    """Complex frequency from the kinetic response, W^2 (1 - eps w^2 G) = (1 + eps) w^2, by the secant method."""
    def f(w):
        G = gas.response(np.array([w]), s)[0]
        return W**2 * (1 - eps * w * w * G) - (1 + eps) * w * w
    a, b = w, w * (1 + 1e-4)
    for _ in range(60):
        fa, fb = f(a), f(b)
        if abs(fb - fa) < 1e-300:
            break
        a, b = b, b - fb * (b - a) / (fb - fa)
        if abs(b - a) < 1e-13:
            break
    return b


def reading(eps):
    """Tables speed against frequency (both over W) of the sharp line, lower and upper branch, from the kinetic formula."""
    out = []
    for grid, w in ((np.geomspace(20, 0.2, 400), 1 / np.sqrt(1 + eps) + 0j), (np.geomspace(0.03, 1, 400), 1 + 0j)):
        rows = []
        for u in grid:
            w = kinetic(eps, u, 1.0, w)
            if rows and (abs(w.real - rows[-1][1]) > 0.05 or not np.isfinite(w)):
                break
            rows.append((u, w.real))
        u, w_ = np.array(rows).T
        end = int(np.argmin(w_)) if grid[0] > 1 else int(np.argmax(w_))   # monotonic part
        first = int(np.argmax(w_[:end + 1])) if grid[0] > 1 else int(np.argmin(w_[:end + 1]))
        out.append((w_[first:end + 1], u[first:end + 1]))
    return out


def read_speed(line, below, tables):
    s = np.full(len(line), np.nan)
    for flag, (w, u) in zip((1, 0), tables):
        o, k = np.argsort(w), below == flag
        s[k] = W[k] * np.interp(line[k] / W[k], w[o], u[o], left=np.nan, right=np.nan)
    return s


def job(args):
    p, eps, s, seed = args
    rng = np.random.default_rng([seed, 51, p, int(100 * eps)])     # same random numbers for the three speeds
    dt, every = (0.01, 20) if s < 1.2 else (0.005, 20)
    length = int(round(ls.SPAN / (dt * every)))
    hann, P, R, w2 = np.hanning(length)[:, None], 0, 0, 0
    for _ in range(4):
        state = nl.start(rng, N, eps, s, p, CUBE)
        for _ in range(2):
            out = br.run(*state, eps, p, CUBE if p else 0.0, 0.0, dt, every, length)
            P = P + np.abs(np.fft.rfft(out[:, 0] @ Q * hann, axis=0)[:900])**2
            R = R + np.abs(np.fft.rfft(out[:, 1] @ Q * hann, axis=0)[:900])**2
            w2 += (out[:, 1]**2).mean() / 8
    return P, R, w2


def curves(parts, eps):
    P, R = (np.sum([q[i] for q in parts], axis=0) for i in (0, 1))
    v = ls.peaks(P, R, eps)
    return v[0], np.where(v[3] > 0, v[2], v[1]), v[3]


def two_ways(low, mid, high, ratio, flags):
    """n from the energy and d ln w / d ln W from the slope, both averaged over the same window of ln W; third: one branch
    in the whole window at all three energies."""
    direct, slope, x = np.log(high / low) / ratio, np.full(N - 1, np.nan), np.log(W)
    mean, pure, flags = np.full(N - 1, np.nan), np.zeros(N - 1, bool), np.array(flags)
    for j in range(4, N - 1):
        k = (np.abs(x - x[j]) < HALF) & np.isfinite(direct) & np.isfinite(mid)
        k[:4] = False
        if k.sum() >= 4 and np.ptp(x[k]) > HALF:
            slope[j], mean[j] = np.polyfit(x[k], np.log(mid[k]), 1)[0], direct[k].mean()
            pure[j] = np.ptp(flags[:, k]) == 0
    return mean, slope, pure


def scaled(a, b, factor):
    """b(factor W) / (factor a(W)) - 1: zero if the curve grows in proportion when W and the bouncing frequency grow together."""
    k = np.arange(4, N - 1)
    k = k[(W[k] * factor < W[-1])]
    return np.interp(W[k] * factor, W, b) / (factor * a[k]) - 1


def main():
    algebra()
    print('   Kinetic formula, complex frequency: d ln w/d ln W + d ln w/d ln s')
    for W0, s, guess in ((1.5, 0.3, 1.5 - 0.01j), (0.4, 0.8, 0.35 - 0.001j), (1.0, 0.6, 1.0 - 0.05j)):
        h, w = 1e-4, kinetic(0.3, s, W0, guess)
        a = (np.log(kinetic(0.3, s, W0 * (1 + h), w)) - np.log(kinetic(0.3, s, W0 * (1 - h), w))) / (2 * h)
        b = (np.log(kinetic(0.3, s * (1 + h), W0, w)) - np.log(kinetic(0.3, s * (1 - h), W0, w))) / (2 * h)
        print(f'   W={W0:g} s={s:g}: w = {w:.4f}, {a:.4f} + {b:.4f} = {a + b:.6f}')
    out = sc.result_dir('three_links')
    os.makedirs(out, exist_ok=True)
    runs = [(p, e, s * f) for p, e, s in CASES for f in (1 / FACTOR, 1, FACTOR)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        r = list(pool.map(job, [(*c, k) for c in runs for k in range(8)]))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5), layout='constrained')

    print('1. n from the energy against n from the slope: median absolute difference, median n | sharp line, broad band')
    print('2. speed read from the sharp line / true speed (waves with law index > 0.02)')
    ax, ax2, ax3 = axes[0, 0], axes[0, 1], axes[1, 0]
    pooled, scaling, tables = {0: [[], []], 4: [[], []]}, {(p, b, q): [] for p in (0, 4) for b in (0, 1) for q in (0, 1)}, {e: reading(e) for e in (0.3, 1.0)}
    for i, (p, e, s) in enumerate(CASES):
        sets = [r[8 * (3 * i + q):8 * (3 * i + q) + 8] for q in range(3)]
        got = [np.mean([q[2] for q in x]) for x in sets]
        c = [curves(x, e) for x in sets]
        half = EXPONENT[p] / 2
        text = []
        for b in (0, 1):
            low, mid, high = (q[b].copy() for q in c)
            if b:                                                  # broad band only where it is the same branch at all speeds
                same = (c[0][2] == c[1][2]) & (c[1][2] == c[2][2])
                mid[~same] = np.nan
            f = np.sqrt((got[2] / got[0])**EXPONENT[p])
            for q, right in ((high, 0), (low, 1)):                 # right = 1: control, the energy is not raised
                q = scaled(low, q, f)
                scaling[p, b, right] += list(q[np.isfinite(q)])
            n, slope, pure = two_ways(low, mid, high, np.log(got[2] / got[0]), [q[2] for q in c])
            pred = half * (1 - slope)
            ok = np.isfinite(n + pred) & pure
            text.append(f'{np.median(np.abs(n - pred)[ok]):.3f} of {np.median(n[ok]):+.3f} ({ok.sum()})' if ok.any() else 'none')
            if b == 0:
                jump = np.isfinite(n + pred) & ~pure
                ax.plot(pred[jump], n[jump], '.', ms=5, color='#c4c4c4')
                pooled[p][0] += list(pred[ok])
                pooled[p][1] += list(n[ok])
                color = '#5f5f5f' if p else COLORS[i % 5]
                ax.plot(pred[ok], n[ok], 'D' if p else ('o' if e == 0.3 else 's'), ms=5, mfc='none', color=color)
                if p == 0 and e == 0.3:
                    ax2.semilogx(np.sqrt(3) * s / W[ok], n[ok], 'o', ms=5, mfc='none', color=color, label=f'Energy change, s = {s:g}')
                    ax2.semilogx(np.sqrt(3) * s / W[ok], pred[ok], 'x', ms=5, color=color)
        line = c[1][0]
        if p == 0:
            true, below = np.sqrt(got[1]), c[1][2]
            law = np.where(below > 0, *ls.law(W, e, true))
            use = (index(law, W, e, 3 * got[1]) / 2 > 0.02) & (np.arange(N - 1) >= 4)
            stiff = line**2 * (W**2 - line**2) / (W**2 / (1 + e) - line**2)
            for name, q in (('spring', np.sqrt(np.where(stiff > 0, stiff, np.nan) / 3)), ('kinetic', read_speed(line, below, tables[e]))):
                good = use & np.isfinite(q)
                seen = np.median(q[good]) if good.sum() > 2 else np.nan
                text.append(f'{name} {seen / true:.2f} ({good.sum()} of {use.sum()})')
                ax3.loglog(true, seen, 'o' if e == 0.3 else 's', ms=9, mew=2, mfc='none' if name == 'spring' else COLORS[i % 5], color=COLORS[i % 5])
        print(f'   {"impact" if p == 0 else "z^3   "} eps={e:g} s={s:g}:', ' | '.join(text))
    for p, (a, b) in pooled.items():
        a, b = np.array(a), np.array(b)
        print(f'   all sharp lines, {"impact" if p == 0 else "z^3"}: correlation {np.corrcoef(a, b)[0, 1]:.3f}, slope {np.sum(a * b) / np.sum(a * a):.3f}, rms difference {np.sqrt(np.mean((a - b)**2)):.3f}, n from {b.min():.2f} to {b.max():.2f}')
    print('   Scaling without slopes, difference in %: median, 90 % of the waves | control without the change of energy')
    for p in (0, 4):
        for b in (0, 1):
            x, y = (100 * np.abs(scaling[p, b, q]) for q in (0, 1))
            print(f'   {"impact" if p == 0 else "z^3   "} {"broad band" if b else "sharp line"}: {np.median(x):.1f} {np.percentile(x, 90):.1f} | {np.median(y):.1f} {np.percentile(y, 90):.1f}  ({len(x)} waves)')
    ax.plot([-0.06, 0.2], [-0.06, 0.2], color=INK, lw=1.5, label='Relation')
    ax.plot([], [], 'o', color=INK, mfc='none', label='Impact, ε = 0.3')
    ax.plot([], [], 's', color=INK, mfc='none', label='Impact, ε = 1')
    ax.plot([], [], 'D', color='#5f5f5f', mfc='none', label='Contact z³')
    ax.plot([], [], '.', color='#c4c4c4', label='Line jumps between branches')
    ax.set(xlim=(-0.06, 0.2), ylim=(-0.06, 0.2), title='A. Nonlinearity read in two ways (container line)', xlabel='n from the slope of one curve', ylabel='n from a change of the energy')
    x = np.geomspace(0.1, 40, 300)
    lo, hi = ls.law(1.0, 0.3, x / np.sqrt(3))
    ax2.semilogx(x, index(lo, 1.0, 0.3, x**2) / 2, color=INK, lw=2, label='Law, lower branch')
    ax2.semilogx(x, index(hi, 1.0, 0.3, x**2) / 2, color=INK, lw=2, ls='--', label='Law, upper branch')
    ax2.set(title='B. Nonlinearity along the curve, impact, ε = 0.3 (crosses: from the slope)', xlabel='√3 s / Ω', ylabel='n')
    ax3.loglog([0.15, 2.5], [0.15, 2.5], color=INK, lw=1.5, label='Exact reading')
    ax3.plot([], [], 'o', color=INK, mfc='none', label='Spring law (circle ε = 0.3, square ε = 1)')
    ax3.plot([], [], 'o', color=INK, label='Kinetic formula')
    ax3.set(title='C. Speed of the internal masses read from the dispersion curve', xlabel='True s', ylabel='s from the curve')
    ax, k = axes[1, 1], np.linspace(0.01, np.pi, 400)
    for w, name in zip(ls.law(2 * np.sin(k / 2), 0.3, 0.5), ('Lower', 'Upper')):
        pic = ax.scatter(k / np.pi, w, c=index(w, 2 * np.sin(k / 2), 0.3, 0.75) / 2, cmap=cc.SEQUENTIAL, vmin=-0.1, vmax=0.5, s=22)
    ax.plot(k / np.pi, 2 * np.sin(k / 2) / np.sqrt(1.3), color='#8a8a8a', ls=':', label='Separating line')
    ax.set(title='D. Flat parts are nonlinear, sloping parts are linear (law, ε = 0.3, s = 0.5)', xlabel='κ / π', ylabel='ω / ω₀')
    fig.colorbar(pic, ax=ax, label='Nonlinearity n')
    for ax in axes.flat:
        ax.grid(True)
        ax.legend(fontsize=9)
    fig.suptitle('Impact, nonlinearity and dispersion curve: one relation, nothing fitted')
    cc.save(fig, out, 'three_links.png')


if __name__ == '__main__':
    main()
