"""
picked_curve.py
---------------
The dispersion curve taken from the simulated map ONLY, then compared with the formula.

Picking, separately for every wavenumber (no formula, no mass ratio, no speed is used):
  container motion   the highest peak
  relative motion    find the deepest dip of the spectrum; the highest point below it is the lower
                     branch, the highest point above it the upper branch
Formula (orange): chain whose internal masses are held by linear springs k_c = 3 mr sigma^2 / D^2.
As a cross-check, k_c is also fitted to the picked points.

Real impact, N = 50, no loss. Units k = m = D = 1.

Run from the repository root (needs numba):
    python Case_Comparison/picked_curve.py
Explanation: section 22 of ANALYSIS.md.
Output (Results_Case_Comparison/picked_curve/): one figure per mass ratio, picked.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

import branches as br
import compare_cases as cc
import solve_cases as sc
from compare_cases import INK, Line2D, plt

N, W = br.N, br.W
SPEEDS = ((0.15, 'Low'), (0.52, 'Medium'), (1.5, 'High'))
EPS = (0.3, 1.0)
STARTS, PARTS = 48, 8
K = (W > 0.03) & (W < 6)
F = W[K]
BLUE, GREEN, ORANGE = '#0c2f5e', '#00b894', '#f47230'


def top(S, f):
    """Highest point after smoothing over a quarter of the width of the peak (0.03 to 0.4 w0)."""
    size = 5
    for _ in range(4):
        q = np.convolve(np.pad(S, size, mode='edge'), np.ones(size) / size, 'same')[size:-size]
        i = int(q.argmax())
        half = q > q[i] / 2
        a = i - int(np.argmax(np.r_[~half[i::-1], True]))
        b = i + int(np.argmax(np.r_[~half[i:], True]))
        size = int(np.clip(0.25 * (b - a), 2, 0.4 / W[1])) | 1
    return f[i]


def pick(P, R):
    """Container peak, lower and upper branch of the relative motion."""
    P, R = P[K], R[K]
    q = 10 * np.log10(br.smooth(R, 5) + 1e-30)
    dips, info = find_peaks(-q, prominence=2)
    if not len(dips):
        return top(P, F), np.nan, np.nan
    i = dips[int(info['prominences'].argmax())]
    low = top(R[:i], F[:i]) if i > 4 else np.nan
    return top(P, F), low, top(R[i:], F[i:])


def spring(bare, eps, k):
    b, c = bare**2 + k * (1 + eps) / eps, bare**2 * k / eps
    root = np.sqrt(b * b - 4 * c)
    return np.sqrt((b - root) / 2), np.sqrt((b + root) / 2)


def fit(bare, low, high, eps):
    """k_c that suits the picked points best (least absolute relative error)."""
    def cost(logk):
        a, b = spring(bare, eps, np.exp(logk))
        return np.nansum(np.abs(np.log(low / a))) + np.nansum(np.abs(np.log(high / b)))
    grid = np.linspace(np.log(1e-3), np.log(20), 200)
    x = grid[int(np.argmin([cost(g) for g in grid]))]
    return float(np.exp(minimize_scalar(cost, bounds=(x - 0.1, x + 0.1), method='bounded').x))


def main():
    out = sc.result_dir('picked_curve')
    os.makedirs(out, exist_ok=True)
    cases = [(e, s) for e in EPS for s, _ in SPEEDS]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        r = list(pool.map(br.job, [(N, e, s, 0, seed + 50, STARTS // PARTS) for e, s in cases for seed in range(PARTS)]))
    bare, kappa = br.modes(N)[0][1:], np.arange(1, N) / N
    rows, data = [], {}
    print('eps s | k_c formula, fitted | formula against picked points, median % (lower, upper, container to nearest line)')
    for i, (e, s) in enumerate(cases):
        P, R = (np.mean([q[a] for q in r[PARTS * i:PARTS * (i + 1)]], axis=0) for a in (0, 1))
        c, low, high = np.array([pick(P[:, j], R[:, j]) for j in range(1, N)]).T
        k = 3 * br.energy_scale(e, s)
        kf = fit(bare, low, high, e)
        a, b = spring(bare, e, k)
        near = np.minimum(np.abs(c / a - 1), np.abs(c / b - 1))
        d = [100 * np.nanmedian(np.abs(v)) for v in (a / low - 1, b / high - 1, near)]
        w90 = [100 * np.nanpercentile(np.abs(v), 90) for v in (a / low - 1, b / high - 1, near)]
        print(f'  {e:g} {s:g} | {k:.4f} {kf:.4f} | ' + ', '.join(f'{x:.1f} (90 % of points below {y:.0f})' for x, y in zip(d, w90)))
        data[e, s] = P, R, c, low, high, k, kf
        rows += [{'eps': e, 's': s, 'kappa_over_pi': kappa[j], 'container_peak': c[j], 'lower_picked': low[j], 'upper_picked': high[j],
                  'lower_formula': a[j], 'upper_formula': b[j]} for j in range(N - 1)]
    cc.write_csv(os.path.join(out, 'picked.csv'), rows)

    fine = np.linspace(0.005, 1, 300)
    wave = 2 * np.sin(fine * np.pi / 2)
    for e in EPS:
        fig, axes = plt.subplots(3, 3, figsize=(14, 13), sharex=True, sharey=True, layout='constrained')
        for col, (s, name) in enumerate(SPEEDS):
            P, R, c, low, high, k, kf = data[e, s]
            br.draw(axes[0, col], kappa, P[:, 1:].T)
            axes[0, col].plot(kappa, c, 'o', ms=4, mfc='none', color='#e0245e')
            axes[0, col].set_title(f'{name} speed s = {s:g}\n1. Container map: highest peak', fontsize=11)
            br.draw(axes[1, col], kappa, R[:, 1:].T)
            axes[1, col].plot(kappa, high, 's', ms=4, mfc='none', color='#e0245e')
            axes[1, col].plot(kappa, low, '^', ms=4, mfc='none', color='#ffb000')
            axes[1, col].set_title('2. Relative motion: highest peak above and below the dip', fontsize=11)
            ax = axes[2, col]
            for line in spring(wave, e, k):
                ax.plot(fine, line, color=ORANGE, lw=2)
            ax.plot(fine, wave, color=INK, ls='--', lw=1)
            ax.plot(fine, wave / np.sqrt(1 + e), color=INK, ls=':', lw=1.3)
            ax.plot(kappa, high, 's', ms=4, mfc='none', color=BLUE)
            ax.plot(kappa, low, '^', ms=4, mfc='none', color=BLUE)
            ax.plot(kappa, c, 'o', ms=3.5, color=GREEN)
            ax.set_title(f'3. Picked points and formula\nk_c = {k:.3g} k (fitted to the points: {kf:.3g} k)', fontsize=11)
            ax.grid(True)
            ax.set(xlabel='κ / π', ylim=(0, 4), xlim=(0, 1))
        for ax in axes[:, 0]:
            ax.set_ylabel('ω / ω0')
        fig.legend(handles=[Line2D([], [], ls='', marker='o', color=GREEN, label='Picked: container'),
                            Line2D([], [], ls='', marker='s', mfc='none', color=BLUE, label='Picked: upper branch'),
                            Line2D([], [], ls='', marker='^', mfc='none', color=BLUE, label='Picked: lower branch'),
                            Line2D([], [], color=ORANGE, lw=2, label='Formula: linear spring k_c'),
                            Line2D([], [], color=INK, ls='--', label='No internal mass'),
                            Line2D([], [], color=INK, ls=':', label='Locked mass')], loc='outside lower center', ncols=6)
        fig.suptitle(f'Dispersion curve picked from the simulation, real impact (N = {N}, ε = {e:g})')
        cc.save(fig, out, f'picked_eps{e:g}.png')


if __name__ == '__main__':
    main()
