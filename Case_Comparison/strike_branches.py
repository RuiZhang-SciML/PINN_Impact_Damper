"""
strike_branches.py
------------------
Do the branches and widths of sections 15 and 16 also hold after a strike on container 1?
There the runs start with the energy shared equally; here everything starts at rest except
container 1, with speed v0 = alpha D w0 (each run within 2 % of the same alpha).

The first 1000 / w0 are left out, the next 3277 / w0 are analysed. The theory gets only the
measured s, the rms relative speed of internal masses 2 to N. Units k = m = D = 1, no loss.

Run from the repository root (needs numba):
    python Case_Comparison/strike_branches.py
Explanation: section 18 of ANALYSIS.md.
Output (Results_Case_Comparison/strike_branches/): 1_after_strike.png, strike.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np
from scipy.signal import find_peaks

import branch_width as bw
import branches as br
import compare_cases as cc
import solve_cases as sc
from compare_cases import Line2D, plt

L, W = bw.L, bw.W
LEVELS = (0.15, 0.45, 1.2)               # alpha / sqrt(N)
CASES = [(n, e, a) for n in (2, 5, 16) for e in (0.3, 1.0) for a in LEVELS] + [(50, 0.3, a) for a in LEVELS]
PARTS = 4


def job(args):
    n, eps, level, seed = args
    Q = br.modes(n)[1]
    rng = np.random.default_rng([seed, n, int(100 * level), int(10 * eps)])
    hann = np.hanning(L)[:, None]
    P, R, speed2, drift, starts = 0, 0, 0, 0, 8 if n < 50 else 4
    for _ in range(starts):
        x, vx, y, vy = (np.zeros(n) for _ in range(4))
        alpha = vx[0] = level * np.sqrt(n) * (1 + 0.02 * rng.uniform(-1, 1))
        br.run(x, vx, y, vy, eps, 0, 0.0, 0.0, 0.01, 20, 5000)
        out = br.run(x, vx, y, vy, eps, 0, 0.0, 0.0, 0.01, 20, 2 * L)
        speed2 = speed2 + (out[:, 1]**2).mean(0) / starts
        energy = (vx**2).sum() + eps * (vy**2).sum() + (np.diff(x)**2).sum()
        drift = max(drift, abs(energy / alpha**2 - 1))
        for i in (0, L // 2, L):
            P = P + np.abs(np.fft.rfft(out[i:i + L, 0] @ Q * hann, axis=0))**2
            R = R + np.abs(np.fft.rfft(out[i:i + L, 1] @ Q * hann, axis=0))**2
    return P, R, speed2, drift


def count(S):
    """Peaks with the limits of branches.py (15 dB, 2 dB) and the same smoothing in frequency."""
    q = br.smooth(S, 29)[(W > 0.03) & (W < 5)]
    return len(find_peaks(10 * np.log10(q / q.max() + 1e-12), prominence=2, height=-15)[0])


def fig_maps(data, out):
    chosen = [(5, 0.3), (16, 0.3), (50, 0.3), (16, 1.0)]
    fig, axes = plt.subplots(3, 4, figsize=(17, 12), sharex=True, sharey=True, layout='constrained')
    fine = np.linspace(0.01, 1, 200)
    k = (W > 0.03) & (W < 4)
    for col, (n, eps) in enumerate(chosen):
        for row, level in enumerate(LEVELS):
            ax = axes[row, col]
            P, _, s = data[n, eps, level]
            Z = np.array([br.smooth(P[:, j], 15)[k] for j in range(1, n)]).T
            im = ax.pcolormesh(np.arange(1, n) / n, W[k][::4], (10 * np.log10(Z / Z.max(0) + 1e-9))[::4], vmin=-25, vmax=0,
                               cmap=cc.SEQUENTIAL, shading='nearest', rasterized=True)
            for branch in br.spring_branches(2 * np.sin(fine * np.pi / 2), eps, s):
                ax.plot(fine, branch, color='#f47230', lw=1.4)
            ax.set_title(f'N = {n}, ε = {eps:g}, α = {level * np.sqrt(n):.1f} (s = {s:.2f})', fontsize=11)
            ax.set(ylim=(0, 4), xlim=(0, 1))
    for ax in axes[-1]:
        ax.set_xlabel('κ / π')
    for ax in axes[:, 0]:
        ax.set_ylabel('ω / ω0')
    fig.colorbar(im, ax=axes, label='dB, per wavenumber', shrink=0.5)
    fig.legend(handles=[Line2D([], [], color='#f47230', label='Two branches of the equivalent spring, measured s')],
               loc='outside lower center')
    fig.suptitle('Container motion after a strike on container 1')
    cc.save(fig, out, '1_after_strike.png')


def main():
    out = sc.result_dir('strike_branches')
    os.makedirs(out, exist_ok=True)
    jobs = [(*c, seed) for c in CASES for seed in range(PARTS)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        results = list(pool.map(job, jobs))
        sums, points = [], []
        for i, (n, eps, level) in enumerate(CASES):
            r = results[PARTS * i:PARTS * (i + 1)]
            speed2 = np.mean([q[2] for q in r], axis=0)
            s = np.sqrt(speed2[1:].mean())
            sums.append((sum(q[0] for q in r), sum(q[1] for q in r), s, np.sqrt(speed2[0]), max(q[3] for q in r)))
            points += [(b, eps, s) for b in br.modes(n)[0][1:]]
        theory = iter(list(pool.map(bw.theory, points, chunksize=8)))
    rows, data = [], {}
    print('                      speeds: mass 1 | others | equal sharing')
    for (n, eps, level), (P, R, s, s1, drift) in zip(CASES, sums):
        data[n, eps, level] = P, R, s
        equal = np.sqrt(level**2 * n * (1 - 1 / (n * (1 + eps))) / (3 * n - 2) * (1 + eps) / eps)
        shift, ratio, a, b = [], [], [], []
        for j in range(1, n):
            (peak, G), (peak_t, G_t, _) = bw.width(P[:, j]), next(theory)
            shift.append(100 * abs(peak / peak_t - 1))
            if min(G, G_t) > 0.012:
                ratio.append(G / G_t)
            a.append(count(P[:, j]))
            b.append(count(R[:, j]))
        a, b = np.array(a), np.array(b)
        rows.append({'N': n, 'eps': eps, 'alpha': level * np.sqrt(n), 's_mass_1': s1, 's': s, 's_equal_sharing': equal,
                     'peak_error_median_%': np.median(shift), 'width_ratio_median': np.median(ratio) if ratio else np.nan,
                     'container_one_%': 100 * np.mean(a == 1), 'container_two_%': 100 * np.mean(a == 2),
                     'internal_two_%': 100 * np.mean(b == 2), 'internal_more_%': 100 * np.mean(b > 2), 'energy_error': drift})
        v = rows[-1]
        print(f"  N={n:2d} eps={eps:g} alpha={v['alpha']:.2f}: {s1:.2f} | {s:.2f} | {equal:.2f}; peak error {v['peak_error_median_%']:.1f} %, "
              f"width/theory {v['width_ratio_median']:.2f} ({len(ratio)}); container one {v['container_one_%']:.0f} two {v['container_two_%']:.0f} %; "
              f"internal two {v['internal_two_%']:.0f} more {v['internal_more_%']:.0f} %; energy error {drift:.0e}")
    cc.write_csv(os.path.join(out, 'strike.csv'), rows)
    fig_maps(data, out)


if __name__ == '__main__':
    main()
