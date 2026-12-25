"""
quantity_and_spring.py
----------------------
Two checks of the dispersion maps (irregular motion, energy shared equally, no loss):

  1. Does it matter whether displacement, velocity or acceleration is used?
     And the container, the internal mass itself, or its motion relative to the container?
  2. Does a nonlinear spring in place of the impact give more branches than a linear one?
     Peaks are counted down to 15 dB and down to 40 dB below the highest.

Run from the repository root (needs numba):
    python Case_Comparison/quantity_and_spring.py
Explanation: section 19 of ANALYSIS.md.
Output (Results_Case_Comparison/quantity_and_spring/): two figures, peaks.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np
from scipy.signal import find_peaks

import branches as br
import compare_cases as cc
import solve_cases as sc
from compare_cases import Line2D, plt

N, W, L = 50, br.W, br.L
SPEEDS = (0.15, 0.52, 1.5)
SPRINGS = ((2, 'Linear spring'), (4, 'Cubic spring z^3'), (20, 'Spring z^19'), (0, 'Impact'))
STARTS, PARTS = 32, 4
K = (W > 0.05) & (W < 9)


def job(args):
    """Velocity spectra of container, relative motion and internal mass."""
    eps, s, p, seed = args
    (w, Q), T = br.modes(N), br.energy_scale(eps, s)
    A = br.spring_size(p, T) if p else 0.0
    rng = np.random.default_rng([seed, p, int(1000 * s), int(10 * eps)])
    hann = np.blackman(L)[:, None]                                  # low leakage, for weak peaks
    S = [0, 0, 0]
    for _ in range(STARTS // PARTS):
        q = rng.normal(size=N) * np.sqrt(T) * np.where(w > 1e-6, 1 / np.maximum(w, 1e-6), 0)
        x, vx, vy = Q @ q, rng.normal(size=N) * np.sqrt(T), rng.normal(size=N) * np.sqrt(T / eps)
        z = (rng.gamma(1 / p, T / A, N)**(1 / p) * rng.choice([-1, 1], N)) if p else rng.uniform(-1, 1, N)
        out = br.run(x, vx, x - z, vy, eps, p, A, 0.0, 0.01, 20, 3 * L)
        for i in range(0, 2 * L + 1, L // 2):
            X, Z = (np.fft.rfft(out[i:i + L, a] @ Q * hann, axis=0) for a in (0, 1))
            for a, F in enumerate((X, Z, X - Z)):
                S[a] = S[a] + np.abs(F)**2
    return S


def peaks(S, floor, dip=2.0):
    q = 10 * np.log10(br.smooth(S, 7)[K] / br.smooth(S, 7)[K].max() + 1e-15)
    return W[K][find_peaks(q, prominence=dip, height=-floor)[0]]


def show(ax, S, vmin):
    Z = np.array([br.smooth(S[:, j], 5)[K] for j in range(1, N)]).T
    return ax.pcolormesh(np.arange(1, N) / N, W[K], 10 * np.log10(Z / Z.max(0) + 1e-15), vmin=vmin, vmax=0,
                         cmap=cc.SEQUENTIAL, shading='nearest', rasterized=True)


def lines(ax, eps, s):
    fine = np.linspace(0.01, 1, 200)
    for branch in br.spring_branches(2 * np.sin(fine * np.pi / 2), eps, s):
        ax.plot(fine, branch, color='#f47230', lw=1.3)


def finish(fig, axes, im, out, name):
    for ax in axes[-1]:
        ax.set_xlabel('κ / π')
    for ax in axes[:, 0]:
        ax.set_ylabel('ω / ω0')
    fig.colorbar(im, ax=axes, label='dB, per wavenumber', shrink=0.5)
    fig.legend(handles=[Line2D([], [], color='#f47230', label='Formula with the equivalent linear spring')], loc='outside lower center')
    cc.save(fig, out, name)


def main():
    out = sc.result_dir('quantity_and_spring')
    os.makedirs(out, exist_ok=True)
    cases = [(0.3, s, p) for p, _ in SPRINGS for s in SPEEDS] + [(1.0, s, 0) for s in SPEEDS]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        r = list(pool.map(job, [(*c, seed) for c in cases for seed in range(PARTS)]))
    data = {c: [sum(q[a] for q in r[PARTS * i:PARTS * (i + 1)]) for a in range(3)] for i, c in enumerate(cases)}
    factor = {'displacement': np.r_[0, W[1:]**-2.0][:, None], 'velocity': np.ones((len(W), 1)),
              'acceleration': W[:, None]**2}
    parts = ('container', 'relative', 'internal')

    print('Main peak from displacement and acceleration against velocity: median and largest shift, %')
    for eps in (0.3, 1.0):
        for s in SPEEDS:
            for a, part in enumerate(parts):
                top = {q: np.array([W[K][br.smooth((data[eps, s, 0][a] * f)[:, j], 7)[K].argmax()] for j in range(1, N)])
                       for q, f in factor.items()}
                d = [100 * np.abs(top[q] / top['velocity'] - 1) for q in ('displacement', 'acceleration')]
                print(f'  eps={eps:g} s={s:g} {part:9s}', ' '.join(f'{np.median(v):.1f}/{v.max():.0f}' for v in d))

    rows = []
    print('Mean number of peaks per wavenumber, within 15 dB | 40 dB')
    for p, name in SPRINGS:
        for s in SPEEDS:
            text = []
            for a, part in enumerate(parts[:2]):
                n = [np.mean([len(peaks(data[0.3, s, p][a][:, j], f)) for j in range(1, N)]) for f in (15, 40)]
                text.append(f'{part} {n[0]:.1f} | {n[1]:.1f}')
                for j in range(1, N):
                    rows.append({'spring': name, 's': s, 'motion': part, 'kappa_over_pi': j / N,
                                 'peaks_15dB': ' '.join(f'{v:.2f}' for v in peaks(data[0.3, s, p][a][:, j], 15)),
                                 'peaks_40dB': ' '.join(f'{v:.2f}' for v in peaks(data[0.3, s, p][a][:, j], 40))})
            q = peaks(data[0.3, s, p][1][:, N // 2], 40)
            print(f'  {name:17s} s={s:g}: ' + '; '.join(text) + f'; example relative, kappa = pi/2: {q[:8].round(2)}')
    cc.write_csv(os.path.join(out, 'peaks.csv'), rows)

    fig, axes = plt.subplots(3, 3, figsize=(13, 12), sharex=True, sharey=True, layout='constrained')
    for row, (a, part) in enumerate(((0, 'container'), (2, 'internal mass'), (1, 'internal minus container'))):
        for ax, (q, f) in zip(axes[row], factor.items()):
            im = show(ax, np.nan_to_num(data[1.0, 0.52, 0][a] * f, posinf=0), -25)
            lines(ax, 1.0, 0.52)
            ax.set_title(f'{part}: {q}', fontsize=11)
            ax.set_ylim(0, 4)
    fig.suptitle('Real impact, s = 0.52, ε = 1: the same runs in different quantities')
    finish(fig, axes, im, out, '1_quantity.png')
    fig, axes = plt.subplots(3, 4, figsize=(16, 12), sharex=True, sharey=True, layout='constrained')
    for col, (p, name) in enumerate(SPRINGS):
        for ax, s in zip(axes[:, col], SPEEDS):
            im = show(ax, data[0.3, s, p][1], -50)
            lines(ax, 0.3, s)
            ax.set_title(f'{name}, s = {s:g}', fontsize=11)
            ax.set_ylim(0, 8)
    fig.suptitle('Relative motion of the internal mass, same energy (ε = 0.3, 50 dB range to show weak branches)')
    finish(fig, axes, im, out, '2_springs.png')


if __name__ == '__main__':
    main()
