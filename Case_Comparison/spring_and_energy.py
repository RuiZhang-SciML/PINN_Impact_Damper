"""
spring_and_energy.py
--------------------
What "the stiffness of the equivalent spring depends on energy" means.

  1. k_c during one run after a strike: constant without loss, falling with loss (r = 0.7);
     k_c against energy for a linear, a cubic and a z^19 spring and for the impact
  2. dispersion of the four contacts at three energies. Every contact keeps its own FIXED
     coefficient; the four are matched once, at s = 0.52. Orange: each contact's own k_c.

Units k = m = D = 1, N = 50, eps = 0.3, no damping in the chain.

Run from the repository root (needs numba):
    python Case_Comparison/spring_and_energy.py
Explanation: section 21 of ANALYSIS.md.
Output (Results_Case_Comparison/spring_and_energy/): two figures
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import branches as br
import compare_cases as cc
import impact_effect as ie
import power_spring as ps
import solve_cases as sc
from compare_cases import INK, Line2D, plt

N, EPS, MR = ps.N, ps.EPS, ps.MR
SPEEDS = (0.15, 0.52, 1.5)
CONTACTS = ((2, 'Linear spring', '#00b894'), (4, 'Cubic spring z^3', '#f47230'), (20, 'Spring z^19', '#257de0'), (0, 'Impact', INK))


def stiffness(p, s):
    return ps.equivalent(p, ps.coefficient(p) if p else 0.0, s)


def strike_job(args):
    """3 mr sigma^2 / D^2 of the internal masses 2 to N against time, one strike."""
    level, r, seed = args
    alpha = level * np.sqrt(N) * (1 + 0.02 * (seed / 12 - 0.5))
    h = ie.history(N, ie.struck(N, alpha), 1000, r)
    return 3 * MR * ((h[:, 1] - h[:, 3])[:, 1:]**2).mean(1)


def main():
    out = sc.result_dir('spring_and_energy')
    os.makedirs(out, exist_ok=True)
    strikes = [(a, r) for a in ie.LEVELS for r in (1.0, 0.7)]
    maps = [(p, s) for p, *_ in CONTACTS for s in SPEEDS]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        a = pool.map(strike_job, [(*c, seed) for c in strikes for seed in range(12)], chunksize=4)
        b = pool.map(ps.job, [(*c, seed) for c in maps for seed in range(ps.PARTS)])
        a, b = list(a), list(b)
    k_time = {c: np.mean(a[12 * i:12 * (i + 1)], axis=0) for i, c in enumerate(strikes)}
    data = {c: [sum(q[j] for q in b[ps.PARTS * i:ps.PARTS * (i + 1)]) for j in (0, 1)] for i, c in enumerate(maps)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    t = np.arange(5001) * ie.STEP
    print('k_c / k after a strike, mean over 100-200, 400-500 and 900-1000')
    for (level, r), k in k_time.items():
        axes[0].semilogy(t[:len(k)], br.smooth(k, 101)[:len(t)], color=ie.SHADES[level], ls='-' if r == 1 else '--')
        print(f'  alpha/sqrt(N)={level} r={r}:', ' '.join(f'{k[int(i / ie.STEP):int((i + 100) / ie.STEP)].mean():.4f}' for i in (100, 400, 900)))
    axes[0].set(title='During one run, after a strike', xlabel='ω0 t', ylabel='k_c / k', xlim=(15, 980))
    axes[0].legend(handles=[Line2D([], [], color=c, label=f'α/√N = {v}') for v, c in ie.SHADES.items()]
                   + [Line2D([], [], color=INK, label='No loss (r = 1)'), Line2D([], [], color=INK, ls='--', label='Loss (r = 0.7)')], ncols=2, fontsize=9)
    s = np.logspace(-1.3, 0.4, 60)
    for p, name, color in CONTACTS:
        axes[1].loglog((s / 0.52)**2, [stiffness(p, v) for v in s], color=color,
                       label=f'{name}: E^{1 - 2 / p if p else 1:.2g}')
    axes[1].set(title='Between runs with different energy', xlabel='Energy / energy at s = 0.52', ylabel='k_c / k')
    axes[1].legend()
    for ax in axes:
        ax.grid(True)
    fig.suptitle('Stiffness of the equivalent linear spring')
    cc.save(fig, out, '1_stiffness.png')

    fig, axes = plt.subplots(3, 4, figsize=(16, 12), sharex=True, sharey=True, layout='constrained')
    fine = np.linspace(0.01, 1, 200)
    for col, (p, name, _) in enumerate(CONTACTS):
        for ax, v in zip(axes[:, col], SPEEDS):
            k = stiffness(p, v)
            im = br.draw(ax, np.arange(1, N) / N, data[p, v][1][:, 1:].T, -35)
            for line in ps.branches(2 * np.sin(fine * np.pi / 2), k):
                ax.plot(fine, line, color='#f47230', lw=1.4)
            ax.set_title(f'{name}, s = {v:g}: k_c = {k:.2g} k', fontsize=11)
            ax.set_ylim(0, 4)
    for ax in axes[-1]:
        ax.set_xlabel('κ / π')
    for ax in axes[:, 0]:
        ax.set_ylabel('ω / ω0')
    fig.colorbar(im, ax=axes, label='dB, per wavenumber', shrink=0.5)
    fig.suptitle(f'Same contact, three energies (relative motion, N = {N}, ε = {EPS}); orange: linear spring k_c')
    cc.save(fig, out, '2_four_contacts.png')
    print('k_c:', {name: [round(float(stiffness(p, v)), 4) for v in SPEEDS] for p, name, _ in CONTACTS})


if __name__ == '__main__':
    main()
