"""
picked_springs.py
-----------------
Dispersion curves picked from the simulation (method of picked_curve.py) for four contacts between
container and internal mass: linear spring, cubic spring, z^19 spring and the real impact.

Every contact keeps ONE fixed coefficient; they are matched once, at s = 0.52 (same rms relative
displacement). The formula (orange) uses each contact's own k_c, see section 21 of ANALYSIS.md.
N = 50, eps = 0.3, no loss. Units k = m = D = 1.

Run from the repository root (needs numba):
    python Case_Comparison/picked_springs.py
Explanation: section 23 of ANALYSIS.md.
Output (Results_Case_Comparison/picked_springs/): two figures, picked_springs.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import branches as br
import compare_cases as cc
import picked_curve as pc
import power_spring as ps
import solve_cases as sc
from compare_cases import INK, Line2D, plt

N, EPS = ps.N, ps.EPS
SPEEDS = pc.SPEEDS
CONTACTS = ((2, 'Linear spring', '#00b894', 'D'), (4, 'Cubic spring z^3', '#f47230', '^'),
            (20, 'Spring z^19', '#257de0', 's'), (0, 'Impact', INK, 'o'))
SEEDS = 12                               # times ps.STARTS / ps.PARTS starts


def main():
    out = sc.result_dir('picked_springs')
    os.makedirs(out, exist_ok=True)
    cases = [(p, s) for p, *_ in CONTACTS for s, _ in SPEEDS]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        r = list(pool.map(ps.job, [(*c, seed + 100) for c in cases for seed in range(SEEDS)]))
    bare, kappa = br.modes(N)[0][1:], np.arange(1, N) / N
    data = {}
    for i, c in enumerate(cases):
        P, R = (sum(q[a] for q in r[SEEDS * i:SEEDS * (i + 1)]) for a in (0, 1))
        data[c] = P, R, *np.array([pc.pick(P[:, j], R[:, j]) for j in range(1, N)]).T

    rows = []
    mid = lambda v: 100 * np.nanmedian(np.abs(v))
    print('median difference, %: against own formula (lower, upper) | against the impact (container, lower, upper)')
    for s, _ in SPEEDS:
        for p, name, *_ in CONTACTS:
            _, _, c, low, high = data[p, s]
            _, _, c0, low0, high0 = data[0, s]
            k = float(ps.equivalent(p, ps.coefficient(p) if p else 0.0, s))
            a, b = pc.spring(bare, EPS, k)
            row = {'s': s, 'contact': name, 'k_formula': k, 'k_fitted': pc.fit(bare, low, high, EPS),
                   'formula_lower_%': mid(a / low - 1), 'formula_upper_%': mid(b / high - 1),
                   'impact_container_%': mid(c / c0 - 1), 'impact_lower_%': mid(low / low0 - 1), 'impact_upper_%': mid(high / high0 - 1)}
            rows.append(row)
            print(f"  s={s:g} {name:17s} k_c {k:.3g} fitted {row['k_fitted']:.3g} | {row['formula_lower_%']:.1f} {row['formula_upper_%']:.1f} | "
                  f"{row['impact_container_%']:.1f} {row['impact_lower_%']:.1f} {row['impact_upper_%']:.1f}; points {np.isfinite(low).sum()}; "
                  f'container jump at kappa/pi {kappa[1:][int(np.argmax(np.diff(c)))]:.2f} (step {np.diff(c).max():.2f})')
    cc.write_csv(os.path.join(out, 'picked_springs.csv'), rows)

    fig, axes = plt.subplots(3, 4, figsize=(16.5, 13), sharex=True, sharey=True, layout='constrained')
    fine = np.linspace(0.005, 1, 300)
    for col, (p, name, *_) in enumerate(CONTACTS):
        for ax, (s, _) in zip(axes[:, col], SPEEDS):
            _, R, _, low, high = data[p, s]
            br.draw(ax, kappa, R[:, 1:].T, -30)
            k = ps.equivalent(p, ps.coefficient(p) if p else 0.0, s)
            for line in pc.spring(2 * np.sin(fine * np.pi / 2), EPS, k):
                ax.plot(fine, line, color='#f47230', lw=1.6)
            ax.plot(kappa, high, 's', ms=4, mfc='none', color='#e0245e')
            ax.plot(kappa, low, '^', ms=4, mfc='none', color='#ffb000')
            ax.set_title(f'{name}, s = {s:g}: k_c = {k:.2g} k', fontsize=11)
            ax.set(ylim=(0, 4), xlim=(0, 1))
    for ax in axes[-1]:
        ax.set_xlabel('κ / π')
    for ax in axes[:, 0]:
        ax.set_ylabel('ω / ω0')
    fig.legend(handles=[Line2D([], [], ls='', marker='s', mfc='none', color='#e0245e', label='Picked: upper branch'),
                        Line2D([], [], ls='', marker='^', mfc='none', color='#ffb000', label='Picked: lower branch'),
                        Line2D([], [], color='#f47230', label="Formula: linear spring with the contact's own k_c")],
               loc='outside lower center', ncols=3)
    fig.suptitle(f'Relative motion: curves picked from the simulation (N = {N}, ε = {EPS})')
    cc.save(fig, out, '1_picked_on_maps.png')

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10), sharex=True, sharey=True, layout='constrained')
    for col, (s, name) in enumerate(SPEEDS):
        for p, label, color, m in CONTACTS:
            _, _, c, low, high = data[p, s]
            for v in (low, high):
                axes[0, col].plot(kappa, v, m, ms=4.5, mfc='none', color=color, label=label if v is low else None)
            axes[1, col].plot(kappa, c, m, ms=4.5, mfc='none', color=color, label=label)
        axes[0, col].set_title(f'{name} speed s = {s:g}: two branches (relative motion)', fontsize=11)
        axes[1, col].set_title('Container motion: highest peak', fontsize=11)
        axes[1, col].set_xlabel('κ / π')
        for ax in axes[:, col]:
            ax.set(ylim=(0, 3.5), xlim=(0, 1))
            ax.grid(True)
    for ax in axes[:, 0]:
        ax.set_ylabel('ω / ω0')
    axes[0, 0].legend(loc='upper left')
    fig.suptitle('Picked curves only: how close is each spring to the real impact?')
    cc.save(fig, out, '2_springs_against_impact.png')


if __name__ == '__main__':
    main()
