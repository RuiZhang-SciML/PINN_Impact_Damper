"""
impact_distribution.py
----------------------
How many impacts happen in each container of the chain?

Run from the repository root:
    python Case_Comparison/impact_distribution.py                 # 100 containers
    python Case_Comparison/impact_distribution.py --ndof 20 --t-end 100

Late impacts are irregular, so each speed is repeated with v0 changed by up to
0.5 %: the figure shows the mean and the range. Two times are shown: when the
first wave reaches the far end (about N seconds) and --t-end.

Output (Results_Case_Comparison/<tag>/, default tag: distribution_N<ndof>):
  1_impacts_per_container.png, 2_histogram.png, impacts_per_container.csv
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

import compare_cases as cc
import exact_solution as es
import solve_cases as sc
from compare_cases import plt


def run(job):
    v0, p = job
    return es.solve(-v0, p, dt_out=0.05)['impacts']


def main():
    ap = argparse.ArgumentParser(description='Number of impacts in each container.')
    ap.add_argument('--ndof', type=int, default=100)
    ap.add_argument('--v0', nargs='+', type=float, default=[1, 2, 10])
    ap.add_argument('--mu', type=float, default=0.3)
    ap.add_argument('--gap', type=float, default=1.0)
    ap.add_argument('--t-end', type=float, help='Default: 5 N seconds')
    ap.add_argument('--repeats', type=int, default=6)
    ap.add_argument('--tag')
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    n, speeds = a.ndof, sorted({abs(v) for v in a.v0})
    t_end = a.t_end or 5.0 * n
    if n < 2 or a.repeats < 1 or min(speeds + [a.mu, a.gap, t_end]) <= 0:
        ap.error('--ndof must be >= 2 and the other parameters positive')
    times = sorted({min(float(n), t_end), t_end})
    p = dict(ndof=n, m=1.0, mu=a.mu, k=1.0, D=a.gap, t_end=t_end)
    shifts = np.linspace(-0.005, 0.005, a.repeats) if a.repeats > 1 else [0.0]
    with ProcessPoolExecutor(a.jobs) as pool:
        res = list(pool.map(run, [(v * (1 + s), p) for v in speeds for s in shifts]))
    out = sc.result_dir(a.tag or f'distribution_N{n}')
    os.makedirs(out, exist_ok=True)

    cell = np.arange(1, n + 1)
    table = [{'container': i} for i in cell]
    fig1, ax1 = plt.subplots(len(times), len(speeds), squeeze=False, sharex=True, layout='constrained',
                             figsize=(4.6 * len(speeds), 3.2 * len(times)))
    fig2, ax2 = plt.subplots(1, len(speeds), squeeze=False, layout='constrained',
                             figsize=(4.6 * len(speeds), 3.8))
    for q, v in enumerate(speeds):
        hits = res[q * a.repeats:(q + 1) * a.repeats]
        for row, t in enumerate(times):
            count = np.array([np.bincount(h[h[:, 0] <= t, 1].astype(int), minlength=n + 1)[1:]
                              for h in hits])
            mean, total = count.mean(0), count.sum(1).mean()
            for entry, m, lo, hi in zip(table, mean, count.min(0), count.max(0)):
                entry.update({f'v{v:g}_t{t:g}_mean': m, f'v{v:g}_t{t:g}_min': lo,
                              f'v{v:g}_t{t:g}_max': hi})
            others = mean[1:]
            first = 100 * mean[0] / total if total else 0.0
            thirds = [100 * s.sum() / total if total else 0.0 for s in np.array_split(mean, 3)]
            print(f'|v0|={v:g} m/s, 0-{t:g} s: {total:.0f} impacts; container 1: {mean[0]:.0f} '
                  f'({first:.0f}%); containers 2-{n}: median {np.median(others):.0f}, '
                  f'{others.min():.0f} to {others.max():.0f}; never hit: {(mean == 0).sum()}; '
                  f'share of near/middle/far third: '
                  + ' / '.join(f'{s:.0f}%' for s in thirds))
            ax = ax1[row, q]
            ax.fill_between(cell[1:], count.min(0)[1:], count.max(0)[1:], color='#cce3fd', lw=0,
                            step='mid')
            ax.step(cell[1:], others, where='mid', color='#257de0', lw=1.3)
            ax.set_ylim(0, 1.25 * max(count[:, 1:].max(), 1))
            ax.annotate(f'Container 1: {mean[0]:.0f}', (0.97, 0.92), xycoords='axes fraction',
                        ha='right', color='#b4470f')
            ax.set_title(f'|v0| = {v:g} m/s, first {t:g} s')
            ax.grid(True, axis='y')
        last = np.concatenate([np.bincount(h[:, 1].astype(int), minlength=n + 1)[2:] for h in hits])
        ax = ax2[0, q]
        ax.hist(last, bins=20, color='#257de0', edgecolor='white', weights=np.full(len(last), 1 / a.repeats))
        ax.set(title=f'|v0| = {v:g} m/s, first {t_end:g} s',
               xlabel='Impacts in a container (without container 1)')
        ax.grid(True, axis='y')
    for ax in ax1[:, 0]:
        ax.set_ylabel('Impacts')
    for ax in ax1[-1]:
        ax.set_xlabel('Container')
    ax2[0, 0].set_ylabel('Number of containers')
    fig1.suptitle(f'Impacts in containers 2 to {n} (line: mean, band: range of {a.repeats} runs)')
    cc.write_csv(os.path.join(out, 'impacts_per_container.csv'), table)
    cc.save(fig1, out, '1_impacts_per_container.png')
    cc.save(fig2, out, '2_histogram.png')


if __name__ == '__main__':
    main()
