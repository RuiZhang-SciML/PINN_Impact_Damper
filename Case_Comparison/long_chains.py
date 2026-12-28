"""
long_chains.py
--------------
Is the struck container regular and the pulled ones irregular in longer chains too?
Chains of 3 to 100 containers, container 1 struck with v0, eps = 0.3.

  alpha = v0 / (D w0), w0 = sqrt(k/m); units in the script: k = m = D = 1

Run from the repository root:
    python Case_Comparison/long_chains.py
Explanation: section 10 of ANALYSIS.md.
Output (Results_Case_Comparison/long_chains/):
  1_regularity.png, 2_energy.png, growth.csv, escape.csv, sharing.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

import compare_cases as cc
import exact_solution as es
import solve_cases as sc
from compare_cases import INK, plt

EPS = 0.3
KEPT = EPS / (1 + EPS)                  # energy share of mass 1 after its first impact
T_ESCAPE = {3: 3000.0, 20: 2000.0, 100: 600.0}       # run length by N
COLORS = {3: '#b5d3f7', 5: '#84b9f3', 10: '#4f9beb', 20: '#257de0', 50: '#17509a', 100: '#0c2f5e'}
ALPHAS = (1.5, 2, 3, 5, 10, 20)


def parameters(n, t_end, walls='all'):
    """walls: 'all', or the number of the only container whose mass hits its walls."""
    gaps = np.ones(n) if walls == 'all' else np.where(np.arange(1, n + 1) == walls, 1.0, np.inf)
    return dict(ndof=n, m=1.0, mu=EPS, k=1.0, D=gaps, t_end=t_end)


def growth(job):
    n, alpha, walls, t_end = job
    p = parameters(n, t_end, walls)
    r = es.solve(alpha, p, dt_out=1.0)
    return {'N': n, 'alpha': alpha, 'walls': walls, 't_end': t_end, 'impacts': len(r['impacts']),
            'growth_per_period': es.growth_rate(alpha, r['impacts'], p), 'energy_error': r['energy_error']}


def escape(job):
    """Time at which mass 1 has lost half of its bouncing energy (inf: not in this run)."""
    n, alpha = job
    hits = es.solve(alpha, parameters(n, T_ESCAPE[n]), dt_out=1.0)['impacts']
    own = hits[hits[:, 1] == 1]
    share = KEPT * ((own[:, 5] - own[:, 6]) / alpha)**2
    lost = np.flatnonzero(share < KEPT / 2)
    return ({'N': n, 'alpha': alpha, 'escape_time': own[lost[0], 0] if len(lost) else np.inf},
            own[:, 0], share)


def sharing(job):
    """Late bouncing energy of masses 2..N against equal sharing of what mass 1 leaves."""
    n, scaled, t_end = job
    alpha = scaled * np.sqrt(n)
    r = es.solve(alpha, parameters(n, t_end), dt_out=0.2)
    bounce = KEPT * (r['vx'] - r['vy'])**2 / alpha**2
    late = bounce[len(bounce) // 2:].mean(0)
    formula = (1 - 1 / (n * (1 + EPS)) - late[0]) / (3 * (n - 1))
    return {'N': n, 'alpha': alpha, 'alpha_over_sqrt_N': scaled, 't_end': t_end, 'share_mass_1': late[0],
            'share_others': late[1:].mean(), 'formula_others': formula, 'ratio': late[1:].mean() / formula}


def alpha_axis(ax, ticks):
    ax.set_xscale('log')
    ax.set_xticks(ticks, [f'{a:g}' for a in ticks])
    ax.minorticks_off()
    ax.set_xlabel('α = v0 / (D ω0)')
    ax.grid(True)


def fig_regularity(rows, places, out):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), layout='constrained', sharey=True)
    for ax, walls, title in ((axes[0], 1, 'Only the struck mass hits walls'),
                             (axes[1], 'all', 'All masses hit walls')):
        for n, color in COLORS.items():
            s = [r for r in rows if r['N'] == n and r['walls'] == walls]
            ax.plot([r['alpha'] for r in s], [r['growth_per_period'] for r in s], 'o-', ms=4, lw=1.4,
                    color=color, label=f'N = {n}')
        ax.set_title(title)
        alpha_axis(ax, ALPHAS)
    axes[0].set_ylabel('Growth of a small disturbance per natural period')
    axes[0].legend(ncols=2)
    for alpha, color in ((2, '#84b9f3'), (5, '#257de0'), (20, '#0c2f5e')):
        s = [r for r in places if r['alpha'] == alpha]
        axes[2].plot([r['walls'] for r in s], [r['growth_per_period'] for r in s], 'o-', ms=4, lw=1.4,
                     color=color, label=f'α = {alpha}')
    axes[2].set(title='Only ONE mass hits walls, N = 20', xlabel='Which container', xticks=[1, 5, 10, 15, 20])
    axes[2].grid(True)
    axes[2].legend(loc='upper right')
    axes[0].set_ylim(0, 5)
    fig.suptitle('Struck container regular, pulled containers irregular')
    cc.save(fig, out, '1_regularity.png')


def fig_energy(escapes, share, out):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), layout='constrained')
    ax = axes[0]
    for alpha, color in ((1.5, '#f9b48f'), (2.5, '#f47230'), (4, '#84b9f3'), (6, '#0c2f5e')):
        _, t, s = next(e for e in escapes if e[0]['N'] == 20 and e[0]['alpha'] == alpha)
        bins = np.geomspace(1, T_ESCAPE[20], 40)
        mid = np.sqrt(bins[1:] * bins[:-1])
        ax.plot(mid, np.interp(mid, t, s), color=color, lw=1.8, label=f'α = {alpha:g}')
    ax.axhline(KEPT, color=INK, ls=':', lw=1.2, label='ε/(1+ε)')
    ax.set(xscale='log', ylim=(0, 0.55), title='Bouncing energy of mass 1, N = 20', xlabel='ω0 t',
           ylabel='Share of input energy')
    ax.grid(True)
    ax.legend(ncols=2, loc='upper left')

    ax = axes[1]
    for n, color in ((3, '#f47230'), (20, '#257de0'), (100, '#0c2f5e')):
        s = [e[0] for e in escapes if e[0]['N'] == n]
        shift = {3: 0.985, 20: 1, 100: 1.015}[n]
        out_ = [(r['alpha'] * shift, r['escape_time']) for r in s if np.isfinite(r['escape_time'])]
        kept = [r['alpha'] * shift for r in s if np.isinf(r['escape_time'])]
        if out_:
            ax.plot(*np.array(out_).T, 'o', ms=5, color=color, label=f'N = {n}')
        ax.plot(kept, np.full(len(kept), T_ESCAPE[n] * 1.25), '^', ms=5, mfc='none', mec=color)
    ax.set(yscale='log', ylim=(5, 6000), title='Time until mass 1 has lost half (triangles: not lost by then)',
           ylabel='ω0 t')
    alpha_axis(ax, (1.5, 2, 2.5, 3, 4, 5, 6))
    ax.legend(loc='lower right')

    ax = axes[2]
    for n in (5, 10, 20, 50, 100):
        s = [r for r in share if r['N'] == n]
        ax.plot([r['alpha_over_sqrt_N'] for r in s], [r['ratio'] for r in s], 'o-', ms=4, lw=1.4,
                color=COLORS[n], label=f'N = {n}')
    ax.axhline(1, color=INK, ls='--', lw=1.1)
    ax.set(title='Bouncing energy of masses 2 to N', xlabel='α / √N', ylim=(0, 1.8),
           ylabel='Simulation / equal sharing of the rest')
    ax.grid(True)
    ax.legend(ncols=2, loc='lower left')
    cc.save(fig, out, '2_energy.png')


def main():
    out = sc.result_dir('long_chains')
    os.makedirs(out, exist_ok=True)
    grow_jobs = [(n, a, w, 300.0) for w in (1, 'all') for n in COLORS for a in ALPHAS]
    long_jobs = [(n, a, 1, 900.0) for n in COLORS for a in (5, 20)]
    place_jobs = [(20, a, c, 300.0) for a in (2, 5, 20) for c in (1, 2, 3, 4, 6, 8, 11, 14, 17, 19, 20)]
    base = (1.5, 2, 2.5, 3, 4, 5, 6)
    escape_jobs = [(n, a * s) for n in (100, 20, 3) for a in base for s in (1, 1.01, 0.99)]
    share_jobs = [(n, s, 1000.0) for n in (100, 50, 20, 10, 5) for s in (1.5, 1.0, 0.7, 0.4, 0.25)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        tasks = [pool.map(f, jobs) for f, jobs in ((sharing, share_jobs), (escape, escape_jobs),
                                                   (growth, grow_jobs), (growth, long_jobs), (growth, place_jobs))]
        share, escapes, rows, longer, places = (list(t) for t in tasks)
    cc.write_csv(os.path.join(out, 'growth.csv'), rows + longer + places)
    cc.write_csv(os.path.join(out, 'escape.csv'), [e[0] for e in escapes])
    cc.write_csv(os.path.join(out, 'sharing.csv'), share)

    def span(s):
        g = [r['growth_per_period'] for r in s]
        return f'{min(g):.2f} to {max(g):.2f}'

    print(f"Largest energy error: {max(r['energy_error'] for r in rows + longer + places):.0e}")
    print('Growth rate per natural period')
    for a in ALPHAS:
        print(f"  alpha {a:4g}: only struck {span([r for r in rows if r['alpha'] == a and r['walls'] == 1])}, "
              f"all {span([r for r in rows if r['alpha'] == a and r['walls'] == 'all'])}")
    for a in (5, 20):
        print(f"  only struck, alpha {a}: run 300 {span([r for r in rows if r['alpha'] == a and r['walls'] == 1])}, "
              f"run 900 {span([r for r in longer if r['alpha'] == a])}  (falls with time: no exponential growth)")
    print(f"  one pulled container at a time, N = 20: {span([r for r in places if r['walls'] != 1])}")
    print('Escape of mass 1: escaped runs, times')
    for n in (3, 20, 100):
        print(f'  N = {n}: ' + ', '.join(
            f"{a:g}: {sum(np.isfinite(t))}/3 {np.round(t, 0)}" for a in base
            for t in [[e[0]['escape_time'] for e in escapes if e[0]['N'] == n and abs(e[0]['alpha'] / a - 1) < 0.02]]))
    print('Others, simulation / equal sharing: ' + ', '.join(
        f"N={r['N']} a/sqrtN={r['alpha_over_sqrt_N']:g}: {r['ratio']:.2f}" for r in share))
    fig_regularity(rows, places, out)
    fig_energy(escapes, share, out)


if __name__ == '__main__':
    main()
