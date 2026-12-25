"""
impact_times.py
---------------
Impact times of every container, checked with two independent solvers.

Run from the repository root:
    python Case_Comparison/impact_times.py                      # 100 containers
    python Case_Comparison/impact_times.py --ndof 20 --v0 10
    python Case_Comparison/impact_times.py --ndof 20 --v0 10 --log impact_log_high.csv

Solvers (free masses, no damping, no energy loss):
  Newmark   solve_cases.py: small time steps, impact located inside the step
  exact     exact_solution.py: exact motion between impacts, no time-step error

Impacts are matched container by container, in order. The solvers "agree" until the
first impact, in any container, on another wall or more than --tol apart in time.
After that, single impact times cannot be trusted: tiny errors grow exponentially.
The run with v0 changed by 1e-10 (relative) shows this limit for the exact solver.

Output (Results_Case_Comparison/<tag>/, default tag: impact_times_N<ndof>):
  1_impact_times.png          every impact: time against container
  2_time_difference.png       difference between the solvers for each impact
  impacts_v<speed>.csv        every impact: container, number, wall, times, agreement
  containers_v<speed>.csv     per container: first impact, count, mean interval
"""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

import compare_cases as cc
import exact_solution as es
import solve_cases as sc
from compare_cases import INK, Line2D, plt

ORANGE, BLUE = '#f47230', '#257de0'


def exact_impacts(p, v0):
    r = es.solve(v0, p)
    return r['impacts'][:, [0, 1, 2, 7]], r['energy_error']


def newmark_impacts(p, v0, dt):
    q = {**p, 'dt': dt, 'stride': max(1, int(round(0.02 / dt)))}
    r = sc.solve('impact', v0, q)
    return r['impacts'][:, [0, 1, 2, 7]], np.abs(r['x'] - r['y']).max()


def match(ref, other, n, tol):
    """
    Pair the impacts of each container in order. Returns
    pairs: rows [time in ref, container, |time difference|], and
    t_agree: time of the first impact in any container that does not match.
    """
    pairs, t_agree = [], np.inf
    for i in range(1, n + 1):
        a, b = ref[ref[:, 1] == i], other[other[:, 1] == i]
        q = min(len(a), len(b))
        bad = (np.abs(a[:q, 0] - b[:q, 0]) > tol) | (a[:q, 2] != b[:q, 2])
        good = int(np.argmax(bad)) if bad.any() else q
        for s in (a, b):
            if len(s) > good:
                t_agree = min(t_agree, s[good, 0])
        pairs += [[a[c, 0], i, abs(a[c, 0] - b[c, 0])] for c in range(good)]
    pairs = np.array(pairs).reshape(-1, 3)
    return pairs[pairs[:, 0] < t_agree], t_agree


def read_log(path):
    """Impact log of the PINN simulation: time, container, wall, impulse."""
    with open(path, newline='') as f:
        return np.array([[float(r[c]) for c in ('t_global', 'dof', 'wall_sign', 'impulse_x')]
                         for r in csv.DictReader(f)]).reshape(-1, 4)


def run(job):
    kind, p, v0, dt = job
    if kind == 'exact':
        return exact_impacts(p, v0)
    if kind == 'shifted':
        return exact_impacts(p, v0 * (1 + 1e-10))
    return newmark_impacts(p, v0, dt)


def tables(v, ref, newmark, t_agree, n, out):
    rows, cells = [], []
    for i in range(1, n + 1):
        a, b = ref[ref[:, 1] == i], newmark[newmark[:, 1] == i]
        for c in range(max(len(a), len(b))):
            ta = a[c, 0] if c < len(a) else np.nan
            tb = b[c, 0] if c < len(b) else np.nan
            rows.append({'container': i, 'impact_number': c + 1,
                         'wall': int((a if c < len(a) else b)[c, 2]),
                         'time_exact': ta, 'time_newmark': tb, 'difference': tb - ta,
                         'solvers_agree': bool(max(ta, tb) < t_agree)})
        cells.append({'container': i,
                      'first_impact_exact': a[0, 0] if len(a) else np.nan,
                      'first_impact_newmark': b[0, 0] if len(b) else np.nan,
                      'impacts_exact': len(a), 'impacts_newmark': len(b),
                      'impacts_while_solvers_agree': int((a[:, 0] < t_agree).sum()),
                      'mean_interval_exact': np.diff(a[:, 0]).mean() if len(a) > 1 else np.nan})
    if rows:
        cc.write_csv(os.path.join(out, f'impacts_v{v:g}.csv'), rows)
    cc.write_csv(os.path.join(out, f'containers_v{v:g}.csv'), cells)
    return cells


def main():
    ap = argparse.ArgumentParser(description='Impact times of every container.')
    ap.add_argument('--ndof', type=int, default=100, help='Number of containers')
    ap.add_argument('--v0', nargs='+', type=float, default=[1, 2, 10])
    ap.add_argument('--m', type=float, default=1.0)
    ap.add_argument('--mu', type=float, default=0.3)
    ap.add_argument('--k', type=float, default=1.0)
    ap.add_argument('--gap', type=float, default=1.0)
    ap.add_argument('--t-end', type=float, default=100.0)
    ap.add_argument('--dt', type=float, default=0.002, help='Newmark time step [s]')
    ap.add_argument('--tol', type=float, default=0.02, help='Allowed time difference [s]')
    ap.add_argument('--log', help='PINN impact log (CSV) to check; needs one --v0')
    ap.add_argument('--tag')
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    speeds, n = sorted({abs(v) for v in a.v0}), a.ndof
    if n < 1 or min(speeds + [a.m, a.mu, a.k, a.gap, a.t_end, a.dt, a.tol]) <= 0:
        ap.error('all parameters must be positive and --v0 nonzero')
    if a.log and len(speeds) != 1:
        ap.error('--log needs exactly one --v0')
    p = dict(ndof=n, m=a.m, mu=a.mu, k=a.k, c=0.0, k_in=a.k, c_in=0.0, D=a.gap, r=1.0,
             t_end=a.t_end)
    out = sc.result_dir(a.tag or f'impact_times_N{n}')
    os.makedirs(out, exist_ok=True)

    kinds = [('newmark', a.dt), ('newmark', 2 * a.dt), ('exact', None), ('shifted', None)]
    jobs = [(kind, p, -v, dt) for v in speeds for kind, dt in kinds]
    with ProcessPoolExecutor(a.jobs) as pool:
        res = list(pool.map(run, jobs))

    cols = len(speeds)
    fig1, ax1 = plt.subplots(1, cols, figsize=(4.4 * cols + 0.4, 5), sharey=True,
                             squeeze=False, layout='constrained')
    fig2, ax2 = plt.subplots(1, cols, figsize=(4.4 * cols + 0.4, 4.2), sharey=True,
                             squeeze=False, layout='constrained')
    print(f'{n} containers, {a.t_end:g} s. "Agree" = every container, within {a.tol:g} s')
    for q, v in enumerate(speeds):
        (fine, travel), (coarse, _), (ref, e_err), (moved, _) = res[4 * q:4 * q + 4]
        cmp = [(f'Newmark, step {a.dt:g} s', BLUE, fine),
               (f'Newmark, step {2 * a.dt:g} s', '#84b9f3', coarse),
               ('Exact, v0 changed by 1e-10', cc.MUTED, moved)]
        if a.log:
            cmp.append(('PINN log', ORANGE, read_log(a.log)))
        print(f'\n|v0| = {v:g} m/s: exact solver {len(ref)} impacts (energy error {e_err:.0e}); '
              f'largest |x - y| in Newmark {travel:.6f} m')
        limit = None
        for label, color, other in cmp:
            pairs, t_agree = match(ref, other, n, a.tol)
            limit = t_agree if limit is None else limit
            worst = pairs[:, 2].max() if len(pairs) else 0.0
            until = 'the end' if np.isinf(t_agree) else f'{t_agree:.1f} s'
            print(f'  {label:28s} {len(other):5d} impacts, agrees until {until}: '
                  f'{len(pairs)} impacts, largest difference {worst:.1e} s')
            ax2[0, q].semilogy(pairs[:, 0], np.maximum(pairs[:, 2], 1e-14), '.', ms=4,
                               color=color, zorder=2 if color != BLUE else 3)
        cells = tables(v, ref, fine, limit, n, out)
        shown = [c for c in cells if c['container'] in
                 {1, 2, 3, 5, 10, 20, 50, 100, n // 2, n - 1, n}]
        print('  container  first impact exact / Newmark (s)   impacts exact / Newmark')
        for c in shown:
            print(f"  {c['container']:9d}  {c['first_impact_exact']:10.4f} / "
                  f"{c['first_impact_newmark']:10.4f}          "
                  f"{c['impacts_exact']:5d} / {c['impacts_newmark']:5d}")

        ax = ax1[0, q]
        ax.plot(ref[:, 0], ref[:, 1], 'o', ms=4.5, mfc='none', mec=ORANGE, mew=0.8)
        ax.plot(fine[:, 0], fine[:, 1], '.', ms=2.6, color=BLUE)
        if np.isfinite(limit):
            for b in (ax, ax2[0, q]):
                b.axvline(limit, color=INK, ls='--', lw=1.2)
        ax2[0, q].axhline(a.tol, color=cc.MUTED, ls=':', lw=1)
        for b in (ax, ax2[0, q]):
            b.set(title=f'|v0| = {v:g} m/s', xlabel='Time (s)', xlim=(0, a.t_end))
    ax1[0, 0].set_ylabel('Container')
    ax1[0, 0].set_ylim(n + 0.5, 0.5)
    ax2[0, 0].set_ylabel('Time difference from the exact solver (s)')
    line = Line2D([], [], color=INK, ls='--', label='Newmark and exact agree up to here')
    fig1.legend(handles=[Line2D([], [], marker='o', ls='', mfc='none', mec=ORANGE, label='Exact'),
                         Line2D([], [], marker='.', ls='', color=BLUE, label='Newmark'), line],
                loc='outside lower center', ncols=3)
    fig1.suptitle('Every impact in every container')
    fig2.legend(handles=[Line2D([], [], marker='.', ls='', ms=8, color=c, label=s)
                         for s, c, _ in cmp] + [line], loc='outside lower center', ncols=3)
    fig2.suptitle('Impact time difference, impacts that still match')
    print()
    cc.save(fig1, out, '1_impact_times.png')
    cc.save(fig2, out, '2_time_difference.png')


if __name__ == '__main__':
    main()
