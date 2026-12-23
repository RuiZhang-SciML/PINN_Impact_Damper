"""
chain_length.py
---------------
Does the number of containers change the impact behaviour?

Run from the repository root:
    python Case_Comparison/chain_length.py
    python Case_Comparison/chain_length.py --ndof 5 20 100 --v0 2 10

Two comparisons, because the energy of one struck container is shared by all N:
  same speed    v0 is the same for every chain, so long chains hold less energy
                per container
  same energy   v0 is multiplied by sqrt(N/20): same energy per container as a
                chain of 20
The time is max(100 s, 5 N s), so that waves cross every chain several times.
N = 1 is a single container and its mass: it has no dispersion curve.

Output (Results_Case_Comparison/<tag>/, default tag: chain_length):
  1_length_effect.png, 2_dispersion_maps.png, chain_length.csv
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

import compare_cases as cc
import impact_nonlinearity as im
import solve_cases as sc
from compare_cases import INK, MUTED, Line2D, plt

M, MU, K, D = 1.0, 0.3, 1.0, 1.0
N_REF = 20
COMPARISONS = ('same speed', 'same energy per container')


def run(job):
    kind, N, v_ref, v0, dt = job
    p = dict(ndof=N, m=M, mu=MU, k=K, c=0.0, k_in=K, c_in=0.0, D=D, r=1.0,
             t_end=max(100.0, 5.0 * N), dt=dt, stride=int(round(0.02 / dt)))
    r = sc.solve('impact', -v0, p)
    late = slice(len(r['t']) // 2, None)
    J, cell = np.abs(r['impacts'][:, 7]), r['impacts'][:, 1].astype(int) - 1
    z2 = np.sum((r['x'] - r['y'])**2, axis=0) * (r['t'][1] - r['t'][0])
    k_eq = np.bincount(cell, J, N) * D / np.maximum(z2, 1e-300)
    bounce = 0.5 * M * MU / (M + MU) * (r['vx'] - r['vy'])**2       # per container
    row = {'comparison': kind, 'N': N, 'v_ref': v_ref, 'v0': v0, 't_end': p['t_end'],
           'impacts': len(J),
           'k_eq_container_1': k_eq[0],
           'k_eq_median_others': np.median(k_eq[1:]) if N > 1 else np.nan,
           'bounce_energy_container_1': bounce[late, 0].mean() / (0.5 * M * v0**2),
           'bounce_energy_all': bounce[late].sum(1).mean() / (0.5 * M * v0**2),
           'kappa_points': N - 1, 'shift_percent': np.nan, 'width': np.nan}
    if N < 4:
        return row, None
    lin = sc.solve('linear', -1.0, p)
    top = 1.35 * 2 * np.sqrt(K / M)
    kappa, omega, power = cc.dispersion_map(r)
    ref = im.peak_frequencies(*cc.dispersion_map(lin)[1:], top)
    shift = 100 * (im.peak_frequencies(omega, power, top) / ref - 1)
    row.update(shift_percent=np.median(shift[kappa >= 0.3 * np.pi]),
               width=im.spectral_width(omega, power))
    s = omega <= top
    return row, (kappa, omega[s], power[s] / power.max(0))


def fig_effect(rows, speeds, out):
    panels = [('shift_percent', 'Frequency shift (%)'),
              ('k_eq_median_others', 'Equivalent spring, median\nof containers 2 to N (N/m)'),
              ('bounce_energy_container_1', 'Energy trapped as bouncing in\ncontainer 1 (share of input)')]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7), sharex=True, sharey='col',
                             layout='constrained')
    for line, kind in zip(axes, COMPARISONS):
        for ax, (key, label) in zip(line, panels):
            for v, color in zip(speeds, cc.SPEED_BLUES):
                s = [r for r in rows if r['comparison'] == kind and r['v_ref'] == v]
                N = sorted({r['N'] for r in s if np.isfinite(r[key])})
                y = [[r[key] for r in s if r['N'] == n] for n in N]
                ax.fill_between(N, [min(q) for q in y], [max(q) for q in y],
                                color=color, alpha=0.2, lw=0)
                ax.plot(N, [np.median(q) for q in y], 'o-', color=color, ms=5, lw=1.6)
            ref = {'shift_percent': 100 * (1 / np.sqrt(1 + MU / M) - 1),
                   'bounce_energy_container_1': MU / (M + MU)}.get(key)
            if ref is not None:
                ax.axhline(ref, color=MUTED, ls='--', lw=1.1)
            if key.startswith('k_eq'):
                ax.set_yscale('log')
            im.plain_log_ticks(ax)
            ax.set_title(kind.capitalize())
            ax.set_ylabel(label)
            ax.grid(True, axis='y')
    for ax in axes[1]:
        ax.set_xlabel('Number of containers N')
    fig.legend(handles=[Line2D([], [], marker='o', color=c, label=f'|v0| = {v:g} m/s at N = {N_REF}')
                        for v, c in zip(speeds, cc.SPEED_BLUES)]
               + [Line2D([], [], color=MUTED, ls='--', label='Theory for strong impacts')],
               loc='outside lower center', ncols=4)
    fig.suptitle('Effect of the chain length')
    cc.save(fig, out, '1_length_effect.png')


def fig_maps(maps, speeds, lengths, out):
    fig, axes = plt.subplots(len(speeds), len(lengths), squeeze=False, sharex=True, sharey=True,
                             figsize=(2.6 * len(lengths) + 1, 2.4 * len(speeds) + 0.8),
                             layout='constrained')
    q = np.linspace(0, np.pi, 200)
    W = im.chain_frequency(q, dict(k=K, m=M))
    for line, v in zip(axes, speeds):
        for ax, N in zip(line, lengths):
            kappa, omega, power = maps[N, v]
            mesh = ax.pcolormesh(kappa / np.pi, omega, 10 * np.log10(power + 1e-12),
                                 cmap=cc.SEQUENTIAL, vmin=-30, vmax=0, shading='nearest',
                                 rasterized=True)
            ax.plot(q / np.pi, W, '--', color=INK, lw=1)
            ax.plot(q / np.pi, W / np.sqrt(1 + MU / M), ':', color=INK, lw=1.2)
            ax.set(xlim=(0, 1), ylim=(0, omega[-1]))
        line[0].set_ylabel(f'v0 scale {v:g} m/s\nω (rad/s)')
    for ax, N in zip(axes[0], lengths):
        ax.set_title(f'N = {N}')
    for ax in axes[-1]:
        ax.set_xlabel('κ / π')
    fig.colorbar(mesh, ax=axes, shrink=0.7, label='Velocity power (dB, per κ)')
    fig.legend(handles=[Line2D([], [], color=INK, ls='--', label='No internal mass'),
                        Line2D([], [], color=INK, ls=':', label='Locked internal mass')],
               loc='outside lower center', ncols=2)
    fig.suptitle('Dispersion for different lengths, same energy per container')
    cc.save(fig, out, '2_dispersion_maps.png')


def main():
    ap = argparse.ArgumentParser(description='Effect of the number of containers.')
    ap.add_argument('--ndof', nargs='+', type=int, default=[1, 5, 10, 20, 50, 100])
    ap.add_argument('--v0', nargs='+', type=float, default=[1, 2, 10],
                    help='Up to three speeds [m/s]')
    ap.add_argument('--dt', type=float, default=0.004, help='Newmark time step [s]')
    ap.add_argument('--tag', default='chain_length')
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    lengths, speeds = sorted(set(a.ndof)), sorted({abs(v) for v in a.v0})
    if lengths[0] < 1 or speeds[0] <= 0 or len(speeds) > 3:
        ap.error('--ndof must be >= 1 and --v0 needs one to three nonzero speeds')
    out = sc.result_dir(a.tag)
    os.makedirs(out, exist_ok=True)

    jobs = []
    for N in lengths[::-1]:                                   # longest runs first
        for kind in COMPARISONS:
            for v in speeds:
                scale = np.sqrt(N / N_REF) if kind != COMPARISONS[0] else 1.0
                for e in (0, -0.005, 0.005) if N <= 20 else (0,):    # short chains scatter
                    jobs.append((kind, N, v, v * scale * (1 + e), a.dt))
    print(f'{len(jobs)} runs', flush=True)
    rows, maps = [], {}
    with ProcessPoolExecutor(a.jobs) as pool:
        for (kind, N, v, *_), (row, m) in zip(jobs, pool.map(run, jobs)):
            rows.append(row)
            if m is not None and kind == COMPARISONS[1]:
                maps.setdefault((N, v), m)
    rows.sort(key=lambda r: (COMPARISONS.index(r['comparison']), r['v_ref'], r['N']))
    for r in rows:
        if r['v0'] == r['v_ref'] or r['N'] > 20 or np.isclose(
                r['v0'], r['v_ref'] * np.sqrt(r['N'] / N_REF)):
            print(f"{r['comparison']:26s} N={r['N']:3d} v0={r['v0']:6.2f}  impacts={r['impacts']:6d}"
                  f"  shift={r['shift_percent']:+6.1f}%  k_eq={r['k_eq_median_others']:.3f}  width="
                  f"{r['width']:.2f}  trapped in container 1={r['bounce_energy_container_1']:.3f}")
    cc.write_csv(os.path.join(out, 'chain_length.csv'), rows)
    fig_effect(rows, speeds, out)
    long = [N for N in lengths if N >= 4]
    if long:
        fig_maps(maps, speeds, long, out)


if __name__ == '__main__':
    main()
