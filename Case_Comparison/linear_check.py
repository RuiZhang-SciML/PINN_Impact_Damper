"""
linear_check.py
---------------
Is the chain without internal masses solved correctly? Compares the Newmark
solver with the exact solution, and the simulated dispersion with theory.

Run from the repository root:
    python Case_Comparison/linear_check.py --ndof 20 100

Exact solution: x_i(t) = v0 G_i1(t), see section 6 of ANALYSIS.md. Exact dispersion:
w = 2 sqrt(k/m) sin(kappa/2) at kappa = j pi/N, the vibration modes of a free-free chain.
Output: Results_Case_Comparison/linear_check/linear_check_N<ndof>.png, dispersion_N<ndof>.csv
"""

import argparse
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.fft import dct
from scipy.optimize import minimize_scalar

import compare_cases as cc
import exact_solution as es
import solve_cases as sc
from compare_cases import INK, plt


def mode_frequency(q, t, power, omega):
    """
    Frequency of one vibration mode: the cosine that fits the simulated modal velocity
    best (it starts at its maximum, because the chain starts with a velocity kick).
    The search is limited to the neighbourhood of the spectral peak, not to the theory.
    """
    def misfit(w):
        c = np.cos(w * t)
        return -(c @ q)**2 / (c @ c)

    i = int(np.argmax(power))
    lo, hi = omega[max(i - 1, 0)] + 1e-6, omega[i + 1]
    start = np.linspace(lo, hi, 41)
    best = start[int(np.argmin([misfit(w) for w in start]))]
    step = start[1] - start[0]
    return minimize_scalar(misfit, method='bounded', bounds=(max(lo, best - step), best + step),
                           options={'xatol': 1e-12}).x


def check(n, a, out):
    p = dict(ndof=n, m=1.0, mu=0.3, k=1.0, c=0.0, k_in=1.0, c_in=0.0, D=1.0, r=1.0,
             t_end=max(100.0, 5.0 * n), dt=a.dt, stride=max(1, int(round(0.05 / a.dt))))
    r = sc.solve('linear', -a.v0, p)
    w_mode, modes = es.chain_modes(p)
    phase = np.multiply.outer(r['t'], w_mode[1:])
    q0 = -a.v0 * modes[0]
    x = q0[0] * modes[:, 0] * r['t'][:, None] + (q0[1:] * np.sin(phase) / w_mode[1:]) @ modes[:, 1:].T
    v = q0[0] * modes[:, 0] + (q0[1:] * np.cos(phase)) @ modes[:, 1:].T
    E = r['E_chain_kin'] + r['E_chain_pot']
    kappa, omega, power = cc.dispersion_map(r)
    q = dct(r['vx'], type=2, axis=1, norm='ortho')[:, 1:]
    measured = np.array([mode_frequency(q[:, j], r['t'], power[:, j], omega) for j in range(n - 1)])
    exact = 2 * np.sqrt(p['k'] / p['m']) * np.sin(kappa / 2)
    print(f"N = {n}, {p['t_end']:g} s, Newmark step {a.dt:g} s")
    print(f"  displacement: largest error {np.abs(r['x'] - x).max():.1e} m "
          f"(largest displacement {np.abs(x).max():.1f} m)")
    print(f"  velocity:     largest error {np.abs(r['vx'] - v).max():.1e} m/s")
    print(f"  energy:       largest change {np.abs(E / E[0] - 1).max():.1e} (relative)")
    print(f"  dispersion:   {n - 1} modes, largest error {np.abs(measured - exact).max():.1e} rad/s, "
          f"{100 * np.abs(measured / exact - 1).max():.4f} %")
    cc.write_csv(os.path.join(out, f'dispersion_N{n}.csv'),
                 [{'mode': j + 1, 'kappa': kappa[j], 'omega_exact': exact[j],
                   'omega_simulated': measured[j], 'error': measured[j] - exact[j]}
                  for j in range(n - 1)])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), layout='constrained')
    ax = axes[0]
    for i, color in ((0, '#257de0'), (n // 2, '#f47230'), (n - 1, '#00b894')):
        ax.plot(r['t'], x[:, i], color=color, lw=1.8, label=f'Container {i + 1}')
        step = max(1, len(x) // 45)
        ax.plot(r['t'][::step], r['x'][::step, i], 'o', ms=3.5, mfc='none', mec=INK, mew=0.7)
    ax.plot([], [], 'o', ms=3.5, mfc='none', mec=INK, label='Newmark')
    ax.set(title=f'Displacement, N = {n} (lines: exact)', xlabel='Time (s)', ylabel='x (m)')
    ax.legend(loc='lower left', fontsize=9)
    ax = axes[1]
    s = omega <= 2.4
    ax.pcolormesh(kappa / np.pi, omega[s], 10 * np.log10(power[s] / power.max(0) + 1e-12),
                  cmap=cc.SEQUENTIAL, vmin=-30, vmax=0, shading='nearest', rasterized=True)
    fine = np.linspace(0, np.pi, 200)
    ax.plot(fine / np.pi, 2 * np.sin(fine / 2), color='#f47230', lw=1.4, label='Theory')
    ax.plot(kappa / np.pi, measured, 'o', ms=4 if n < 50 else 2.5, mfc='white', mec=INK, mew=0.8,
            label='Simulation')
    ax.set(title='Dispersion curve', xlabel='κ / π', ylabel='ω (rad/s)', xlim=(0, 1), ylim=(0, 2.4))
    ax.legend(loc='upper left')
    ax = axes[2]
    ax.semilogy(kappa / np.pi, np.maximum(np.abs(measured - exact), 1e-12), 'o', ms=4, color='#257de0')
    ax.set(title='Error of the simulated frequency', xlabel='κ / π', ylabel='|error| (rad/s)')
    ax.grid(True, axis='y')
    cc.save(fig, out, f'linear_check_N{n}.png')


def main():
    ap = argparse.ArgumentParser(description='Check of the linear chain.')
    ap.add_argument('--ndof', nargs='+', type=int, default=[20, 100])
    ap.add_argument('--v0', type=float, default=1.0)
    ap.add_argument('--dt', type=float, default=0.002)
    a = ap.parse_args()
    if min(a.ndof) < 2 or a.dt <= 0:
        ap.error('--ndof must be >= 2 and --dt positive')
    out = sc.result_dir('linear_check')
    os.makedirs(out, exist_ok=True)
    for n in a.ndof:
        check(n, a, out)


if __name__ == '__main__':
    main()
