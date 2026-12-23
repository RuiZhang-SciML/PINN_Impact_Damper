"""
analytical.py
-------------
Closed-form results for the impact chain, each tested against the exact wave
equation or against a Newmark simulation. The derivations are in ANALYSIS.md.

Run from the repository root:
    python Case_Comparison/analytical.py

Output: Results_Case_Comparison/analytical/analytical.png and a printed table.
"""

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.optimize import brentq

import compare_cases as cc
import impact_nonlinearity as im
import solve_cases as sc
from compare_cases import INK, plt

P = dict(m=1.0, mu=0.3, k=1.0, D=1.0)
M_R = P['m'] * P['mu'] / (P['m'] + P['mu'])       # reduced mass
W0 = np.sqrt(P['k'] / P['m'])
OVERSHOOT = 1.2743                                # largest value of the integrated Airy function


def top_strong(kappa, J):
    """Top branch for large J: w = w_f + J k kappa^2 (3 pi - 2 kappa) / (12 D m^2 w^2)."""
    wf = im.free_flight_frequency(J, P)
    c = J * P['k'] * kappa**2 * (3 * np.pi - 2 * kappa) / (12 * P['D'] * P['m']**2)
    return brentq(lambda w: w**3 - wf * w**2 - c, wf, wf + c / wf**2 + 1e-9)


def weak(kappa, J, n=1):
    """Branch born from harmonic n for small J."""
    return im.chain_frequency(n * kappa, P) / n + J / (np.pi * P['m'] * n**2 * P['D'])


def gap_impulse():
    """J at which the bouncing frequency passes the top of the locked chain."""
    return 8 * M_R * P['D'] / np.pi * np.sqrt(P['k'] / (P['m'] + P['mu']))


def simulate(n, v0, t_end, dt=0.004):
    return sc.solve('impact', -v0, dict(P, ndof=n, c=0.0, k_in=1.0, c_in=0.0, r=1.0,
                                        t_end=t_end, dt=dt, stride=5))


def main():
    out = sc.result_dir('analytical')
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4), layout='constrained')

    # 1. Top branch against impulse
    ax, q = axes[0, 0], np.pi / 2
    J = np.geomspace(0.02, 4, 60)
    exact = np.array([im.wave_frequencies(q, j, P, 0.3)[-1] for j in J])
    strong = np.array([top_strong(q, j) for j in J])
    ax.plot(J, exact, color=INK, lw=2.4, label='Wave equation, solved numerically')
    ax.plot(J, weak(q, J), '--', color=im.BLUE, label='Weak-impact formula')
    ax.plot(J, strong, '--', color=im.ORANGE, label='Strong-impact formula')
    ax.axvline(gap_impulse(), color=cc.MUTED, ls=':', lw=1.2)
    ax.annotate(f'J* = {gap_impulse():.2f}', (gap_impulse(), 9), xytext=(5, 0),
                textcoords='offset points', color='#666666')
    ax.set_yscale('log')
    ax.set(title='Top branch at κ = π/2', xlabel='Impulse J (N s)', ylabel='ω (rad/s)')
    im.plain_log_ticks(ax)
    ax.legend(loc='upper left')
    print('Top branch, largest error over kappa:')
    qs = np.linspace(0.05, 1, 20) * np.pi
    for j in (0.02, 0.05, 0.14, 0.8, 1.2, 2.0):
        w = np.array([im.wave_frequencies(k, j, P, 0.05)[-1] for k in qs])
        f = np.array([(weak(k, j) if j < gap_impulse() else top_strong(k, j)) for k in qs])
        s = qs >= 0.25 * np.pi
        print(f"  J={j:<5} {'weak  ' if j < gap_impulse() else 'strong'} formula: "
              f'{100 * np.max(np.abs(f / w - 1)[s]):.2f}% (kappa >= pi/4)')

    # 2. Top branch against wavenumber
    ax = axes[0, 1]
    for j, color in zip((0.8, 1.2, 2.0), cc.SPEED_BLUES):
        ax.plot(qs / np.pi, [im.wave_frequencies(k, j, P, 0.05)[-1] for k in qs],
                color=color, lw=2.2)
        f = [top_strong(k, j) for k in qs]
        ax.plot(qs / np.pi, f, '--', color=INK, lw=1.2)
        ax.annotate(f'J = {j:g}', (0.03, f[0]), xytext=(0, 6), textcoords='offset points')
    ax.plot([], [], color=im.BLUE, lw=2.2, label='Wave equation')
    ax.plot([], [], '--', color=INK, lw=1.2, label='Strong-impact formula')
    ax.set(title='Top (optical) branch for strong impacts', xlabel='κ / π', ylabel='ω (rad/s)',
           xlim=(0, 1), ylim=(2, 8.2))
    ax.legend(loc='upper left', ncols=2)

    # 3. Container 1: trapped energy
    ax = axes[1, 0]
    v = np.array([0.7, 1, 1.4, 2, 2.8, 4, 5.6, 8, 10, 14, 20])
    share, k1 = [], []
    for s in v:
        r = simulate(20, s, 100.0)
        late = len(r['t']) // 2
        share.append(0.5 * M_R * np.mean((r['vx'][late:, 0] - r['vy'][late:, 0])**2)
                     / (0.5 * P['m'] * s**2))
        hit = r['impacts'][:, 1] == 1
        k1.append(np.abs(r['impacts'][hit, 7]).sum() * P['D']
                  / np.sum((r['x'][:, 0] - r['y'][:, 0])**2 * 5 * 0.004))
    ax.plot(v, np.array(share), 'o', color=im.BLUE, label='Simulation, N = 20')
    ax.axhline(M_R / P['m'], color=INK, ls='--', lw=1.3, label='Theory: μ / (m + μ)')
    im.plain_log_ticks(ax)
    ax.set(title='Energy trapped as bouncing in container 1', ylim=(0, 0.4),
           xlabel='Initial speed |v0| (m/s)', ylabel='Share of the input energy')
    ax.legend(loc='upper left')
    print('Container 1:  v0, trapped share (theory %.3f), k_eq / (3 m_r v0^2 / D^2)' % (M_R / P['m']))
    for s, e, k in zip(v, share, k1):
        print(f"  {s:5g}  {e:.3f}  {k / (3 * M_R * s**2 / P['D']**2):.3f}")

    # 4. First impacts away from container 1
    ax = axes[1, 1]
    v = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0])
    travel = [np.abs((r['x'] - r['y'])[:, 9:40]).max() for r in (simulate(60, s, 55.0) for s in v)]
    ax.plot(v, travel, 'o', color=im.BLUE, label='Simulation, containers 10 to 40')
    ax.plot(v, np.minimum(OVERSHOOT * v / W0, P['D']), '--', color=INK, lw=1.3,
            label='Theory: 1.274 v0 / ω0, up to the wall')
    ax.axvline(P['D'] * W0 / OVERSHOOT, color=cc.MUTED, ls=':', lw=1.2)
    ax.set(title='Can the first wave reach the walls?', xlabel='Initial speed |v0| (m/s)',
           ylabel='Largest relative displacement (m)', ylim=(0, 1.35))
    ax.legend(loc='upper left')
    print(f"First-pass impacts start at v0 = {P['D'] * W0 / OVERSHOOT:.3f} m/s (theory); "
          f"largest travel in the simulation: "
          + ', '.join(f'{s:g}: {t:.3f}' for s, t in zip(v, travel)))
    for ax in axes.flat:
        ax.grid(True, axis='y')
    cc.save(fig, out, 'analytical.png')


if __name__ == '__main__':
    main()
