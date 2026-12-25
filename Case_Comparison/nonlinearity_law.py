"""
nonlinearity_law.py
-------------------
Where the nonlinearity of the impact chain comes from and how to write it. Derived in THEORY.md, part 4. Nothing is fitted.

    m x''_n = k (x_{n+1} - 2 x_n + x_{n-1}) - F_n,    mu y''_n = F_n,    F = (1 + r) m_r z' |z'| delta(|z| - D),   z = x - y

  A. mean impact force on a wall = m_r <z'^2> / (2 D): the square of the speed
  B. stiffness against energy for contacts z, z^3, z^19 and the impact: exponent (n - 1) / (n + 1)
  C. mean force against mean position: (T/D) (3 q + 9/5 q^3 + 297/175 q^5 + ...), q = <z>/D
  D. small differences: one impact changes them by 2 g dz / z' (exact); growth rate in the whole chain

Units k = m = D = 1, no loss.
Run from the repository root (needs numba):
    python Case_Comparison/nonlinearity_law.py
Output (Results_Case_Comparison/nonlinearity_law/): one figure, printed tables
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np
from scipy.special import gamma

import branches as br
import compare_cases as cc
import impact_laws as il
import solve_cases as sc
from compare_cases import INK, plt

ORANGE, BLUE, GREEN, NAVY = '#f47230', '#257de0', '#00b894', '#0e3d7e'
CONTACTS = {2: 'Linear', 4: 'z³', 20: 'z¹⁹', 0: 'Impact'}          # p = n + 1; 0: rigid walls
COLORS = {2: '#8a8a8a', 4: GREEN, 20: BLUE, 0: ORANGE}


def stiffness(p, A, T):
    """T / <z^2> for the contact energy A |z|^p (p = 0: walls at 1)."""
    return 3 * T if p == 0 else T * (A / T)**(2 / p) * gamma(1 / p) / gamma(3 / p)


def start(rng, n, eps, s, p, A):
    x, vx, y, vy = il.start(rng, n, eps, s)
    if p:
        z = (br.energy_scale(eps, s) / A * rng.gamma(1 / p, size=n))**(1 / p) * rng.choice([-1, 1], n)
        y = x - z
    return x, vx, y, vy


def wall_force(args):
    eps, s, seed = args
    dt, n = 0.01 / max(1, s), 50
    steps = int(150 / s / dt)
    _, _, right, left, _, w2 = il.simulate(*il.start(np.random.default_rng([seed, 41]), n, eps, s), eps, 0.0, dt, steps, steps, 0, n)
    return (right + left) / (2 * n * steps * dt), w2


def contact(args):
    p, A, eps, s, seed = args
    state, z2, w2 = start(np.random.default_rng([seed, 42]), 50, eps, s, p, A), 0, 0
    dt = 0.01 if p in (0, 2, 4) else 0.002
    for _ in range(300):
        br.run(*state, eps, p, A, 0.0, dt, int(1 / dt), 1)
        z2, w2 = z2 + np.mean((state[0] - state[2])**2), w2 + np.mean((state[1] - state[3])**2)
    return eps / (1 + eps) * w2 / 300, eps / (1 + eps) * w2 / z2


def growth(args):
    """Growth rate of a tiny difference between two runs; the difference is shortened again after every unit of time."""
    p, A, eps, s, seed = args
    rng, n, size = np.random.default_rng([seed, 43]), 50, 1e-8
    a = start(rng, n, eps, s, p, A)
    d, total = rng.normal(size=(4, n)), 0.0
    d *= size / np.linalg.norm(d)
    dt = 0.01 if p in (0, 2, 4) else 0.002
    for k in range(900):
        b = tuple(q + e for q, e in zip(a, d))
        for q in (a, b):
            br.run(*q, eps, p, A, 0.0, dt, int(1 / dt), 1)
        d = np.array(b) - np.array(a)
        length = np.linalg.norm(d)
        total += np.log(length / size) if k >= 300 else 0
        d *= size / length
    return total / 600


def one_impact():
    """A mass thrown at a wall under constant relative acceleration g: dz' after the impact, exact motion against the law."""
    z0, g, t, h, rows = 0.3, 0.7, 1.2, 1e-6, []
    for v0 in (0.6, 0.9, 1.4):
        def after(z, v):
            hit = 2 * (1 - z) / (v + np.sqrt(v * v + 2 * g * (1 - z)))
            return -(v + g * hit) + g * (t - hit)
        speed = np.sqrt(v0**2 + 2 * g * (1 - z0))
        hit = (speed - v0) / g
        exact = (after(z0 + h, v0) - after(z0 - h, v0)) / (2 * h)
        rows.append((v0, exact, 2 * g / speed, hit < t))           # dz' = 0 at the start, dz unchanged until the wall
    return rows


def main():
    out = sc.result_dir('nonlinearity_law')
    os.makedirs(out, exist_ok=True)
    eps, base = 0.3, br.energy_scale(0.3, 0.5)
    size = {p: 0.0 if p == 0 else br.spring_size(p, base) for p in CONTACTS}
    forces = [(e, s) for e in (0.1, 0.3, 1.0, 3.0) for s in (0.05, 0.1, 0.3, 1.0, 3.0)]
    family = [(p, size[p], eps, s) for p in CONTACTS for s in (0.125, 0.25, 0.5, 1.0, 2.0)]
    loads = [(0.3, s, q) for s in (0.3, 0.8) for q in (0.5, 1.0, 2.0, 3.9)]
    twins = [(p, size[p], e, s) for p, e in ((0, 0.3), (0, 1.0), (4, 0.3), (2, 0.3)) for s in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [pool.map(f, [(*c, k) for c in cases for k in range(4)])
                for f, cases in ((wall_force, forces), (contact, family), (il.pressed, loads), (growth, twins))]
        a, b, c, d = (np.array(list(j)) for j in jobs)
    a, b, c = (q.reshape(-1, 4, q.shape[-1]).mean(1) for q in (a, b, c))
    d = d.reshape(-1, 4)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10), layout='constrained')

    ax, grid = axes[0, 0], np.geomspace(0.03, 5, 50)
    ax.loglog(grid, grid**2 / 2, color=INK, lw=2, label='Law: m_r ⟨ż²⟩ / (2D)')
    print('A. Mean force on a wall: simulation / law; exponent of the speed')
    for i, e in enumerate((0.1, 0.3, 1.0, 3.0)):
        f, w2 = a[5 * i:5 * i + 5].T
        mr = e / (1 + e)
        print(f'   eps={e:g}', np.round(f / (mr * w2 / 2), 3), f'exponent {np.polyfit(np.log(np.sqrt(w2)), np.log(f), 1)[0]:.3f}')
        ax.loglog(np.sqrt(w2), f / mr, 'o^sD'[i], ms=8, mfc='none', mew=1.8, color=(NAVY, BLUE, GREEN, ORANGE)[i], label=f'ε = {e:g}')
    ax.set(title='A. The impact force grows with the square of the speed', xlabel='Relative speed s', ylabel='Mean force on a wall / m_r')

    ax, grid = axes[0, 1], np.geomspace(0.04, 25, 50) * base
    print('B. Average stiffness: simulation / law; exponent of the energy, law')
    for i, p in enumerate(CONTACTS):
        T, K = b[5 * i:5 * i + 5].T
        law = 1 if p == 0 else (p - 2) / p
        print(f'   {CONTACTS[p]:7s}', np.round(K / stiffness(p, size[p], T), 3), f'exponent {np.polyfit(np.log(T), np.log(K), 1)[0]:.3f}, law {law:.3f}')
        ax.loglog(grid / base, stiffness(p, size[p], grid), color=COLORS[p], lw=2, label=f'{CONTACTS[p]}: exponent {law:.2g}')
        ax.loglog(T / base, K, 'o', ms=7, mfc='none', mew=1.8, color=COLORS[p])
    ax.set(title='B. Stiffness against energy (lines: law)', xlabel='Energy / reference energy', ylabel='Average contact stiffness / k')

    ax, u = axes[1, 0], np.linspace(1e-3, 14, 400)
    q = 1 / np.tanh(u) - 1 / u
    ax.plot(q, u, color=INK, lw=2, label='Exact mean law')
    ax.plot(q, 3 * q, color='#8a8a8a', ls=':', lw=2, label='Linear term 3q')
    ax.plot(q, 3 * q + 9 / 5 * q**3 + 297 / 175 * q**5, color=GREEN, ls='--', lw=2, label='Up to q⁵')
    print('C. Load f D/T, mean position: simulation, law')
    for (e, s, load), (z, T, _, _) in zip(loads, c):
        w = load * br.energy_scale(e, s) / T
        print(f'   s={s:g}: {w:.2f}  {z:.3f} {1 / np.tanh(w) - 1 / w:.3f}')
        ax.plot(z, w, 'o' if s < 0.5 else 's', ms=8, mfc='none', mew=1.8, color=BLUE if s < 0.5 else ORANGE, label=f'Simulation, s = {s:g}' if load == 0.5 else None)
    ax.set(title='C. The impact as a nonlinear spring', xlabel='Mean position q = ⟨z⟩ / D', ylabel='Force · D / T', xlim=(0, 1), ylim=(0, 12))

    print('D. One impact: change of the difference, exact motion, law 2 g / speed')
    for row in one_impact():
        print('   start speed %.1f: %.6f %.6f  impact inside the time: %s' % row)
    print('   Growth rate of small differences (+- standard error of 4 runs)')
    ax, S = axes[1, 1], np.array([t[3] for t in twins[:7]])
    for i, (label, color) in enumerate((('Impact, ε = 0.3', ORANGE), ('Impact, ε = 1', NAVY), ('z³, ε = 0.3', GREEN), ('Linear', '#8a8a8a'))):
        v = d[7 * i:7 * i + 7]
        print(f'   {label:16s}', ' '.join(f'{m:.4f}+-{q:.4f}' for m, q in zip(v.mean(1), v.std(1, ddof=1) / 2)))
        ax.errorbar(S, v.mean(1), v.std(1, ddof=1) / 2, fmt='o-', color=color, label=label)
    ax.set_xscale('log')
    ax.set(title='D. How fast two nearly equal motions separate', xlabel='Relative speed s', ylabel='Growth rate / ω₀')
    for ax in axes.flat:
        ax.grid(True)
        ax.legend()
    fig.suptitle('Nonlinearity of the impact: source, size, expression (nothing fitted)')
    cc.save(fig, out, 'nonlinearity.png')


if __name__ == '__main__':
    main()
