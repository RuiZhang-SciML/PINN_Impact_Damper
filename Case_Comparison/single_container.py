"""
single_container.py
-------------------
One container (mass m) with one free internal mass mu and clearance D on each side.
Elastic impacts, no damping. The container starts at x = 0 with velocity v0.

  free     no spring: the chain with N = 1
  spring   container held to the ground by a spring k, w0 = sqrt(k/m): the simplest
           model of a container that feels its neighbours

Only two numbers matter:  alpha = v0 / (D w0)  (impact strength)
                          eps   = mu / m       (mass ratio)

Run from the repository root:
    python Case_Comparison/single_container.py
Derivations: section 7 of ANALYSIS.md.
Output (Results_Case_Comparison/single_container/):
  1_motion.png, 2_relations.png, 3_map.png, free.csv, sweep.csv, map.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.optimize import brentq

import compare_cases as cc
import exact_solution as es
import solve_cases as sc
from compare_cases import INK, MUTED, Line2D, plt

EPS = (0.1, 0.3, 1.0)
PERIODS = 200                         # simulated natural periods 2 pi / w0


# =============================================================================
# Formulas (time in units of 1/w0, length in units of D)
# =============================================================================

def first_time(alpha):
    """w0 t1 with the spring; impacts need alpha > 1."""
    return np.arcsin(1 / alpha)


def first_energy_share(alpha, eps):
    """Share of the energy given to the internal mass by the first impact."""
    return 4 * eps / (1 + eps)**2 * (1 - 1 / alpha**2)


def frequency(alpha, eps):
    """Vibration frequency / w0 for strong impacts."""
    return (1 + eps / (6 * (1 + eps) * alpha**2)) / np.sqrt(1 + eps)


def free_times(q, v0, D, r):
    """Impact times without spring, restitution r: q = 1, 2, 3, ..."""
    q = np.asarray(q)
    if r == 1:
        return (2 * q - 1) * D / abs(v0)
    return D / abs(v0) * (1 + 2 * (r**(1.0 - q) - 1) / (1 - r))


# =============================================================================
# Simulation with the spring: w0 = D = m = 1
# =============================================================================

def next_impact(a, b, y, vy):
    """
    First t > 0 with |z| = 1 while moving outwards, z = a cos t + b sin t - y - vy t.
    The turning points of z are known in closed form and z is monotonic between
    them, so no impact can be missed.
    """
    def z(t):
        return a * np.cos(t) + b * np.sin(t) - y - vy * t

    amp = np.hypot(a, b)
    if amp > abs(vy):
        centre, half = np.arctan2(-a, b), np.arccos(vy / amp)
        turns = np.sort(np.mod([centre - half, centre + half], 2 * np.pi))
        if vy == 0 and amp + abs(y) <= 1:
            return np.inf
        lo, k = 0.0, 0
        while True:
            for t in turns + 2 * np.pi * k:
                if t <= 1e-13:
                    continue
                s = np.sign(z(t))
                if abs(z(t)) > 1:
                    return brentq(lambda q: s * z(q) - 1, lo, t, xtol=1e-15) if s * z(lo) < 1 else lo
                lo = t
            k += 1
    s = -np.sign(vy)                                  # z is monotonic for all t
    return brentq(lambda q: s * z(q) - 1, 0.0, 1.01 * (2 + 2 * amp) / abs(vy) + 1e-9, xtol=1e-15)


def simulate(alpha, eps, periods=PERIODS, pulled=False):
    """
    Start: container kicked with speed alpha, or (pulled) released at rest from x = alpha
    with the mass at its centre. Both have the same energy.
    Returns the flight segments [t, a, b, y, vy], the impacts [t, wall, impulse], the
    end time and the growth rate of a small disturbance per natural period.
    """
    mr, t_end = eps / (1 + eps), 2 * np.pi * periods
    a, b, y, vy, t = (alpha, 0.0, alpha, 0.0, 0.0) if pulled else (0.0, alpha, 0.0, 0.0, 0.0)
    segments, impacts = [], []
    d, growth = np.array([0.3, 0.5, -0.2, 0.7]), 0.0       # disturbance of x, x', y, y'
    while True:
        segments.append((t, a, b, y, vy))
        h = next_impact(a, b, y, vy)
        if t + h > t_end:
            break
        c, s = np.cos(h), np.sin(h)
        x, v, y = a * c + b * s, b * c - a * s, y + vy * h
        wall = np.sign(x - y)
        J = -2 * mr * (v - vy)
        # disturbance: flight, then impact including the change of the impact time
        d = np.array([c * d[0] + s * d[1], c * d[1] - s * d[0], d[2] + h * d[3], d[3]])
        dt = -(d[0] - d[2]) / (v - vy)
        dJ = -2 * mr * ((d[1] - x * dt) - d[3])
        d = np.array([d[0] - J * dt, d[1] + dJ, d[2] + J / eps * dt, d[3] - dJ / eps])
        size = np.linalg.norm(d)
        growth, d = growth + np.log(size), d / size
        a, b, y, vy, t = x, v + J, x - wall, vy - J / eps, t + h
        impacts.append((t, wall, J))
    return (np.array(segments), np.array(impacts).reshape(-1, 3), t_end, growth / periods)


def sample(segments, t):
    s = segments[np.searchsorted(segments[:, 0], t, side='right') - 1]
    h = t - s[:, 0]
    return s[:, 1] * np.cos(h) + s[:, 2] * np.sin(h), s[:, 3] + s[:, 4] * h


def main_frequency(x, dt):
    n = 8 * len(x)
    P = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n))**2
    i = int(np.argmax(P))
    A, B, C = np.log(P[i - 1:i + 2])
    return (i + 0.5 * (A - C) / (A - 2 * B + C)) * 2 * np.pi / (n * dt)


def measure(job):
    alpha, eps = job
    segments, hits, t_end, growth = simulate(alpha, eps)
    dt = 0.05
    x, _ = sample(segments, np.arange(0, t_end, dt))
    return {'alpha': alpha, 'eps': eps, 'impacts': len(hits),
            'impacts_per_period': len(hits) / PERIODS,
            'first_impact_w0t': hits[0, 0] if len(hits) else np.nan,
            'first_energy_share': (hits[0, 2] / eps)**2 * eps / alpha**2 if len(hits) else 0.0,
            'frequency': main_frequency(x, dt),
            'frequency_strong_formula': frequency(alpha, eps),
            'mean_impulse': np.abs(hits[:, 2]).mean() if len(hits) else 0.0,
            'growth_per_period': growth}


# =============================================================================
# Figures
# =============================================================================

def fig_motion(out):
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.1), layout='constrained')
    ax, D, v0 = axes[0], 1.0, 1.0
    for r, color in ((1.0, '#257de0'), (0.9, '#f47230'), (0.8, '#00b894')):
        res = sc.solve('impact', v0, dict(ndof=1, m=1.0, mu=0.3, k=1.0, c=0.0, k_in=1.0, c_in=0.0,
                                          D=D, r=r, t_end=60.0, dt=0.002, stride=50))
        t = res['impacts'][:, 0]
        q = np.arange(1, len(t) + 1)
        ax.plot(q, free_times(q, v0, D, r), color=color, lw=1.6, label=f'r = {r:g}')
        ax.plot(q, t, 'o', ms=4, mfc='none', mec=INK, mew=0.7)
        print(f'  free, r = {r:g}: {len(t)} impacts, largest time error '
              f'{np.abs(t - free_times(q, v0, D, r)).max():.1e} s')
    ax.plot([], [], 'o', ms=4, mfc='none', mec=INK, label='Newmark')
    ax.set(title='No spring: impact times', xlabel='Impact number q', ylabel='t (units of D / v0)')
    ax.legend()
    ax.grid(True)
    for ax, alpha in zip(axes[1:], (1.01, 1.5, 5.0)):
        seg = simulate(alpha, 0.3, 6)[0]
        t = np.linspace(0, 6 * 2 * np.pi, 3000)
        x, y = sample(seg, t)
        ax.fill_between(t / (2 * np.pi), x - 1, x + 1, color='#eeeeee')
        ax.plot(t / (2 * np.pi), x, color='#257de0', label='Container x')
        ax.plot(t / (2 * np.pi), y, color='#f47230', lw=1.1, label='Internal mass y')
        ax.set(title=f'Spring: α = {alpha:g}, ε = 0.3', xlabel='Natural periods ω0 t / 2π',
               ylabel='Displacement / D', ylim=(ax.get_ylim()[0], 1.35 * ax.get_ylim()[1]))
    axes[1].legend(loc='upper right', ncols=2)
    cc.save(fig, out, '1_motion.png')


def fig_relations(rows, out):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    fine = np.geomspace(1.0001, 20, 400)
    ax = axes[0, 0]
    ax.loglog(fine, 1 / fine, color=MUTED, ls='--', label='No spring: D / v0')
    ax.loglog(fine, first_time(fine), color=INK, lw=2, label='Spring: arcsin(1/α)')
    p = dict(m=1.0, mu=0.3, k=1.0, D=1.0)
    ax.loglog(fine, [es.first_impact_time(a, p) for a in fine], color='#8b5cf6', ls=':', lw=2,
              label='Container 1 of a long chain')
    s = [r for r in rows if r['eps'] == 0.3][::4]
    ax.loglog([r['alpha'] for r in s], [r['first_impact_w0t'] for r in s], 'o', ms=5,
              color='#f47230', label='Simulation (spring)')
    ax.set(title='First impact time', ylabel='ω0 t1')
    ax.legend(fontsize=9)

    for eps, color in zip(EPS, cc.SPEED_BLUES):
        s = [r for r in rows if r['eps'] == eps]
        a = np.array([r['alpha'] for r in s])

        def dots(ax, key):
            ax.plot(a, [r[key] for r in s], 'o', ms=4, color=color, label=f'ε = {eps:g}')

        dots(axes[0, 1], 'first_energy_share')
        axes[0, 1].plot(fine, first_energy_share(fine, eps), color=INK, lw=1)
        dots(axes[0, 2], 'impacts_per_period')
        dots(axes[1, 0], 'frequency')
        axes[1, 0].plot(fine[fine > 1.3], frequency(fine[fine > 1.3], eps), color=INK, lw=1)
        axes[1, 0].axhline(1 / np.sqrt(1 + eps), color=color, ls=':', lw=1.2)
        shift = np.array([r['frequency'] for r in s]) * np.sqrt(1 + eps) - 1
        ok = (a > 1.3) & (a < 8)
        axes[1, 1].loglog(a[ok], np.abs(shift[ok]) * 6 * (1 + eps) / eps, 'o', ms=4, color=color)
        dots(axes[1, 2], 'growth_per_period')
    axes[0, 1].set(title='Energy given to the mass by the first impact', ylabel='Share of input energy')
    axes[0, 2].loglog(fine, np.pi * fine, color=INK, lw=1)
    axes[0, 2].set(title='Impacts per natural period (line: π α)', ylabel='Impacts / period')
    axes[1, 0].set(title='Vibration frequency (dotted: locked mass)', ylabel='ω / ω0')
    axes[1, 1].loglog(fine[fine > 1.3], fine[fine > 1.3]**-2, color=INK, lw=1)
    axes[1, 1].set(title='Distance from the locked mass (line: 1/α²)',
                   ylabel='(ω/ω_locked − 1) · 6(1+ε)/ε')
    axes[1, 2].set(title='Growth of a small disturbance', ylabel='Growth rate per natural period')
    for ax in axes.flat:
        ax.set_xscale('log')
        ax.set_xticks([1, 2, 5, 10, 20], ['1', '2', '5', '10', '20'])
        ax.minorticks_off()
        ax.set_xlabel('α = v0 / (D ω0)')
        ax.grid(True)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=f'Simulation, ε = {e:g}')
                        for e, c in zip(EPS, cc.SPEED_BLUES)]
               + [Line2D([], [], color=INK, lw=1, label='Formula')],
               loc='outside lower center', ncols=4)
    fig.suptitle('One container with a spring: every relation against the impact strength')
    cc.save(fig, out, '2_relations.png')


def fig_map(rows, alphas, epss, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, layout='constrained')
    for ax, key, title, cmap, lim in (
            (axes[0], 'frequency', 'Vibration frequency ω / ω0', cc.SEQUENTIAL, (0.6, 1.0)),
            (axes[1], 'growth_per_period', 'Growth rate of a small disturbance', cc.SEQUENTIAL, (0, 1))):
        Z = np.array([r[key] for r in rows]).reshape(len(epss), len(alphas))
        im = ax.pcolormesh(alphas - 1, epss, Z, cmap=cmap, vmin=lim[0], vmax=lim[1], shading='nearest')
        ax.set(xscale='log', yscale='log', title=title, xlabel='α − 1 (speed above first contact)')
        fig.colorbar(im, ax=ax)
    axes[0].set_ylabel('ε = μ / m')
    cc.save(fig, out, '3_map.png')


def main():
    out = sc.result_dir('single_container')
    os.makedirs(out, exist_ok=True)
    fig_motion(out)
    alphas = 1 + np.geomspace(1e-3, 19, 70)
    map_a, map_e = 1 + np.geomspace(1e-3, 3, 36), np.geomspace(0.05, 2, 20)
    jobs = [(a, e) for e in EPS for a in np.r_[0.9, 0.99, alphas]]
    jobs_map = [(a, e) for e in map_e for a in map_a]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(measure, jobs, chunksize=4))
        rows_map = list(pool.map(measure, jobs_map, chunksize=8))
    cc.write_csv(os.path.join(out, 'sweep.csv'), rows)
    cc.write_csv(os.path.join(out, 'map.csv'), rows_map)

    every = rows + rows_map
    hit = [r for r in every if r['alpha'] > 1]
    print(f'{len(every)} simulations of {PERIODS} natural periods')
    print(f"  below alpha = 1: {sum(r['impacts'] for r in every if r['alpha'] < 1)} impacts")
    print('  first impact time, largest error: '
          f"{max(abs(r['first_impact_w0t'] - first_time(r['alpha'])) for r in hit):.1e} / w0")
    print('  first energy share, largest error: '
          f"{max(abs(r['first_energy_share'] - first_energy_share(r['alpha'], r['eps'])) for r in hit):.1e}")
    for lo, hi in ((1.3, 2), (2, 3), (3, 6), (6, 21)):
        s = [r for r in hit if lo <= r['alpha'] < hi]
        print(f'  alpha {lo:g} to {hi:g}: frequency formula error up to '
              f"{100 * max(abs(r['frequency_strong_formula'] / r['frequency'] - 1) for r in s):.3f}%, "
              f"impacts per period / (pi alpha) {min(r['impacts_per_period'] / np.pi / r['alpha'] for r in s):.3f}"
              f"-{max(r['impacts_per_period'] / np.pi / r['alpha'] for r in s):.3f}")
    wild = [r for r in hit if r['growth_per_period'] > 0.1]
    print(f'  irregular (growth above 0.1 per period): {len(wild)} of {len(hit)} runs, '
          f"alpha from {min(r['alpha'] for r in wild):.3f} to {max(r['alpha'] for r in wild):.3f}")
    fig_relations([r for r in rows if r['alpha'] > 1], out)
    fig_map(rows_map, map_a, map_e, out)


if __name__ == '__main__':
    main()
