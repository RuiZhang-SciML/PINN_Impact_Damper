"""
two_containers.py
-----------------
Two containers joined by a spring k, each with a free internal mass: the smallest
chain in which containers affect each other. Container 1 is struck with speed v0.

  alpha = v0 / (D w0), w0 = sqrt(k/m)      eps = mu / m
  units in the script: k = m = D = 1

Run from the repository root:
    python Case_Comparison/two_containers.py
Derivations: section 9 of ANALYSIS.md.
Output (Results_Case_Comparison/two_containers/):
  1_motion.png, 2_relations.png, 3_map.png, sweep.csv, map.csv, sharing.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.optimize import brentq

import compare_cases as cc
import exact_solution as es
import single_container as one
import solve_cases as sc
from compare_cases import INK, MUTED, Line2D, plt

EPS = 0.3
BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'
R2 = np.sqrt(2)


# =============================================================================
# Formulas
# =============================================================================

def free_motion(t, alpha):
    """x1, x2 before any impact."""
    return (alpha / 2 * (t + np.sin(R2 * t) / R2), alpha / 2 * (t - np.sin(R2 * t) / R2))


def first_hit(alpha):
    """Container that hits first and the time. Both displacements only grow."""
    t = [brentq(lambda s: free_motion(s, alpha)[c] - 1, 0, 2 / alpha + 2, xtol=1e-14)
         for c in (0, 1)]
    return int(np.argmin(t)) + 1, min(t)


def second_container(alpha, eps):
    """
    Strong impacts: time and relative speed of the first impact in container 2. It is
    pulled by a neighbour moving at the mean speed v0/(1 + eps): x2 = v0 w0^2 t^3 / (6 (1+eps)).
    """
    t = (6 * (1 + eps) / alpha)**(1 / 3)
    return t, alpha * t**2 / (2 * (1 + eps))


def equal_share(n, eps):
    """
    Mean share of the input energy in the bouncing of ONE internal mass if the motion
    explores all states: the energy without the drift of the whole chain is divided
    equally among 2(N-1) vibration terms and N bouncing terms.
    """
    return (1 - 1 / (n * (1 + eps))) / (3 * n - 2)


# =============================================================================
# Simulation
# =============================================================================

def measure(job):
    alpha, eps, t_end, n, gaps = job
    p = dict(ndof=n, m=1.0, mu=eps, k=1.0, D=gaps, t_end=t_end)
    r = es.solve(alpha, p, dt_out=0.05)
    hits, E0 = r['impacts'], 0.5 * alpha**2
    bounce = 0.5 * eps / (1 + eps) * (r['vx'] - r['vy'])**2 / E0
    late = bounce[len(bounce) // 5:].mean(0)
    row = {'alpha': alpha, 'eps': eps, 'N': n, 'impacts': len(hits)}
    for c in range(min(n, 2)):
        own = hits[hits[:, 1] == c + 1]
        row.update({f'impacts_{c + 1}': len(own), f'bounce_share_{c + 1}': late[c],
                    f'first_time_{c + 1}': own[0, 0] if len(own) else np.nan,
                    f'first_speed_{c + 1}': abs(own[0, 3] - own[0, 4]) if len(own) else np.nan})
    row.update(bounce_share_mean=late.mean(), energy_error=r['energy_error'],
               growth_per_period=es.growth_rate(alpha, hits, p))
    relative = (r['x'][:, 0] - r['x'][:, 1])[::4]                      # every 0.2
    s = np.array_split(relative, 4)
    size = min(len(q) for q in s)
    power = sum(np.abs(np.fft.rfft((q[:size] - q[:size].mean()) * np.hanning(size)))**2 for q in s)
    return row, power, 2 * np.pi * np.fft.rfftfreq(size, 0.2)


def pulled_growth(alpha):
    return one.simulate(alpha, EPS, pulled=True)[3]


# =============================================================================
# Figures
# =============================================================================

def fig_motion(out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    for ax, alpha in zip(axes, (0.7, 2, 10)):
        r = es.solve(alpha, dict(ndof=2, m=1.0, mu=EPS, k=1.0, D=1.0, t_end=15.0), dt_out=0.01)
        drift = alpha / (2 * (1 + EPS)) * r['t']
        for c, (dark, light) in enumerate(((BLUE, '#84b9f3'), (ORANGE, '#f9b48f'))):
            ax.plot(r['t'], r['x'][:, c] - drift, color=dark, lw=2)
            ax.plot(r['t'], r['y'][:, c] - drift, color=light, lw=1)
        ax.set(title=f'α = {alpha:g}', xlabel='ω0 t', ylabel='Displacement / D, drift removed')
        ax.grid(True)
    fig.legend(handles=[Line2D([], [], color=c, lw=w, label=s) for c, w, s in (
        (BLUE, 2, 'Container 1'), ('#84b9f3', 1, 'Internal mass 1'),
        (ORANGE, 2, 'Container 2'), ('#f9b48f', 1, 'Internal mass 2'))],
        loc='outside lower center', ncols=4)
    fig.suptitle(f'Two containers, container 1 struck (ε = {EPS})')
    cc.save(fig, out, '1_motion.png')


def fig_relations(groups, spectra, omega, single, pulled, cause, sharing, out):
    alphas = np.array([g[0]['alpha'] for g in groups])

    def band(ax, key, color, label):
        v = np.array([[r[key] for r in g] for g in groups])
        ax.fill_between(alphas, v.min(1), v.max(1), color=color, alpha=0.18, lw=0)
        ax.plot(alphas, np.median(v, 1), 'o-', ms=4, lw=1.3, color=color, label=label)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), layout='constrained')
    ax = axes[0, 0]
    fine = np.geomspace(alphas[0], alphas[-1], 1500)
    who, when = zip(*(first_hit(a) for a in fine))
    who, when = np.array(who), np.array(when)
    for c, color in ((1, BLUE), (2, ORANGE)):
        ax.plot(fine, np.where(who == c, when, np.nan), color=color, lw=1.8)
        ax.plot(alphas, [g[0][f'first_time_{c}'] for g in groups], 'o', ms=5, mfc='none', mec=color,
                label=f'Container {c}')
    strong = fine[fine > 1.5]
    ax.plot(strong, second_container(strong, EPS)[0], color=ORANGE, ls='--', lw=1.4)
    ax.set_yscale('log')
    ax.set(title='First impact (circles: simulation, lines: formulas)', ylabel='ω0 t')
    ax.legend(loc='lower left')

    ax = axes[0, 1]
    band(ax, 'bounce_share_1', BLUE, 'Mass 1')
    band(ax, 'bounce_share_2', ORANGE, 'Mass 2')
    ax.axhline(equal_share(2, EPS), color=INK, lw=1.2, ls='--', label='Equal sharing')
    ax.axhline(EPS / (1 + EPS), color=MUTED, lw=1.2, ls=':', label='Mass 1 keeps ε/(1+ε)')
    ax.set(title='Energy in bouncing', ylabel='Share of input energy', ylim=(0, 0.34))
    ax.legend(ncols=2, loc='upper left', fontsize=9)

    ax = axes[0, 2]
    band(ax, 'growth_per_period', ORANGE, 'Two containers')
    ax.plot(*np.array([(r['alpha'], r['growth_per_period']) for r in single]).T, 'o-', ms=4, lw=1.3,
            color=BLUE, label='One container, kicked')
    ax.plot(alphas, pulled, 'o-', ms=4, lw=1.3, color=GREEN, label='One container, pulled and released')
    ax.set_ylim(-0.2, 5)
    ax.set(title='Growth of a small disturbance (0: regular)', ylabel='Rate per natural period')
    ax.legend(loc='upper left')

    ax = axes[1, 0]
    S = np.array(spectra)
    top = omega <= 3
    im = ax.pcolormesh(alphas, omega[top], 10 * np.log10(S[:, top] / S[:, top].max(1)[:, None] + 1e-9).T,
                       cmap=cc.SEQUENTIAL, vmin=-30, vmax=0, shading='nearest', rasterized=True)
    ax.axhline(R2, color=INK, ls='--', lw=1.1, label='No internal mass')
    ax.axhline(R2 / np.sqrt(1 + EPS), color=INK, ls=':', lw=1.4, label='Locked masses')
    ax.set(title='Spectrum of the relative motion x1 − x2', ylabel='ω / ω0')
    ax.legend(loc='upper right', fontsize=9)
    fig.colorbar(im, ax=ax, label='dB, per α')

    ax = axes[1, 1]
    for key, label, color in (('both', 'Both masses hit walls', ORANGE),
                              ('first', 'Only mass 1', BLUE), ('second', 'Only mass 2', GREEN)):
        ax.plot(*np.array(cause[key]).T, 'o-', ms=4, lw=1.3, color=color, label=label)
    ax.set(title='Which mass makes the motion irregular?', ylabel='Growth rate per natural period')
    ax.legend(loc='upper left')
    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]):
        ax.set_xscale('log')
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20], ['0.2', '0.5', '1', '2', '5', '10', '20'])
        ax.minorticks_off()
        ax.set_xlabel('α = v0 / (D ω0)')
        ax.grid(True)

    ax = axes[1, 2]
    n = sorted({r['N'] for r in sharing})
    for eps, color in ((0.3, BLUE), (1.0, ORANGE)):
        ax.plot(n, [equal_share(q, eps) for q in n], color=color, lw=1.3, label=f'Formula, ε = {eps:g}')
        s = [r for r in sharing if r['eps'] == eps]
        ax.plot([r['N'] for r in s], [r['bounce_share_mean'] for r in s], 'o', ms=5, mfc='none', mec=color)
    ax.set(xscale='log', yscale='log', title='Equal sharing in longer chains (circles: simulation)',
           xlabel='Number of containers N', ylabel='Bouncing energy per container / input')
    ax.set_xticks(n, [str(q) for q in n])
    ax.minorticks_off()
    ax.grid(True)
    ax.legend()
    fig.suptitle(f'Two containers against impact strength (ε = {EPS} unless stated)')
    cc.save(fig, out, '2_relations.png')


def fig_map(rows, alphas, epss, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, layout='constrained')
    growth = np.array([r['growth_per_period'] for r in rows]).reshape(len(epss), len(alphas))
    ratio = np.array([r['bounce_share_1'] / (r['bounce_share_1'] + r['bounce_share_2'])
                      for r in rows]).reshape(growth.shape)
    for ax, Z, title, cmap, lim in ((axes[0], growth, 'Growth rate of a small disturbance', cc.SEQUENTIAL, (0, 4)),
                                    (axes[1], ratio, 'Part of the bouncing energy in container 1',
                                     cc.DIVERGING, (0, 1))):
        im = ax.pcolormesh(alphas, epss, Z, cmap=cmap, vmin=lim[0], vmax=lim[1], shading='nearest')
        ax.set(xscale='log', yscale='log', title=title, xlabel='α = v0 / (D ω0)')
        fig.colorbar(im, ax=ax)
    axes[0].set_ylabel('ε = μ / m')
    cc.save(fig, out, '3_map.png')


def main():
    out = sc.result_dir('two_containers')
    os.makedirs(out, exist_ok=True)
    alphas = np.geomspace(0.2, 20, 28)
    shifts = (1, 0.995, 1.005, 1.01)
    map_a, map_e = np.geomspace(0.3, 20, 16), np.geomspace(0.05, 2, 9)
    cause_a = np.geomspace(0.5, 20, 14)
    lengths = (2, 3, 5, 10, 20)
    main_jobs = [(a * s, EPS, 1000.0, 2, 1.0) for a in alphas for s in shifts]
    map_jobs = [(a, e, 500.0, 2, 1.0) for e in map_e for a in map_a]
    walls = {'both': (1.0, 1.0), 'first': (1.0, np.inf), 'second': (np.inf, 1.0)}
    cause_jobs = [(a, EPS, 1000.0, 2, walls[key]) for key in walls for a in cause_a]
    share_jobs = [(np.sqrt(n), e, 2000.0, n, 1.0) for e in (0.3, 1.0) for n in lengths]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        single = pool.map(one.measure, [(a, EPS) for a in alphas])
        tasks = [pool.map(measure, jobs, chunksize=size) for jobs, size in
                 ((share_jobs[::-1], 1), (main_jobs, 4), (map_jobs, 8), (cause_jobs, 4))]
        share, main_, map_, cause_ = (list(t) for t in tasks)
        single, pulled = list(single), list(pool.map(pulled_growth, alphas))
    size = len(shifts)
    groups = [[r for r, _, _ in main_[i:i + size]] for i in range(0, len(main_), size)]
    spectra = [sum(P for _, P, _ in main_[i:i + size]) for i in range(0, len(main_), size)]
    cause = {key: [(r['alpha'], r['growth_per_period']) for r, _, _ in cause_[i * len(cause_a):(i + 1) * len(cause_a)]]
             for i, key in enumerate(walls)}
    sharing = sorted((r for r, _, _ in share), key=lambda r: (r['eps'], r['N']))
    every = [r for g in groups for r in g]
    cc.write_csv(os.path.join(out, 'sweep.csv'), every)
    cc.write_csv(os.path.join(out, 'map.csv'), [r for r, _, _ in map_])
    cc.write_csv(os.path.join(out, 'sharing.csv'), sharing)

    err, wrong = 0.0, 0
    for r in every:
        c, t = first_hit(r['alpha'])
        other = r[f'first_time_{3 - c}']
        wrong += not (r[f'first_time_{c}'] < other or np.isnan(other))
        err = max(err, abs(r[f'first_time_{c}'] - t))
    print(f'First impact: largest time error {err:.1e} / w0, wrong container in {wrong} of {len(every)} runs')
    for g in groups[-10::3]:
        t, u = second_container(g[0]['alpha'], EPS)
        print(f"  container 2, alpha = {g[0]['alpha']:.1f}: time {g[0]['first_time_2']:.3f} (formula {t:.3f}), "
              f"speed {g[0]['first_speed_2']:.2f} (formula {u:.2f})")
    for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 21)):
        s = [r for r in every if lo <= r['alpha'] < hi]
        print(f'  alpha {lo}-{hi}: bouncing share mass 1 / mass 2 = '
              f"{np.mean([r['bounce_share_1'] for r in s]):.3f} / {np.mean([r['bounce_share_2'] for r in s]):.3f}, "
              f"growth {min(r['growth_per_period'] for r in s):.2f} to {max(r['growth_per_period'] for r in s):.2f}")
    print(f'  (equal sharing {equal_share(2, EPS):.3f}, kept by mass 1 {EPS / (1 + EPS):.3f})')
    print('Cause, median growth: ' + ', '.join(f'{k} {np.median([g for _, g in v]):.2f} (max {max(g for _, g in v):.2f})'
                                               for k, v in cause.items()))
    strong = [g for a, g in zip(alphas, pulled) if a > 1.2]
    print(f'One container pulled and released, alpha > 1.2: growth {min(strong):.2f} to {max(strong):.2f}')
    regular = [r for r, _, _ in map_ if r['growth_per_period'] < 0.1]
    print(f'Map: {len(regular)} of {len(map_)} runs regular')
    print('Equal sharing, simulation / formula: ' + ', '.join(
        f"eps={r['eps']:g} N={r['N']}: {r['bounce_share_mean'] / equal_share(r['N'], r['eps']):.2f}" for r in sharing))
    fig_motion(out)
    fig_relations(groups, spectra, main_[0][2], single, pulled, cause, sharing, out)
    fig_map([r for r, _, _ in map_], map_a, map_e, out)


if __name__ == '__main__':
    main()
