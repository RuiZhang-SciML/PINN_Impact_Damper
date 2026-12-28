"""
single_container_analytical.py
------------------------------
Formulas against simulation for one container: motion, impact times, frequency
(nonlinearity) and the dispersion curve of a chain made of such containers.

Run from the repository root:
    python Case_Comparison/single_container_analytical.py
Derivations: sections 7 and 8 of ANALYSIS.md. Notation as in single_container.py:
alpha = v0 / (D w0), eps = mu / m, elastic impacts, no damping, w0 = D = m = 1.

What is exact and what is not:
  exact         no impact for alpha < 1; first impact time, impulse and energy share
  approximate   everything after the first impact, for strong impacts (error falls
                quickly as alpha grows)

Output (Results_Case_Comparison/single_container/): 4_formula_vs_simulation.png,
5_dispersion.png, impact_times_formula.csv, dispersion_formula.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

import compare_cases as cc
import exact_solution as es
import single_container as one
import solve_cases as sc
from compare_cases import INK, MUTED, Line2D, plt

EPS = 0.3
N, REPEATS = 30, 4                  # simulated bouncing chain
BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'


# =============================================================================
# Formulas
# =============================================================================

def bounce_clock(t, alpha, eps):
    """S(t): equal steps of 2 D / v0 in S separate the impacts."""
    w = 1 / np.sqrt(1 + eps)
    c = 1 / (6 * (1 + eps) * alpha**2)
    return t * (1 + (2 - eps) * c) + c * np.sin(2 * w * t) / (2 * w)


def impact_times(q, alpha, eps):
    """Time of impact q = 1, 2, 3, ... (explicit, strong impacts)."""
    t1 = one.first_time(alpha)
    target = bounce_clock(t1, alpha, eps) + 2 * (np.asarray(q) - 1) / alpha
    w, c = 1 / np.sqrt(1 + eps), 1 / (6 * (1 + eps) * alpha**2)
    mean = target / (1 + (2 - eps) * c)
    return mean - c * np.sin(2 * w * mean) / (2 * w)


def motion(t, alpha, eps):
    """x and y: slow vibration of the centre of mass plus a triangle wave."""
    w = one.frequency(alpha, eps)
    centre = alpha / (1 + eps) / w * np.sin(w * t)
    t1 = one.first_time(alpha)
    phase = (bounce_clock(t, alpha, eps) - bounce_clock(t1, alpha, eps)) * alpha / 2 + 0.5
    z = 2 / np.pi * np.arcsin(np.sin(np.pi * phase))        # +-1 at the walls
    return centre + eps / (1 + eps) * z, centre - z / (1 + eps)


def dispersion(kappa, u, eps):
    """
    Chain (k = m = D = 1) in which every internal mass bounces with relative speed u:
    the one-container formula with w0 replaced by the plain-chain frequency W(kappa).
    """
    W = 2 * np.sin(kappa / 2)
    return W / np.sqrt(1 + eps) * np.sqrt(1 + eps / (3 * (1 + eps)) * (W / u)**2)


# =============================================================================
# Simulation of the bouncing chain
# =============================================================================

def chain_run(job):
    """
    Every mass bounces with speed u from a random position; a small wave with all
    modes is added. Returns the frequency of the centre-of-mass motion of each mode.
    """
    u, seed = job
    p = dict(ndof=N, m=1.0, mu=EPS, k=1.0, D=1.0, t_end=250.0)
    modes = es.chain_modes(p)[1]
    rng = np.random.default_rng(seed)
    z, sign = rng.uniform(-0.99, 0.99, N), rng.choice([-1.0, 1.0], N)
    X = modes[:, 1:] @ (0.02 * u * rng.choice([-1.0, 1.0], N - 1))
    share = EPS / (1 + EPS)
    r = es.solve(None, p, dt_out=0.1, start=(X + share * z, share * u * sign,
                                             X - z / (1 + EPS), -u * sign / (1 + EPS)))
    Q = (r['x'] + EPS * r['y']) @ modes[:, 1:] / (1 + EPS)
    return [one.main_frequency(q, 0.1) for q in Q.T]


# =============================================================================
# Figures
# =============================================================================

def fig_formula(out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), layout='constrained')
    t = np.linspace(0, 3 * 2 * np.pi, 4000)
    for ax, alpha in zip(axes[0], (2, 3, 6)):
        x, y = one.sample(one.simulate(alpha, EPS, 5)[0], t)
        X, Y = motion(t, alpha, EPS)
        for num, ana, color in ((y, Y, ORANGE), (x, X, BLUE)):
            ax.plot(t / (2 * np.pi), num, color=color, lw=2.6, alpha=0.45)
            ax.plot(t / (2 * np.pi), ana, color=color, lw=1.1, ls=(0, (4, 1.5)))
        ax.set(title=f'Motion, α = {alpha}', xlabel='Natural periods ω0 t / 2π',
               ylabel='Displacement / D')
        print(f'  motion, alpha = {alpha}: largest error over 3 periods '
              f'{np.abs(x - X).max() / np.abs(x).max():.1%} of the container amplitude')
    axes[0, 0].legend(handles=[
        Line2D([], [], color=BLUE, lw=2.6, alpha=0.45, label='Container, simulation'),
        Line2D([], [], color=BLUE, lw=1.1, ls='--', label='Container, formula'),
        Line2D([], [], color=ORANGE, lw=2.6, alpha=0.45, label='Internal mass, simulation'),
        Line2D([], [], color=ORANGE, lw=1.1, ls='--', label='Internal mass, formula')],
        fontsize=8.5, loc='lower center', ncols=2)
    axes[0, 0].set_ylim(-3.6, None)

    rows = []
    for alpha, color in ((2, '#84b9f3'), (3, BLUE), (6, '#0e3d7e'), (15, ORANGE)):
        hits = one.simulate(alpha, EPS, 10)[1][:, 0]
        q = np.arange(1, len(hits) + 1)
        f = impact_times(q, alpha, EPS)
        gap = 2 / alpha                                    # about one bounce
        error = np.abs(f - hits) / gap
        plain = np.abs((2 * q - 1) / alpha - hits) / gap
        rows += [{'alpha': alpha, 'eps': EPS, 'impact': i, 'time_simulation': a,
                  'time_formula': b} for i, a, b in zip(q, hits, f)]
        axes[1, 0].plot(q[:30], hits[:30], 'o', ms=5, mfc='none', mec=color)
        axes[1, 0].plot(q[:30], f[:30], color=color, lw=1.3, label=f'α = {alpha}')
        axes[1, 1].semilogy(hits / (2 * np.pi), 100 * np.maximum(error, 1e-6), color=color,
                            label=f'α = {alpha}')
        five = hits < 5 * 2 * np.pi
        print(f'  impact times, alpha = {alpha}: {five.sum()} impacts in 5 periods, largest error '
              f'{100 * error[five].max():.1f}% of a bounce ((2q-1)D/v0 alone: {100 * plain[five].max():.0f}%)')
    axes[1, 0].set(title='Impact times (circles: simulation, lines: formula)',
                   xlabel='Impact number q', ylabel='ω0 t')
    axes[1, 0].legend()
    axes[1, 1].set(title='Error of the impact time formula', xlabel='Natural periods ω0 t / 2π',
                   ylabel='Error (% of the time between impacts)', ylim=(1e-5, 300))
    axes[1, 1].legend(loc='lower center', ncols=4)

    ax = axes[1, 2]
    alphas = np.r_[np.linspace(0.5, 0.99, 8), 1 + np.geomspace(3e-3, 11, 45)]
    w = [one.measure((a, EPS))['frequency'] for a in alphas]
    ax.plot(alphas, w, 'o', ms=4.5, color=BLUE, label='Simulation')
    fine = np.geomspace(1.2, 12, 200)
    ax.plot([0.5, 1], [1, 1], color=INK, lw=1.4)
    ax.plot(fine, one.frequency(fine, EPS), color=INK, lw=1.4, label='Formula')
    ax.axhline(1 / np.sqrt(1 + EPS), color=MUTED, ls='--', lw=1.1, label='Locked mass')
    ax.axvline(1, color=MUTED, ls=':', lw=1.1)
    ax.set_xscale('log')
    ax.set_xticks([0.5, 1, 2, 5, 10], ['0.5', '1', '2', '5', '10'])
    ax.minorticks_off()
    ax.set(title='Nonlinearity: frequency against strength', xlabel='α = v0 / (D ω0)', ylabel='ω / ω0')
    ax.legend()
    for ax in axes.flat:
        ax.grid(True)
    fig.suptitle(f'One container: formulas against simulation (ε = {EPS})')
    cc.write_csv(os.path.join(out, 'impact_times_formula.csv'), rows)
    cc.save(fig, out, '4_formula_vs_simulation.png')


def fig_dispersion(out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    fine, rows = np.linspace(0.001, np.pi, 300), []
    W, locked = 2 * np.sin(fine / 2), 1 / np.sqrt(1 + EPS)
    axes[0].plot(fine / np.pi, W, color=INK, ls='--', lw=1.2, label='No internal mass')
    axes[0].plot(fine / np.pi, W * locked, color=INK, ls=':', lw=1.5, label='Locked mass')
    speeds, kappa = ((10, ORANGE), (5, BLUE), (3, GREEN)), np.pi * np.arange(1, N) / N
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        runs = list(pool.map(chain_run, [(u, seed) for u, _ in speeds for seed in range(REPEATS)]))
    for i, (u, color) in enumerate(speeds):
        w = np.array(runs[i * REPEATS:(i + 1) * REPEATS])
        mid = np.median(w, 0)
        f = dispersion(kappa, u, EPS)
        base = 2 * np.sin(kappa / 2) * locked
        rows += [{'bounce_speed': u, 'kappa': k, 'omega_simulation': a, 'omega_formula': b,
                  'omega_locked': c} for k, a, b, c in zip(kappa, mid, f, base)]
        print(f'  dispersion, bounce speed {u}: largest error formula {100 * np.abs(mid / f - 1).max():.2f}%, '
              f'locked mass {100 * np.abs(mid / base - 1).max():.2f}%')
        axes[0].plot(kappa / np.pi, mid, 'o', ms=4, mfc='none', mec=color)
        axes[0].plot(fine / np.pi, dispersion(fine, u, EPS), color=color, lw=1.3, label=f'u = {u} D ω0')
        ax = axes[1]
        ax.fill_between(kappa / np.pi, 100 * (w.min(0) / base - 1), 100 * (w.max(0) / base - 1),
                        color=color, alpha=0.15, lw=0)
        ax.plot(kappa / np.pi, 100 * (mid / base - 1), 'o', ms=4, mfc='none', mec=color)
        ax.plot(fine / np.pi, 100 * (dispersion(fine, u, EPS) / (W * locked) - 1), color=color, lw=1.4)
    axes[0].set(title='Dispersion curve (circles: simulation, lines: formula)', xlabel='κ / π',
                ylabel='ω / ω0', xlim=(0, 1), ylim=(0, 2.1))
    axes[0].legend()
    axes[1].set(title='Nonlinear part: distance from the locked mass', xlabel='κ / π',
                ylabel='ω / ω_locked − 1 (%)', xlim=(0, 1))
    for ax in axes:
        ax.grid(True)
    fig.suptitle('Dispersion of a chain in which every internal mass bounces with speed u')
    cc.write_csv(os.path.join(out, 'dispersion_formula.csv'), rows)
    cc.save(fig, out, '5_dispersion.png')


def main():
    out = sc.result_dir('single_container')
    os.makedirs(out, exist_ok=True)
    fig_formula(out)
    fig_dispersion(out)


if __name__ == '__main__':
    main()
