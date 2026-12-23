"""
impact_nonlinearity.py
----------------------
How do impacts change the dispersion of the chain, and how strong is the effect?
Free internal masses with rigid walls and no energy loss (restitution 1).

Run from the repository root:
    python Case_Comparison/impact_nonlinearity.py               # about 1 minute
    python Case_Comparison/impact_nonlinearity.py --stability   # adds figure 5

Output (Results_Case_Comparison/<tag>/, default tag: nonlinearity):
  1_branches.png           theoretical impact waves over the simulated maps
  2_amplitude.png          frequency shift, equivalent spring and spectral width
  3_equivalent_spring.png  stiffness of every container against its impulse
  4_frequency_shift.png    frequency shift for every wavenumber and speed
  5_stability.png          growth of a small disturbance (--stability)
  sweep.csv, containers.csv, branches.csv, stability.csv

Theory: a travelling wave of period 2 pi / w in which every internal mass hits
each wall once per period, with impulse J on the container. Every odd harmonic n
travels with wavenumber n kappa, so contact at |x - y| = D requires

  D/J = pi/(4 mu w) + 2w/(pi m) * sum_{n odd} 1 / (n^2 w^2 - W(n kappa)^2),
  W(kappa) = 2 sqrt(k/m) |sin(kappa/2)|.

A root is a real wave only if the mass stays between the walls all the time.
Waves with other impact patterns are not covered.

Equivalent spring of a container: k_eq = sum(J) D / integral((x - y)^2 dt),
the linear spring with the same virial (force times displacement). For a mass
bouncing freely between the walls this gives k_eq = 3/4 J^2 (1/m + 1/mu) / D^2.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')   # parallel runs, small matrices

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
from scipy.optimize import brentq

import compare_cases as cc
import solve_cases as sc
from compare_cases import INK, MUTED, Line2D, plt

ORANGE, BLUE = '#f47230', '#257de0'
ODD = np.arange(1, 400, 2.0)          # harmonics kept; the remainder falls as n^-4
RING = 8                              # containers in the periodic stability model


# =============================================================================
# Theory: periodic impact waves
# =============================================================================

def chain_frequency(kappa, p):
    return 2 * np.sqrt(p['k'] / p['m']) * np.abs(np.sin(np.asarray(kappa) / 2))


def inverse_impulse(w, kappa, p):
    """1/J of the impact wave with frequency w. The 1/(n w)^2 part is summed exactly."""
    w = np.atleast_1d(w)
    W2 = chain_frequency(ODD * kappa, p)**2
    n2w2 = (np.multiply.outer(w, ODD))**2
    tail = (W2 / (n2w2 * (n2w2 - W2))).sum(1)
    return (np.pi / 4 * (1 / p['m'] + 1 / p['mu']) / w
            + 2 * w / (np.pi * p['m']) * tail) / p['D']


def free_flight_frequency(J, p):
    """Bouncing frequency of an isolated container and mass: limit of the top branch."""
    return np.pi * J * (1 / p['m'] + 1 / p['mu']) / (4 * p['D'])


def wave_frequencies(kappa, J, p, w_min):
    """All roots w > w_min [rad/s] for wavenumber kappa and impulse J."""
    poles = np.unique(np.round(chain_frequency(ODD * kappa, p) / ODD, 12))
    top = 3 * free_flight_frequency(J, p) + 10 * np.sqrt(p['k'] / p['m'])
    edges = np.r_[w_min, poles[poles > w_min], top]
    s = (1 - np.cos(np.linspace(0, np.pi, 400))) / 2
    roots = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi - lo < 1e-7:
            continue
        g = lo + (hi - lo) * (1e-9 + (1 - 2e-9) * s)
        f = inverse_impulse(g, kappa, p) - 1 / J
        for i in np.flatnonzero(f[:-1] * f[1:] < 0):
            roots.append(brentq(lambda w: inverse_impulse(w, kappa, p)[0] - 1 / J,
                                g[i], g[i + 1], xtol=1e-14))
    return sorted(roots)


def wave_state(kappa, J, w, t, p):
    """x, y, vx, vy of the wave at times t (impulse +J at t = 0, -J half a period later)."""
    m, mu = p['m'], p['mu']
    T = 2 * np.pi / w
    t = np.asarray(t, float) % T
    sign = np.where(t < T / 2, 1.0, -1.0)
    tri = sign * (T / 4 - t % (T / 2))
    W2 = chain_frequency(ODD * kappa, p)**2
    n2w2 = (ODD * w)**2
    amp = 4 * J / (T * m) * W2 / (n2w2 * (n2w2 - W2))
    phase = np.multiply.outer(t, ODD * w)
    x = -J / (2 * m) * tri - (amp * np.cos(phase)).sum(-1)
    vx = J / (2 * m) * sign + (amp * ODD * w * np.sin(phase)).sum(-1)
    return x, J / (2 * mu) * tri, vx, -J / (2 * mu) * sign


def is_allowed(kappa, J, w, p):
    x, y, _, _ = wave_state(kappa, J, w, np.linspace(0, np.pi / w, 801), p)
    return np.abs(x - y).max() <= p['D'] * (1 + 1e-6)


# =============================================================================
# Stability: one period of the wave on a ring of RING containers
# =============================================================================

def one_period(z, w, p, steps):
    """Newmark integration of the full nonlinear ring over one period."""
    n, m, mu = RING, p['m'], p['mu']
    eye, zero = np.eye(n), np.zeros((n, n))
    K = p['k'] * (2 * eye - np.roll(eye, 1, 0) - np.roll(eye, -1, 0))
    dt = 2 * np.pi / w / steps
    nm = sc.Newmark(np.diag(np.r_[np.full(n, m), np.full(n, mu)]),
                    np.zeros((2 * n, 2 * n)), np.block([[K, zero], [zero, zero]]), dt)
    u, v = z[:2 * n].copy(), z[2 * n:].copy()
    a = nm.acceleration(u, v)
    for _ in range(steps):
        left = dt
        for _ in range(50):
            u1, v1, a1 = nm.step(u, v, a, left)
            t_hit, dofs = sc.first_impact(nm, u, v, a, left, u1, n, p['D'])
            if t_hit is None:
                break
            if t_hit > 0:
                u, v, a = nm.step(u, v, a, t_hit)
                left -= t_hit
            for i in dofs:
                if np.sign(u[i] - u[n + i]) * (v[i] - v[n + i]) > 0:
                    v[i], v[n + i] = sc.collide(v[i], v[n + i], m, mu, 1.0)
            a = nm.acceleration(u, v)
        else:
            raise RuntimeError('more than 50 impacts in one time step')
        u, v, a = u1, v1, a1
    return np.r_[u, v]


def stability(job):
    """
    Largest growth factor per period (Floquet multiplier); 1 = no growth.
    repeat_error: how far the wave is from itself after one period.
    det: must be 1 without energy loss, otherwise the result is not reliable
    (an almost grazing impact).
    """
    kappa, J, w, p, steps = job
    T = 2 * np.pi / w
    z0 = np.concatenate(wave_state(kappa, J, w, 0.037 * T - kappa * np.arange(RING) / w, p))
    h = 1e-6
    M = np.column_stack([(one_period(z0 + h * e, w, p, steps)
                          - one_period(z0 - h * e, w, p, steps)) / (2 * h)
                         for e in np.eye(4 * RING)])
    det = abs(np.linalg.det(M))
    return {'kappa_over_pi': kappa / np.pi, 'J': J, 'omega': w,
            'growth_per_period': np.abs(np.linalg.eigvals(M)).max(),
            'repeat_error': np.abs(one_period(z0, w, p, steps) - z0).max(),
            'det': det, 'reliable': abs(det - 1) < 0.05}


# =============================================================================
# Measurements on one simulation
# =============================================================================

def peak_frequencies(omega, power, top):
    """Strongest frequency below top for each wavenumber, refined between bins."""
    s = np.log(power[omega <= top] + 1e-300)
    out = []
    for col in s.T:
        i = int(np.clip(np.argmax(col), 1, len(col) - 2))
        a, b, c = col[i - 1:i + 2]
        curve = a - 2 * b + c
        shift = 0.5 * (a - c) / curve if curve < 0 else 0.0
        out.append(omega[i] + np.clip(shift, -0.5, 0.5) * omega[1])
    return np.array(out)


def spectral_width(omega, power):
    """Median over wavenumbers of the effective width (sum P)^2 / sum P^2 [rad/s]."""
    return np.median(power.sum(0)**2 / (power**2).sum(0)) * omega[1]


def fit_spring(kappa, peaks, p):
    """Single internal spring whose two linear branches are closest to the peaks."""
    grid = p['k'] * np.geomspace(1e-2, 1e2, 201)
    err = [np.sqrt(np.mean(np.min([(peaks - b)**2 for b in
                                   cc.theory('resonator', kappa, {**p, 'k_in': q})], axis=0)))
           for q in grid]
    i = int(np.argmin(err))
    return grid[i], err[i], 0 < i < len(grid) - 1


def measure(job):
    case, v0, p = job
    r = sc.solve(case, v0, p)
    kappa, omega, power = cc.dispersion_map(r)
    top = 1.35 * 2 * np.sqrt(p['k'] / p['m'])
    out = {'v0': abs(v0), 'kappa': kappa, 'omega': omega, 'power': power,
           'peaks': peak_frequencies(omega, power, top),
           'width': spectral_width(omega, power)}
    if case == 'impact':
        hit, J = r['impacts'][:, 1].astype(int) - 1, np.abs(r['impacts'][:, 7])
        n, dt = p['ndof'], r['t'][1] - r['t'][0]
        count = np.bincount(hit, minlength=n)
        some = np.maximum(count, 1)
        z2 = np.sum((r['x'] - r['y'])**2, axis=0) * dt
        J_sum = np.bincount(hit, J, n)
        out.update(count=count, J_mean=J_sum / some,
                   J_rms=np.sqrt(np.bincount(hit, J**2, n) / some),
                   k_eq=J_sum * p['D'] / np.maximum(z2, 1e-300))
        out['k_fit'], out['fit_error'], out['fit_inside'] = fit_spring(kappa, out['peaks'], p)
    return out


# =============================================================================
# Figures
# =============================================================================

def plain_log_ticks(ax):
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    ax.xaxis.set_minor_locator(NullLocator())


def fig_branches(runs, waves, p, out):
    cols = min(3, len(runs))
    rows = -(-len(runs) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.9 * rows + 0.6),
                             sharex=True, sharey=True, squeeze=False, layout='constrained')
    top = 1.8 * 2 * np.sqrt(p['k'] / p['m'])
    fine = np.linspace(0, np.pi, 300)
    for ax in axes.flat[len(runs):]:
        ax.set_visible(False)
    for ax, r in zip(axes.flat, runs):
        s = r['omega'] <= top
        im = ax.pcolormesh(r['kappa'] / np.pi, r['omega'][s],
                           10 * np.log10(r['power'][s] / r['power'].max(0) + 1e-12),
                           cmap=cc.SEQUENTIAL, vmin=-30, vmax=0, shading='nearest',
                           rasterized=True)
        W = chain_frequency(fine, p)
        ax.plot(fine / np.pi, W, '--', color=INK, lw=1.2)
        ax.plot(fine / np.pi, W / np.sqrt(1 + p['mu'] / p['m']), ':', color=INK, lw=1.4)
        pts = [b for b in waves if b['v0'] == r['v0']]
        for ok, color, size in ((False, '#b0b0b0', 1.8), (True, ORANGE, 3.2)):
            q = [(b['kappa_over_pi'], b['omega']) for b in pts if b['allowed'] == ok]
            if q:
                ax.plot(*np.array(q).T, 'o', ms=size, color=color)
        J = np.median(r['J_mean'][1:])
        ax.set(title=f"|v0| = {r['v0']:g} m/s,  J = {J:.2f} N s", xlim=(0, 1), ylim=(0, top))
    for ax in axes[:, 0]:
        ax.set_ylabel('ω (rad/s)')
    for ax in axes[-1]:
        ax.set_xlabel('κ / π')
    fig.colorbar(im, ax=axes, shrink=0.7, label='Simulated velocity power (dB, per κ)')
    fig.legend(handles=[
        Line2D([], [], marker='o', ls='', ms=5, color=ORANGE, label='Impact wave, allowed'),
        Line2D([], [], marker='o', ls='', ms=3, color='#b0b0b0',
               label='Root not allowed (passes a wall)'),
        Line2D([], [], ls='--', color=INK, label='No internal mass'),
        Line2D([], [], ls=':', color=INK, label='Locked internal mass')],
        loc='outside lower center', ncols=4)
    fig.suptitle('Impact waves (theory) over the simulated dispersion')
    cc.save(fig, out, '1_branches.png')


def fig_amplitude(rows, p, width_linear, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout='constrained')
    v = [r['v0'] for r in rows]

    def band(ax, key, color, label=None):
        ax.fill_between(v, [r[key + '_min'] for r in rows], [r[key + '_max'] for r in rows],
                        color=color, alpha=0.18, lw=0)
        ax.plot(v, [r[key] for r in rows], 'o-', color=color, ms=5, lw=1.6, label=label)

    ax = axes[0]
    band(ax, 'shift_percent', BLUE)
    locked = 100 * (1 / np.sqrt(1 + p['mu'] / p['m']) - 1)
    for y, text, x, ha in ((0, 'No internal mass', 0.98, 'right'),
                           (locked, 'Locked internal mass', 0.02, 'left')):
        ax.axhline(y, color=MUTED, ls='--', lw=1.1)
        ax.annotate(text, (x, y), xycoords=('axes fraction', 'data'), xytext=(0, 4),
                    textcoords='offset points', ha=ha, fontsize=9, color='#666666')
    ax.set(title='Frequency shift of the main curve', ylabel='Median shift, κ ≥ 0.3π (%)')

    ax = axes[1]
    band(ax, 'k_eq', BLUE, 'From the impacts (median container)')
    good = [r for r in rows if r['k_fit_valid']]
    if good:
        x, y = [r['v0'] for r in good], np.array([r['k_fit'] for r in good])
        ax.errorbar(x, y, yerr=[y - [r['k_fit_min'] for r in good],
                                [r['k_fit_max'] for r in good] - y],
                    fmt='s', color=ORANGE, ms=5, lw=1.4,
                    label='Fitted to the curve (only where one spring fits)')
    ax.set_yscale('log')
    ax.set(title='Equivalent internal spring', ylabel='Stiffness (N/m)')
    ax.set_ylim(ax.get_ylim()[0] / 6, None)              # room for the legend
    ax.legend(loc='lower right', fontsize=9)

    ax = axes[2]
    band(ax, 'width', BLUE)
    ax.axhline(width_linear, color=MUTED, ls='--', lw=1.1)
    ax.annotate('No internal mass', (0.98, width_linear), xycoords=('axes fraction', 'data'),
                xytext=(0, 4), textcoords='offset points', ha='right', fontsize=9,
                color='#666666')
    ax.set_ylim(0, None)
    ax.set(title='Blur of the dispersion curve', ylabel='Spectral width (rad/s)')
    for ax in axes:
        plain_log_ticks(ax)
        ax.set_xlabel('Initial speed |v0| (m/s)')
        ax.grid(True, axis='y')
    fig.suptitle('Nonlinearity against amplitude (band: range over the repeated runs)')
    cc.save(fig, out, '2_amplitude.png')


def fig_equivalent_spring(cells, p, out):
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout='constrained')
    for first, color, label in ((False, BLUE, 'Other containers'), (True, ORANGE, 'Container 1')):
        q = [(c['J_rms'], c['k_eq']) for c in cells
             if (c['container'] == 1) == first and c['impacts'] >= 5]
        if q:
            ax.plot(*np.array(q).T, 'o', ms=4.5, mew=0.6, mec='white', color=color, label=label)
    J = np.array([c['J_rms'] for c in cells if c['impacts'] >= 5])
    if len(J):
        J = np.geomspace(J.min(), J.max(), 100)
        ax.plot(J, 0.75 * J**2 * (1 / p['m'] + 1 / p['mu']) / p['D']**2, color=INK, lw=1.4,
                label='Free bouncing: ¾ J² (1/m + 1/μ) / D²')
    ax.set(xscale='log', yscale='log', xlabel='RMS impulse per impact J (N s)',
           ylabel='Equivalent stiffness (N/m)', title='Equivalent spring of every container')
    ax.grid(True)
    ax.legend(loc='upper left')
    cc.save(fig, out, '3_equivalent_spring.png')


def fig_shift_map(v, kappa, shift, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout='constrained')
    im = ax.pcolormesh(kappa / np.pi, np.arange(len(v)), shift, cmap=cc.DIVERGING,
                       vmin=-25, vmax=25, shading='nearest')
    ax.set_yticks(np.arange(len(v)), [f'{s:g}' for s in v])
    ax.set(xlabel='κ / π', ylabel='Initial speed |v0| (m/s)',
           title='Frequency shift from the chain without internal mass')
    fig.colorbar(im, ax=ax, extend='both', label='Shift (%, median of the repeated runs)')
    cc.save(fig, out, '4_frequency_shift.png')


def fig_stability(rows, out):
    kappas = sorted({r['kappa_over_pi'] for r in rows})
    fig, axes = plt.subplots(1, len(kappas), figsize=(4.3 * len(kappas), 4.4), sharey=True,
                             squeeze=False, layout='constrained')
    for ax, q in zip(axes[0], kappas):
        for top, color in ((False, BLUE), (True, ORANGE)):
            for ok in (True, False):
                s = [(r['J'], r['growth_per_period']) for r in rows if r['kappa_over_pi'] == q
                     and r['top_branch'] == top and r['reliable'] == ok]
                if s:
                    ax.plot(*np.array(s).T, 'o', ms=6, color=color, mfc=color if ok else 'none')
        ax.axhline(1, color=MUTED, ls='--', lw=1.1)
        plain_log_ticks(ax)
        ax.set(yscale='log', title=f'κ = {q:.2f}π', xlabel='Impulse J (N s)')
        ax.grid(True, axis='y')
    axes[0, 0].set_ylabel('Growth of a small disturbance\nper wave period')
    fig.legend(handles=[
        Line2D([], [], marker='o', ls='', color=ORANGE, label='Top branch'),
        Line2D([], [], marker='o', ls='', color=BLUE, label='Lower branches'),
        Line2D([], [], marker='o', ls='', color=MUTED, mfc='none',
               label='Not reliable (almost grazing)'),
        Line2D([], [], color=MUTED, ls='--', label='No growth')],
        loc='outside lower center', ncols=4)
    fig.suptitle(f'Stability of the impact waves (ring of {RING} containers)')
    cc.save(fig, out, '5_stability.png')


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description='Nonlinear dispersion of the impact chain.')
    ap.add_argument('--v0', nargs='+', type=float,
                    default=[0.5, 0.7, 1, 1.4, 2, 2.8, 4, 5.6, 8, 10, 14, 20],
                    help='Initial speeds [m/s]')
    ap.add_argument('--show', nargs='+', type=float, default=[1, 2, 10],
                    help='Speeds drawn in figure 1 (must be in --v0)')
    ap.add_argument('--repeats', type=int, default=3,
                    help='Runs per speed, with speeds spread over +-0.5%%; shows how much '
                         'the irregular motion scatters the results')
    ap.add_argument('--ndof', type=int, default=20, help='Number of containers')
    ap.add_argument('--m', type=float, default=1.0, help='Container mass [kg]')
    ap.add_argument('--mu', type=float, default=0.3, help='Internal mass [kg]')
    ap.add_argument('--k', type=float, default=1.0, help='Chain spring [N/m]')
    ap.add_argument('--gap', type=float, default=1.0, help='Clearance D on each side [m]')
    ap.add_argument('--t-end', type=float, default=100.0, help='Simulated time [s]')
    ap.add_argument('--dt', type=float, default=0.002, help='Newmark time step [s]')
    ap.add_argument('--stability', action='store_true', help='Also compute wave stability')
    ap.add_argument('--stability-j', nargs='+', type=float,
                    default=[0.14, 0.26, 0.5, 0.8, 1.2, 2, 4], help='Impulses J [N s]')
    ap.add_argument('--tag', default='nonlinearity', help='Name of the results subfolder')
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    speeds = sorted({abs(v) for v in a.v0})
    stride = max(1, int(round(0.01 / a.dt)))
    if a.ndof < 4 or a.repeats < 1 or min(a.m, a.mu, a.k, a.gap, a.dt, a.t_end) <= 0:
        ap.error('--ndof must be >= 4, --repeats >= 1; other parameters must be positive')
    if min(speeds) <= 0 or min(a.stability_j) <= 0:
        ap.error('--v0 and --stability-j must be nonzero')
    p = dict(ndof=a.ndof, m=a.m, mu=a.mu, k=a.k, c=0.0, k_in=a.k, c_in=0.0, D=a.gap,
             r=1.0, t_end=a.t_end, dt=a.dt, stride=stride)
    out = sc.result_dir(a.tag)
    os.makedirs(out, exist_ok=True)
    w0 = np.sqrt(a.k / a.m)
    w_min = 0.12 * w0

    offsets = np.linspace(-0.005, 0.005, a.repeats) if a.repeats > 1 else np.zeros(1)
    offsets = offsets[np.argsort(np.abs(offsets), kind='stable')]    # nominal speed first
    jobs = [('linear', -1.0, p)] + [('impact', -v * (1 + e), p) for v in speeds for e in offsets]
    print(f'{len(jobs)} simulations of {a.t_end:g} s')
    with ProcessPoolExecutor(a.jobs) as pool:
        linear, *res = pool.map(measure, jobs)
        groups = [res[i * a.repeats:(i + 1) * a.repeats] for i in range(len(speeds))]

        kappa, long = linear['kappa'], linear['kappa'] >= 0.3 * np.pi
        rows, cells, shifts = [], [], []
        for v, g in zip(speeds, groups):
            g[0]['v0'] = v
            shift = np.array([100 * (r['peaks'] / linear['peaks'] - 1) for r in g])
            shifts.append(np.median(shift, axis=0))
            values = {'shift_percent': np.median(shift[:, long], axis=1),
                      'k_eq': [np.median(r['k_eq'][1:]) for r in g],
                      'k_fit': [r['k_fit'] for r in g],
                      'fit_error': [r['fit_error'] for r in g],
                      'width': [r['width'] for r in g],
                      'J': [np.median(r['J_mean'][1:]) for r in g]}
            row = {'v0': v, 'v0_over_D_w0': v / (a.gap * w0),
                   'impacts': int(np.median([r['count'].sum() for r in g])),
                   'k_eq_container_1': np.median([r['k_eq'][0] for r in g]),
                   # one spring is a fair model only if every run fits within
                   # the frequency resolution of the simulation
                   'k_fit_valid': all(r['fit_inside'] and r['fit_error'] < 2 * np.pi / a.t_end
                                      for r in g)}
            for key, val in values.items():
                row.update({key: np.median(val), key + '_min': np.min(val),
                            key + '_max': np.max(val)})
            rows.append(row)
            cells += [{'v0': v, 'container': i + 1, 'impacts': int(g[0]['count'][i]),
                       'J_mean': g[0]['J_mean'][i], 'J_rms': g[0]['J_rms'][i],
                       'k_eq': g[0]['k_eq'][i]} for i in range(a.ndof)]
            print(f"|v0|={v:5g}  impacts={row['impacts']:5d}  J={row['J']:.3f} N s  "
                  f"shift={row['shift_percent']:+6.1f}%  k_eq={row['k_eq']:.3f}  "
                  + (f"k_fit={row['k_fit']:.3f}  " if row['k_fit_valid']
                     else 'k_fit: none  ') +
                  f"width={row['width']:.2f} rad/s")

        shown = [g[0] for v, g in zip(speeds, groups)
                 if v in a.show and np.median(g[0]['J_mean'][1:]) > 0]
        waves = []
        for r in shown:
            J = np.median(r['J_mean'][1:])
            for q in np.linspace(0.0413, 0.9987, 80) * np.pi:
                waves += [{'v0': r['v0'], 'J': J, 'kappa_over_pi': q / np.pi, 'omega': w,
                           'allowed': is_allowed(q, J, w, p)}
                          for w in wave_frequencies(q, J, p, w_min)]

        cc.write_csv(os.path.join(out, 'sweep.csv'), rows)
        cc.write_csv(os.path.join(out, 'containers.csv'), cells)
        if waves:
            cc.write_csv(os.path.join(out, 'branches.csv'), waves)
            fig_branches(shown, waves, p, out)
        fig_amplitude(rows, p, linear['width'], out)
        fig_equivalent_spring(cells, p, out)
        fig_shift_map(speeds, kappa, np.array(shifts), out)

        if a.stability:
            jobs, top = [], []
            for q in (np.pi / 4, np.pi / 2, 3 * np.pi / 4):       # fit on the ring
                for J in a.stability_j:
                    w_all = wave_frequencies(q, J, p, 0.25 * w0)
                    for w in w_all:
                        if is_allowed(q, J, w, p):
                            jobs.append((q, J, w, p, 500))
                            top.append(w == w_all[-1])
            print(f'Stability of {len(jobs)} waves ...', flush=True)
            rows = [{**r, 'top_branch': t} for r, t in zip(pool.map(stability, jobs), top)]
            cc.write_csv(os.path.join(out, 'stability.csv'), rows)
            fig_stability(rows, out)
            good = [r for r in rows if r['reliable']]
            print(f"{sum(r['growth_per_period'] < 1.05 for r in good)} of {len(good)} reliable "
                  f"waves show no growth; largest repeat error "
                  f"{max((r['repeat_error'] for r in good), default=0):.1e}")


if __name__ == '__main__':
    main()
