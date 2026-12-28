"""
impact_dispersion.py
--------------------
Dispersion curve of a struck chain in which all internal masses hit their walls,
compared with a formula without fitted constants: the bouncing masses are treated
as a "gas in a box" with a Gaussian spread of speeds.

  s = rms relative speed of the internal masses / (D w0)      (one parameter)
  units in the script: k = m = D = 1, so w0 = 1;  eps = mu / m

Run from the repository root:
    python Case_Comparison/impact_dispersion.py
Derivation: section 11 of ANALYSIS.md.
Output (Results_Case_Comparison/impact_dispersion/):
  1_dispersion_maps.png, 2_formula_vs_simulation.png, dispersion.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.special import wofz

import compare_cases as cc
import exact_solution as es
import solve_cases as sc
from compare_cases import INK, Line2D, plt

DT, SEGMENT = 0.2, 2000                 # output step; samples per spectrum (time 400)
W = 2 * np.pi * np.fft.rfftfreq(SEGMENT, DT)
BAND = 2.6                              # frequencies searched for the chain wave
LEVELS = (0.15, 0.3, 0.5, 0.7, 1.0, 1.5, 2.5)          # alpha / sqrt(N)
SHADES = ('#f9b48f', '#f47230', '#b3470f', '#b5d3f7', '#4f9beb', '#17509a', '#0c2f5e')


# =============================================================================
# Formula
# =============================================================================

def response(w, s):
    """Mean displacement of the bouncing masses per unit acceleration at frequency w."""
    q = np.arange(1, 60, 2)[:, None]
    zeta = w / (np.sqrt(2) * q * np.pi * s / 2)
    return (32 / (np.pi * q)**4 * (1 + 1j * np.sqrt(np.pi) * zeta * wofz(zeta))).sum(0) / s**2


def spectrum(w, bare, s, eps):
    """Velocity spectrum of the containers for the wave with frequency `bare` without masses."""
    A = eps / (1 + eps) * response(w, s) - 1 / ((1 + eps) * w**2)
    return np.real(w) * np.imag(A / (1 + bare**2 * A))


def typical_speed(alpha, n, eps, share_1=0.0):
    """s from equal sharing of the energy (section 10); share_1: part kept by mass 1."""
    e = (1 - 1 / (n * (1 + eps)) - share_1) / (3 * (n - 1))
    return alpha * np.sqrt(e * (1 + eps) / eps)


# =============================================================================
# Peaks
# =============================================================================

def measured_like(bare, s, eps):
    """Formula on the grid W, broadened by the same Hann window as the simulation."""
    fine = 10
    dw = W[1] / fine
    w = np.arange(1, len(W) * fine) * dw
    S = np.r_[0, spectrum(w[w < 4] + 1j * dw, bare, s, eps)]          # 1j dw: resolves sharp peaks
    x = np.arange(-4 * fine, 4 * fine + 1) / fine
    with np.errstate(divide='ignore', invalid='ignore'):
        kernel = np.where(np.abs(np.abs(x) - 1) < 1e-9, 0.5, np.sinc(x) / (1 - x**2))**2
    S = np.convolve(S, kernel / kernel.sum(), 'same')[::fine]
    return np.pad(S, (0, len(W) - len(S)))


def peak(S):
    """
    Frequency of the peak (parabola through the top) and its width (area / height),
    inside the chain band. Above it lies the bouncing line of a trapped mass 1.
    """
    S = np.convolve(S, np.ones(5) / 5, 'same')[W < BAND]
    i = int(np.clip(S.argmax(), 1, len(S) - 2))
    a, b, c = S[i - 1:i + 2]
    return W[i] + 0.5 * (a - c) / (a - 2 * b + c) * W[1], S.sum() / b * W[1]


# =============================================================================
# Simulation
# =============================================================================

def simulate(job):
    """Spectrum of every mode, late in the run (skip) of a chain struck at container 1."""
    level, eps, n, seed, t_end, skip = job
    alpha = level * np.sqrt(n) * (1 + 0.003 * seed)
    p = dict(ndof=n, m=1.0, mu=eps, k=1.0, D=1.0, t_end=t_end)
    r = es.solve(alpha, p, dt_out=DT)
    keep = r['t'] >= skip
    q = r['vx'][keep] @ es.chain_modes(p)[1]
    size = min(SEGMENT, len(q))
    hann = np.hanning(size)[:, None]
    P = np.mean([np.abs(np.fft.rfft(q[i:i + size] * hann, SEGMENT, axis=0))**2
                 for i in range(0, len(q) - size + 1, size // 2)], axis=0)
    speed2 = ((r['vx'] - r['vy'])[keep]**2).mean(0)
    return P, speed2, eps / (1 + eps) * speed2[0] / alpha**2


def study(results, level, eps, n):
    P = np.mean([r[0] for r in results], axis=0)
    s = np.sqrt(np.mean([r[1][1:].mean() for r in results]))
    share_1 = np.mean([r[2] for r in results])
    bare = 2 * np.sin(np.arange(n) * np.pi / (2 * n))
    rows = []
    for j in range(1, n):
        (w, width), (wf, width_f) = peak(P[:, j]), peak(measured_like(bare[j], s, eps))
        rows.append({'alpha_over_sqrt_N': level, 'eps': eps, 'N': n, 's': s, 'kappa_over_pi': j / n,
                     'no_mass': bare[j], 'simulation': w, 'formula': wf, 'width_simulation': width,
                     'width_formula': width_f})
    return {'level': level, 'eps': eps, 'N': n, 's': s, 's_equal': typical_speed(level * np.sqrt(n), n, eps, share_1),
            'P': P, 'rows': rows}


def column(study_, key):
    return np.array([r[key] for r in study_['rows']])


def crossover(bare, shift, eps):
    """No-mass frequency at which the shift is first half of the locked shift."""
    half = 0.5 * (1 / np.sqrt(1 + eps) - 1)
    above = np.flatnonzero((shift > half) & (bare > 0.2))
    if not len(above) or above[0] == 0:
        return np.nan
    i = above[0]
    return np.interp(half, shift[i - 1:i + 1], bare[i - 1:i + 1])


# =============================================================================
# Figures
# =============================================================================

def fig_maps(studies, out):
    chosen = [s for s in studies if s['level'] in (0.15, 0.5, 1.5)]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.8), sharex=True, sharey=True, layout='constrained')
    fine = np.linspace(0, 1, 200)
    for col, (s, name) in enumerate(zip(chosen, ('Low', 'Medium', 'High'))):
        kappa, bare = column(s, 'kappa_over_pi'), column(s, 'no_mass')
        formula = np.array([measured_like(b, s['s'], s['eps']) for b in bare]).T
        for row, (Z, key) in enumerate(((s['P'][:, 1:], 'simulation'), (formula, 'formula'))):
            ax = axes[row, col]
            top = W < BAND
            im = ax.pcolormesh(kappa, W[top], 10 * np.log10(Z[top] / Z[top].max(0) + 1e-9), vmin=-20, vmax=0,
                               cmap=cc.SEQUENTIAL, shading='nearest', rasterized=True)
            ax.plot(fine, 2 * np.sin(fine * np.pi / 2), color=INK, ls='--', lw=1.1)
            ax.plot(fine, 2 * np.sin(fine * np.pi / 2) / np.sqrt(1 + s['eps']), color=INK, ls=':', lw=1.5)
            ax.plot(kappa, column(s, key), 'o', ms=3, color='#f47230')
            ax.set_title(f"{name} speed, s = {s['s']:.2f}: {key}")
    for ax in axes[1]:
        ax.set_xlabel('κ / π')
    for ax in axes[:, 0]:
        ax.set_ylabel('ω / ω0')
    fig.colorbar(im, ax=axes, label='dB, per wavenumber', shrink=0.6)
    fig.legend(handles=[Line2D([], [], color=INK, ls='--', label='No internal mass'),
                        Line2D([], [], color=INK, ls=':', label='Locked mass'),
                        Line2D([], [], color='#f47230', ls='', marker='o', ms=4, label='Peak')],
               loc='outside lower center', ncols=3)
    fig.suptitle('Dispersion of the struck chain with impacts (N = 50, ε = 0.3)')
    cc.save(fig, out, '1_dispersion_maps.png')


def fig_compare(studies, curves, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout='constrained')
    for s, color in zip(studies, SHADES):
        keep = column(s, 'kappa_over_pi') > 0.09
        x, bare = column(s, 'kappa_over_pi')[keep], column(s, 'no_mass')[keep]
        for ax, sim, formula, base in ((axes[0], 'simulation', 'formula', 1),
                                       (axes[1], 'width_simulation', 'width_formula', 0)):
            ax.plot(x, 100 * (column(s, formula)[keep] / bare - base), color=color, lw=1.6)
            ax.plot(x, 100 * (column(s, sim)[keep] / bare - base), 'o', ms=3.5, color=color,
                    label=f"s = {s['s']:.2f}")
    axes[0].axhline(100 * (1 / np.sqrt(1.3) - 1), color=INK, ls=':', lw=1.3)
    axes[0].set(title='Shift of the peak (dots: simulation, lines: formula)', xlabel='κ / π',
                ylabel='ω / ω(no internal mass) − 1 (%)', ylim=(-22, 20))
    axes[0].legend(ncols=4, loc='upper center', fontsize=8.5)
    axes[1].set(title='Width of the peak', xlabel='κ / π', ylabel='Area / height / ω(no internal mass) (%)',
                ylim=(0, 90))
    ax = axes[2]
    for eps, (x, y), color in curves:
        ax.plot(x, y, color=color, lw=1.6, label=f'Formula, ε = {eps:g}')
        pts = [(s['s'], crossover(column(s, 'no_mass'), column(s, 'simulation') / column(s, 'no_mass') - 1, eps))
               for s in STUDIED if s['eps'] == eps]
        ax.plot(*np.array(pts).T, 'o', ms=6, mfc='none', mec=color)
    ax.axhline(2, color=INK, ls='--', lw=1, label='Top of the band')
    ax.set(title='Where the masses unlock (circles: simulation)', xlabel='s = rms bounce speed / (D ω0)',
           ylabel='ω(no internal mass) / ω0 at half the shift', xlim=(0, 1.2), ylim=(0, 2.3))
    ax.legend(loc='lower right')
    for ax in axes:
        ax.grid(True)
    cc.save(fig, out, '2_formula_vs_simulation.png')


STUDIED = []


def main():
    out = sc.result_dir('impact_dispersion')
    os.makedirs(out, exist_ok=True)
    cases = [(x, 0.3, 50) for x in LEVELS] + [(x, e, 50) for e in (0.1, 1.0) for x in (0.3, 0.7)] + [(0.5, 0.3, 100)]
    early = [(x, 0.3, 100) for x in (0.1, 0.2, 1.0)]
    jobs = [(*c, seed, 1400.0 if c[0] < 1.5 else 1000.0, 200.0) for c in cases for seed in range(3)]
    jobs += [(*c, seed, 100.0, 0.0) for c in early for seed in range(3)]
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][0] * jobs[i][2] * jobs[i][4])
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        done = dict(zip(order, pool.map(simulate, [jobs[i] for i in order])))
    results = [study([done[3 * i + q] for q in range(3)], *c) for i, c in enumerate(cases + early)]
    STUDIED.extend(results[:len(cases)])
    cc.write_csv(os.path.join(out, 'dispersion.csv'), [r for s in STUDIED for r in s['rows']])

    print('Width, simulation / formula (median, kappa > 0.1 pi): ' + ', '.join(
        f"s={s['s']:.2f}: {np.median((column(s, 'width_simulation') / column(s, 'width_formula'))[5:]):.2f}" for s in STUDIED))
    print('Error of the peak frequency in % of the no-mass frequency, kappa > 0.1 pi (median, 90 % of waves below)')
    for i, s in enumerate(results):
        keep = column(s, 'kappa_over_pi') > 0.1
        bare = column(s, 'no_mass')[keep]
        sim, formula = column(s, 'simulation')[keep], column(s, 'formula')[keep]
        locked = bare / np.sqrt(1 + s['eps'])
        def err(x):
            e = 100 * np.abs(x - sim) / bare
            return f'{np.median(e):4.1f} ({np.quantile(e, 0.9):4.1f})'
        print(f"  {'first 100/w0, ' if i >= len(cases) else ''}a/sqrtN={s['level']:g} eps={s['eps']:g} N={s['N']}: "
              f"s={s['s']:.2f} (equal sharing {s['s_equal']:.2f}) | formula {err(formula)} | locked {err(locked)} | "
              f"no mass {err(bare)} | shift {100 * np.min(sim / bare - 1):.1f} to {100 * np.max(sim / bare - 1):.1f} %")
    speeds, bare = np.linspace(0.1, 1.2, 12), np.linspace(0.1, 2.6, 64)
    curves = []
    for eps, color in ((0.1, '#00b894'), (0.3, '#257de0'), (1.0, '#f47230')):
        y = [crossover(bare, np.array([peak(measured_like(b, s, eps))[0] for b in bare]) / bare - 1, eps) for s in speeds]
        curves.append((eps, (speeds, y), color))
        slope = np.nanmedian((np.array(y) / speeds)[speeds > 0.25])
        print(f'  unlocking, eps={eps:g}: no-mass frequency = {slope:.2f} s, above the band for s > {2 / slope:.2f}')
    fig_maps(STUDIED[:len(LEVELS)], out)
    fig_compare(STUDIED[:len(LEVELS)], curves, out)


if __name__ == '__main__':
    main()
