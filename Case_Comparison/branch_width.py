"""
branch_width.py
---------------
Width of the main dispersion branch when the impacts are irregular, and formulas for it.

Width G = full width at half maximum of the averaged spectrum of the container velocity at one
wavenumber. A wave with width G loses its amplitude as exp(-G t / 2).

    any speed    G = w Im M / Re M,  M = effective mass of nonlinear_law.py
    low speed    G = sqrt(8/pi) eps/(1+eps) s w0
    high speed   G = 0.263 eps/(1+eps)^2 (W/w0)^4 / s^3 w0,  W = 2 w0 sin(kappa/2)

Nothing is fitted. s = rms relative speed / (D w0); units k = m = D = 1; no loss, no forcing.

Run from the repository root (needs numba):
    python Case_Comparison/branch_width.py
Derivation: section 16 of ANALYSIS.md.
Output (Results_Case_Comparison/branch_width/): two figures, width.csv, internal_mass.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import branches as br
import compare_cases as cc
import impact_dispersion as gas
import nonlinear_law as law
import solve_cases as sc
from compare_cases import INK, Line2D, plt

L, DT, N = 8192, 0.2, 16                 # samples per spectrum (time 1638)
W = 2 * np.pi * np.fft.rfftfreq(L, DT)
EPS = (0.1, 0.3, 1.0)
SPEEDS = (0.05, 0.1, 0.2, 0.3, 0.52, 0.9, 1.5, 2.5)
STARTS, PARTS = 32, 4
COLORS = {0.1: '#00b894', 0.3: '#257de0', 1.0: '#f47230'}


# =============================================================================
# Formulas
# =============================================================================

def low_speed(eps, s):
    return np.sqrt(8 / np.pi) * eps / (1 + eps) * s


def high_speed(bare, eps, s):
    c = 32 * np.sqrt(2) / np.pi**4.5 * sum(q**-5.0 for q in range(1, 60, 2))
    return c * eps / (1 + eps)**2 * bare**4 / s**3


def mass_formula(bare, eps, s):
    """Frequency from w^2 Re M = W^2 and width w Im M / Re M (first solution from below)."""
    w = np.linspace(0.02 * bare, 2 * bare + 2 * s, 1500)
    M = law.effective_mass(w / s, eps)
    v = w**2 * M.real - bare**2
    i = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
    if not len(i):
        return np.nan, np.nan
    i = i[0]
    t = -v[i] / (v[i + 1] - v[i])
    w, M = w[i] + t * (w[i + 1] - w[i]), M[i] + t * (M[i + 1] - M[i])
    return w, w * M.imag / M.real


def measured_like(bare, eps, s):
    """Spectrum of the theory on the grid W, seen through the Hann window of the simulation."""
    fine = 8
    dw = W[1] / fine
    w = np.arange(1, int(7 / dw)) * dw
    S = np.r_[0, gas.spectrum(w + 0.5j * dw, bare, s, eps)]
    x = np.arange(-4 * fine, 4 * fine + 1) / fine
    with np.errstate(divide='ignore', invalid='ignore'):
        kernel = np.where(np.abs(np.abs(x) - 1) < 1e-9, 0.5, np.sinc(x) / (1 - x**2))**2
    S = np.convolve(S, kernel / kernel.sum(), 'same')[::fine]
    return np.pad(S, (0, len(W) - len(S)))


# =============================================================================
# Measurement
# =============================================================================

def job(args):
    n, eps, s, seed = args
    (w, Q), T = br.modes(n), br.energy_scale(eps, s)
    rng = np.random.default_rng([seed, n, int(1000 * s), int(1000 * eps)])
    hann = np.hanning(L)[:, None]
    P, R = 0, 0
    for _ in range(STARTS // PARTS):
        q = rng.normal(size=n) * np.sqrt(T) * np.where(w > 1e-6, 1 / np.maximum(w, 1e-6), 0)
        x, vx, vy = Q @ q, rng.normal(size=n) * np.sqrt(T), rng.normal(size=n) * np.sqrt(T / eps)
        out = br.run(x, vx, x - rng.uniform(-1, 1, n), vy, eps, 0, 0.0, float(n == 1), 0.01, 20, 2 * L)
        for i in (0, L // 2, L):
            P = P + np.abs(np.fft.rfft(out[i:i + L, 0] @ Q * hann, axis=0))**2
            R = R + np.abs(np.fft.rfft(out[i:i + L, 1] @ Q * hann, axis=0))**2
    return P, R


def theory(args):
    bare, eps, s = args
    return *width(measured_like(bare, eps, s)), mass_formula(bare, eps, s)[1]


def width(S, low=0.0, high=6.0):
    """Peak frequency and full width at half maximum, smoothed over a fifth of the width."""
    k = (W >= low) & (W < high)
    S, f, size = S[k], W[k], 3
    for _ in range(4):
        q = np.convolve(S, np.ones(size) / size, 'same')
        i = int(q.argmax())
        half = q[i] / 2
        a = i - int(np.argmax(np.r_[q[i::-1] < half, True]))
        b = i + int(np.argmax(np.r_[q[i:] < half, True]))
        left = f[0] if a < 0 else f[a] + (half - q[a]) / (q[a + 1] - q[a]) * W[1]
        right = f[-1] if b >= len(f) else f[b] - (half - q[b]) / (q[b - 1] - q[b]) * W[1]
        size = max(3, int(0.2 * (right - left) / W[1]) | 1)
    return f[i], right - left


# =============================================================================
# Figures
# =============================================================================

def fig_width(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3), layout='constrained')
    ax = axes[0]
    r = np.logspace(-0.7, 1.6, 150)
    for eps, color in COLORS.items():
        q = [v for v in rows if v['eps'] == eps and v['N'] == N and v['resolved']]
        ax.loglog([v['no_mass'] / v['s'] for v in q], [v['simulation'] / v['s'] for v in q], 'o', ms=3.5, color=color,
                  label=f'ε = {eps:g}: simulation')
        ax.plot(r, [mass_formula(a, eps, 1.0)[1] for a in r], color=color, lw=1.8)
        ax.plot(r[r < 2.2], high_speed(r[r < 2.2], eps, 1.0), color=color, ls=':', lw=1.3)
        ax.plot(r[r > 3], np.full((r > 3).sum(), low_speed(eps, 1.0)), color=color, ls='--', lw=1.3)
    ax.set(xlabel='Ω / (s ω0)   (fast masses left, slow masses right)', ylabel='Width / (s ω0)', ylim=(2e-3, 5),
           title='All speeds and wavenumbers on one curve')
    ax.legend(handles=ax.get_legend_handles_labels()[0] + [
        Line2D([], [], color=INK, label='ω Im M / Re M'), Line2D([], [], color=INK, ls=':', label='High-speed limit'),
        Line2D([], [], color=INK, ls='--', label='Low-speed limit')], fontsize=9, loc='lower right')
    ax = axes[1]
    for eps, color in COLORS.items():
        q = [v for v in rows if v['eps'] == eps and v['resolved']]
        ax.loglog([v['theory'] for v in q], [v['simulation'] for v in q], 'o', ms=3.5, color=color, label=f'ε = {eps:g}')
    line = np.array([5e-3, 3])
    ax.plot(line, line, color=INK, lw=1.2)
    ax.fill_between(line, line / 1.5, line * 1.5, color=INK, alpha=0.08, lw=0, label='Factor 1.5')
    ax.set(xlabel='Width from the theoretical spectrum / ω0', ylabel='Width in the simulation / ω0', title='Theory against simulation')
    ax.legend()
    ax = axes[2]
    for s, color in ((0.1, '#f9b48f'), (0.3, '#f47230'), (0.52, '#b3470f'), (0.9, '#4f9beb'), (1.5, '#0c2f5e')):
        q = [v for v in rows if v['eps'] == 0.3 and v['N'] == N and v['s'] == s and v['resolved']]
        ax.semilogy([v['kappa_over_pi'] for v in q], [v['peak'] / v['simulation'] / np.pi for v in q], 'o', ms=4, color=color, label=f's = {s:g}')
        x = np.linspace(0.05, 1, 60)
        f = [mass_formula(2 * np.sin(a * np.pi / 2), 0.3, s) for a in x]
        ax.plot(x, [a / b / np.pi for a, b in f], color=color, lw=1.4)
    ax.axhline(1, color=INK, ls='--', lw=1)
    ax.set(xlabel='κ / π', ylabel='Periods', ylim=(0.3, 300), title='Periods until the amplitude falls to 1/e (ε = 0.3)')
    ax.legend(ncols=2, fontsize=9)
    for ax in axes:
        ax.grid(True)
    fig.suptitle('Width of the main branch with irregular impacts (nothing fitted)')
    cc.save(fig, out, '1_width.png')


def fig_bands(rows, out):
    fig, axes = plt.subplots(1, 4, figsize=(17, 5), sharey=True, layout='constrained')
    x = np.linspace(0.02, 1, 100)
    bare = 2 * np.sin(x * np.pi / 2)
    for ax, s in zip(axes, (0.1, 0.3, 0.9, 1.5)):
        band = np.array([gas_band(b, 0.3, s) for b in bare])
        ax.fill_between(x, band[:, 0], band[:, 1], color='#84b9f3', alpha=0.6, lw=0, label='Theory: half-height range')
        q = [v for v in rows if v['eps'] == 0.3 and v['N'] == N and v['s'] == s]
        ax.errorbar([v['kappa_over_pi'] for v in q], [v['peak'] for v in q], yerr=[v['simulation'] / 2 for v in q],
                    fmt='o', ms=4, color='#f47230', lw=1.5, label='Simulation: peak ± half width')
        ax.plot(x, bare, color=INK, ls='--', lw=1, label='No internal mass')
        ax.plot(x, bare / np.sqrt(1.3), color=INK, ls=':', lw=1.4, label='Locked mass')
        ax.set(title=f's = {s:g}', xlabel='κ / π', ylim=(0, 2.7))
        ax.grid(True)
    axes[0].set_ylabel('ω / ω0')
    axes[0].legend(fontsize=9, loc='upper left')
    fig.suptitle('The main branch as a band (container motion, ε = 0.3)')
    cc.save(fig, out, '2_bands.png')


def gas_band(bare, eps, s):
    w = np.linspace(0.002, 5, 10000)
    S = gas.spectrum(w + 1e-3j, bare, s, eps)
    i = int(S.argmax())
    above = S > S[i] / 2
    a = i - int(np.argmax(~above[i::-1]))
    b = i + int(np.argmax(~above[i:]))
    return w[a], w[b]


def main():
    out = sc.result_dir('branch_width')
    os.makedirs(out, exist_ok=True)
    cases = [(N, e, s) for e in EPS for s in SPEEDS] + [(50, 0.3, 0.2), (50, 0.3, 1.5)]
    jobs = [(*c, seed) for c in cases for seed in range(PARTS)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        results = list(pool.map(job, jobs))
        points = [(br.modes(n)[0][j], e, s) for n, e, s in cases for j in range(1, n, 1 if n == N else 4)]
        formulas = iter(pool.map(theory, points, chunksize=8))
    rows, internal = [], []
    for i, (n, eps, s) in enumerate(cases):
        P, R = (sum(r[a] for r in results[PARTS * i:PARTS * (i + 1)]) for a in (0, 1))
        bare = br.modes(n)[0]
        for j in range(1, n, 1 if n == N else 4):
            peak, G = width(P[:, j])
            peak_t, G_t, simple = next(formulas)
            rows.append({'N': n, 'eps': eps, 's': s, 'kappa_over_pi': j / n, 'no_mass': bare[j], 'peak': peak,
                         'simulation': G, 'peak_theory': peak_t, 'theory': G_t, 'mass_formula': simple,
                         'low_speed': low_speed(eps, s), 'high_speed': high_speed(bare[j], eps, s),
                         'resolved': bool(G_t > 0.012 and G > 0.012)})         # window alone: 0.007
            if n == N and j in (2, 15):
                locked = bare[j] / np.sqrt(1 + eps)
                lo, up = width(R[:, j], high=locked), width(R[:, j], low=locked, high=15)
                internal.append({'eps': eps, 's': s, 'kappa_over_pi': j / n, 'lower_peak_over_s': lo[0] / s,
                                 'lower_width_over_s': lo[1] / s, 'upper_peak_over_s': up[0] / s, 'upper_width_over_s': up[1] / s})
    cc.write_csv(os.path.join(out, 'width.csv'), rows)
    cc.write_csv(os.path.join(out, 'internal_mass.csv'), internal)

    print('Median ratio simulation / formula and [10 %, 90 %] range')
    def report(name, q, key):
        r = np.array([v['simulation'] / v[key] for v in q])
        r = r[np.isfinite(r)]
        print(f'  {name}: {np.median(r):.2f} [{np.percentile(r, 10):.2f}, {np.percentile(r, 90):.2f}], {len(r)} points')
    good = [v for v in rows if v['resolved']]
    for eps in EPS:
        q = [v for v in good if v['eps'] == eps]
        report(f'eps={eps:g}, theoretical spectrum', q, 'theory')
        wide = [v for v in q if v['simulation'] > 0.03]             # window broadening negligible
        report(f'eps={eps:g}, w Im M / Re M      ', wide, 'mass_formula')
        for s in SPEEDS:
            t = [v for v in q if v['s'] == s]
            if t:
                report(f'   s={s:g}', t, 'theory')
        report(f'eps={eps:g}, low-speed limit, W/s > 6 ', [v for v in wide if v['no_mass'] > 6 * v['s']], 'low_speed')
        report(f'eps={eps:g}, high-speed limit, W/s < 1.3', [v for v in wide if v['no_mass'] < 1.3 * v['s']], 'high_speed')
    report('N=50', [v for v in good if v['N'] == 50], 'theory')
    r = np.linspace(1, 8, 1400)
    for eps in EPS:
        g = np.array([mass_formula(a, eps, 1.0)[1] / a for a in r])
        q = max((v for v in good if v['eps'] == eps), key=lambda v: v['simulation'] / v['no_mass'])
        print(f'  eps={eps:g}: largest width / W by formula {np.nanmax(g):.2f} at W/s = {r[np.nanargmax(g)]:.2f}; '
              f"simulation {q['simulation'] / q['no_mass']:.2f} at {q['no_mass'] / q['s']:.2f}")
    print('Internal mass: upper band at long waves, lower band at short waves, divided by s')
    for v in internal:
        if (v['kappa_over_pi'] < 0.5) == (v['s'] >= 0.52):
            band = 'upper' if v['s'] >= 0.52 else 'lower'
            print(f"  eps={v['eps']:g} s={v['s']:g} {band}: peak {v[band + '_peak_over_s']:.2f} width {v[band + '_width_over_s']:.2f}")
    fig_width(rows, out)
    fig_bands(rows, out)


if __name__ == '__main__':
    main()
