"""
theory.py
---------
Analytical dispersion relation of the chain with irregular impacts, tested against simulation.
Derivation: THEORY.md. Everything follows from one relation,

    (1 + eps) w^2 [1 + beta W^2 G(w)] = W^2,   W = 2 w0 sin(kappa/2),  beta = eps/(1+eps),

with the response G of the bouncing mass in three versions (nothing fitted):
    spring            G = 1 / (3 s^2 - w^2)
    spring + dashpot  G = 1 / (3 s^2 - w^2 - i sqrt(8/pi) s w)
    kinetic           free flights with a Gaussian spread of speeds (impact_dispersion.py)

Checks: exact averages, whole spectra, picked curves, and the nonlinearity index
d ln(frequency) / d ln(energy). Units k = m = D = 1, N = 50, no loss.

Run from the repository root (needs numba):
    python Case_Comparison/theory.py
Output (Results_Case_Comparison/theory/): two figures, theory.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import branches as br
import compare_cases as cc
import impact_dispersion as gas
import picked_curve as pc
import solve_cases as sc
from compare_cases import INK, Line2D, plt

N, W = br.N, br.W
SPEEDS, EPS = pc.SPEEDS, (0.3, 1.0)
STEP = 1.15                              # speeds s / STEP and s * STEP for the index
STARTS, PARTS = 48, 8
ORANGE, BLUE, GREEN = '#f47230', '#257de0', '#00b894'


# =============================================================================
# Theory
# =============================================================================

def response(w, s, model):
    if model == 'kinetic':
        return gas.response(w, s)
    return 1 / (3 * s * s - w * w - 1j * np.sqrt(8 / np.pi) * s * w * (model == 'dashpot'))


def spectra(w, bare, eps, s, model):
    """Velocity spectra of the container and of the relative motion (exact relation between them)."""
    A = eps / (1 + eps) * response(w, s, model) - 1 / ((1 + eps) * w**2)
    S = w * np.imag(A / (1 + bare**2 * A))
    return S, S * (((1 + eps) * w**2 - bare**2) / (eps * w**2))**2


def curves(args):
    """Curves of the theory, picked exactly as in the simulation; and the spectra."""
    bare, eps, s, model = args
    P, R = spectra(np.maximum(W, 1e-3) + 0j, bare, eps, s, model)
    P, R = P.real, R.real
    R[0] = 0
    fine = np.linspace(0.002, 6, 20000)
    _, low, high = pc.pick(P, R)
    return fine[spectra(fine + 0j, bare, eps, s, model)[0].real.argmax()], low, high, P, R


def index(bare, eps, s):
    """d ln w / d ln E on both branches, from w^4 - w^2 [W^2 + 3 s^2] + 3 s^2 W^2 / (1 + eps) = 0."""
    a = 3 * s * s
    out = []
    for w in pc.spring(bare, eps, 3 * br.energy_scale(eps, s)):
        out.append(a * (w**2 - bare**2 / (1 + eps)) / (2 * w**2 * (2 * w**2 - bare**2 - a)))
    return out


def averages(args):
    """Time averages for every wavenumber: <v^2>/<x^2>, <w^2>/<z^2>, correlation of x and z."""
    eps, s, seed = args
    (w, Q), T = br.modes(N), br.energy_scale(eps, s)
    rng = np.random.default_rng(seed)
    m = np.zeros((5, N))
    for _ in range(10):
        q = rng.normal(size=N) * np.sqrt(T) * np.where(w > 1e-6, 1 / np.maximum(w, 1e-6), 0)
        x, vx, vy = Q @ q, rng.normal(size=N) * np.sqrt(T), rng.normal(size=N) * np.sqrt(T / eps)
        y = x - rng.uniform(-1, 1, N)
        for _ in range(400):
            br.run(x, vx, y, vy, eps, 0, 0.0, 0.0, 0.01, 100, 1)
            a, b, c, d = x @ Q, vx @ Q, (x - y) @ Q, (vx - vy) @ Q
            m += np.array([a * a, b * b, c * c, d * d, a * c])
    return m[:, 1:]


# =============================================================================
# Main
# =============================================================================

def main():
    out = sc.result_dir('theory')
    os.makedirs(out, exist_ok=True)
    bare, kappa = br.modes(N)[0][1:], np.arange(1, N) / N
    main_cases = [(e, s) for e in EPS for s, _ in SPEEDS]
    side = [(0.3, s * f) for s, _ in SPEEDS for f in (1 / STEP, STEP)]
    models = ('dashpot', 'kinetic')
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        a = pool.map(br.job, [(N, e, s, 0, seed + 50, STARTS // PARTS) for e, s in main_cases + side for seed in range(PARTS)])
        b = pool.map(curves, [(w, e, s, m) for e, s in main_cases for m in models for w in bare], chunksize=8)
        c = pool.map(averages, [(e, s, seed) for e, s in main_cases for seed in range(4)])
        a, b, c = list(a), list(b), list(c)
    sim = {}
    for i, case in enumerate(main_cases + side):
        P, R = (np.mean([q[j] for q in a[PARTS * i:PARTS * (i + 1)]], axis=0) for j in (0, 1))
        sim[case] = P, R, np.array([pc.pick(P[:, j], R[:, j]) for j in range(1, N)]).T
    M = N - 1
    theory = {(case, m): b[(2 * i + k) * M:(2 * i + k + 1) * M] for i, case in enumerate(main_cases) for k, m in enumerate(models)}

    print('Exact averages, simulation / theory (mean over wavenumbers), correlation')
    for i, (e, s) in enumerate(main_cases):
        X, V, Z, U, C = sum(c[4 * i:4 * i + 4])
        print(f'  eps={e:g} s={s:g}: <v2>/(W2 <x2>) {(V / X / bare**2).mean():.3f}, <w2>/(3 s2 <z2>) {(U / Z / (3 * s * s)).mean():.3f}, '
              f'corr {(C / np.sqrt(X * Z)).mean():+.3f}')
    k = (W > 0.05) & (W < 5)
    share = lambda S: br.smooth(S, 15)[k] / S[k].sum()
    mid = lambda u, v: 100 * float(np.nanmedian(np.abs(u / v - 1)))
    rows = []
    print('Median error of the curves, % (container, lower, upper) and share of the spectrum at the wrong frequency, % (container, relative)')
    for e, s in main_cases:
        P, R, (c0, l0, h0) = sim[e, s]
        low, high = pc.spring(bare, e, 3 * br.energy_scale(e, s))
        near = np.where(np.abs(c0 - low) < np.abs(c0 - high), low, high)
        rows.append({'eps': e, 's': s, 'model': 'spring', 'container_%': mid(near, c0), 'lower_%': mid(low, l0), 'upper_%': mid(high, h0),
                     'spectrum_container_%': np.nan, 'spectrum_relative_%': np.nan})
        for m in models:
            t = theory[(e, s), m]
            g = np.array([q[:3] for q in t]).T
            wrong = [np.mean([50 * np.abs(share(t[j - 1][3 + n]) - share(S[:, j])).sum() for j in range(5, N)]) for n, S in enumerate((P, R))]
            rows.append({'eps': e, 's': s, 'model': m, 'container_%': mid(g[0], c0), 'lower_%': mid(g[1], l0), 'upper_%': mid(g[2], h0),
                         'spectrum_container_%': wrong[0], 'spectrum_relative_%': wrong[1]})
        for r in rows[-3:]:
            print(f"  eps={e:g} s={s:g} {r['model']:8s}", ' '.join(f'{v:5.1f}' for v in list(r.values())[3:]))
    cc.write_csv(os.path.join(out, 'theory.csv'), rows)

    # ---- figure 1: curves and spectra
    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5), layout='constrained')
    fine = np.linspace(0.005, 1, 300)
    j = N // 2
    for col, (s, name) in enumerate(SPEEDS):
        ax = axes[0, col]
        _, R, (c0, l0, h0) = sim[0.3, s]
        for line in pc.spring(2 * np.sin(fine * np.pi / 2), 0.3, 3 * br.energy_scale(0.3, s)):
            ax.plot(fine, line, color=ORANGE, lw=1.8)
        g = np.array([q[:3] for q in theory[(0.3, s), 'kinetic']]).T
        for v in g[1:]:
            ax.plot(kappa, v, color=BLUE, lw=1.8)
        ax.plot(kappa, h0, 's', ms=4, mfc='none', color=INK)
        ax.plot(kappa, l0, '^', ms=4, mfc='none', color=INK)
        ax.set(title=f'{name} speed s = {s:g}: two branches', xlabel='κ / π', ylim=(0, 4), xlim=(0, 1))
        ax.grid(True)
        ax = axes[1, col]
        q = (W > 0.03) & (W < 5)
        ax.plot(W[q], br.smooth(R[:, j], 7)[q] / R[q, j].sum() / W[1], color=INK, lw=2.4, alpha=0.55)
        for m, color in (('dashpot', GREEN), ('kinetic', BLUE)):
            S = theory[(0.3, s), m][j - 1][4]
            ax.plot(W[q], S[q] / S[q].sum() / W[1], color=color, lw=1.5)
        for line in pc.spring(bare[j - 1:j], 0.3, 3 * br.energy_scale(0.3, s)):
            ax.axvline(line[0], color=ORANGE, lw=1.4)
        ax.set(title=f'Spectrum of the relative motion, κ = {j / N:.1f}π', xlabel='ω / ω0', xlim=(0, 5), ylim=(0, None))
        ax.grid(True)
    axes[0, 0].set_ylabel('ω / ω0')
    axes[1, 0].set_ylabel('Spectral density')
    fig.legend(handles=[Line2D([], [], ls='', marker='s', mfc='none', color=INK, label='Simulation, picked (top)'),
                        Line2D([], [], color=INK, lw=2.4, alpha=0.55, label='Simulation (bottom)'),
                        Line2D([], [], color=ORANGE, label='Spring'), Line2D([], [], color=GREEN, label='Spring + dashpot'),
                        Line2D([], [], color=BLUE, label='Kinetic formula')], loc='outside lower center', ncols=5)
    fig.suptitle(f'Analytical dispersion relation against simulation (real impact, N = {N}, ε = 0.3, nothing fitted)')
    cc.save(fig, out, '1_theory_and_simulation.png')

    # ---- figure 2: nonlinearity index
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True, layout='constrained')
    print('Nonlinearity index: mean absolute difference simulation - formula (lower, upper)')
    for ax, (s, name) in zip(axes, SPEEDS):
        (_, _, a0), (_, _, a1) = sim[0.3, s / STEP], sim[0.3, s * STEP]
        measured = np.log(a1 / a0) / (4 * np.log(STEP))
        low, high = index(2 * np.sin(fine * np.pi / 2), 0.3, s)
        ax.plot(fine, low, color=ORANGE, lw=1.8, label='Lower branch, formula')
        ax.plot(fine, high, color=BLUE, lw=1.8, label='Upper branch, formula')
        smooth = lambda v: np.array([np.nanmedian(v[max(0, i - 2):i + 3]) if np.isfinite(v[max(0, i - 2):i + 3]).any() else np.nan for i in range(M)])
        ax.plot(kappa, smooth(measured[1]), '^', ms=5, mfc='none', color=ORANGE, label='Lower branch, simulation')
        ax.plot(kappa, smooth(measured[2]), 's', ms=5, mfc='none', color=BLUE, label='Upper branch, simulation')
        for v in (0, 0.5):
            ax.axhline(v, color=INK, ls=':', lw=1.2)
        ax.set(title=f'{name} speed s = {s:g}', xlabel='κ / π', ylim=(-0.15, 0.7), xlim=(0, 1))
        ax.grid(True)
        d = [np.nanmean(np.abs(smooth(measured[q + 1]) - index(bare, 0.3, s)[q])) for q in (0, 1)]
        print(f'  s={s:g}: {d[0]:.2f} {d[1]:.2f}')
    axes[0].set_ylabel('d ln ω / d ln E   (0: linear, 0.5: pure impact)')
    axes[1].legend(fontsize=9)
    fig.suptitle('Nonlinearity index: how much a branch moves with energy (ε = 0.3)')
    cc.save(fig, out, '2_nonlinearity_index.png')


if __name__ == '__main__':
    main()
