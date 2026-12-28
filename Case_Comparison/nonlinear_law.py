"""
nonlinear_law.py
----------------
The nonlinearity of the impacts written as one law: a wave feels the bouncing
masses as an effective mass that depends only on nu = omega D / sigma, with sigma
the rms relative speed of the internal masses (so it depends on the energy).

    omega^2 M(nu) = W(kappa)^2 m,     M / m = (1 + eps) / (1 - eps h(nu))

Checks: the speeds really have a Gaussian spread; data for all impact strengths and
mass ratios follow the law; the exact travelling wave formula of section 2 agrees with
the frequencies listed in the Word note in References/.

Run from the repository root (after impact_dispersion.py, whose dispersion.csv it reads):
    python Case_Comparison/nonlinear_law.py
Explanation: section 12 of ANALYSIS.md.
Output (Results_Case_Comparison/nonlinear_law/): 1_nonlinear_law.png, speeds.csv
"""

import csv
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.special import wofz

import compare_cases as cc
import exact_solution as es
import solve_cases as sc
from compare_cases import INK, plt

COLORS = {0.1: '#00b894', 0.3: '#257de0', 1.0: '#f47230'}
LEVELS = ((0.15, '#f9b48f'), (0.5, '#f47230'), (1.0, '#4f9beb'), (1.5, '#0c2f5e'))


def h(nu):
    """omega^2 G: 0 for fast masses (locked), -1 for slow masses (not felt)."""
    q = np.arange(1, 200, 2)[:, None]
    zeta = np.sqrt(2) * nu / (q * np.pi)
    return nu**2 * (32 / (np.pi * q)**4 * (1 + 1j * np.sqrt(np.pi) * zeta * wofz(zeta))).sum(0)


def effective_mass(nu, eps):
    """M / m; the imaginary part is energy taken from the wave by the masses."""
    return (1 + eps) / (1 - eps * h(nu))


def relative_speeds(job):
    level, seed = job
    n = 50
    p = dict(ndof=n, m=1.0, mu=0.3, k=1.0, D=1.0, t_end=1200.0)
    r = es.solve(level * np.sqrt(n) * (1 + 0.003 * seed), p, dt_out=1.0)
    return (r['vx'] - r['vy'])[300:, 1:].ravel()


def check_note():
    """kappa = pi/2, mu = 0.3: D/J of section 2 at the frequencies listed in the note."""
    listed = np.array([0.06732208702, 0.07440300046, 0.08314738247, 0.09421877212, 0.1086869804, 0.1283940737,
                       0.1567995166, 0.2012230526, 0.2799524084, 0.4387564963, 0.5642767143, 1.518130365])
    W = np.sqrt(2)
    series = np.pi / (4 * listed * W) * np.tan(np.pi * W / (2 * listed))      # sum over odd n, exact here
    return listed, np.pi / (4 * 0.3 * listed) + 2 * listed / np.pi * series


def main():
    out = sc.result_dir('nonlinear_law')
    source = os.path.join(sc.result_dir('impact_dispersion'), 'dispersion.csv')
    if not os.path.exists(source):
        raise SystemExit(f'{source} not found: run impact_dispersion.py first')
    os.makedirs(out, exist_ok=True)
    with open(source) as f:
        data = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    data = [r for r in data if r['kappa_over_pi'] > 0.1]

    listed, ratio = check_note()
    print('Word note, kappa = pi/2: D/J at the 12 listed frequencies: ' + ' '.join(f'{x:.4f}' for x in ratio))

    jobs = [(level, seed) for level, _ in LEVELS for seed in range(3)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        samples = list(pool.map(relative_speeds, jobs))
    speeds, rows = [], []
    for i, (level, color) in enumerate(LEVELS):
        v = np.concatenate(samples[3 * i:3 * i + 3])
        q = v / v.std()
        rows.append({'alpha_over_sqrt_N': level, 's': v.std(), 'kurtosis': (q**4).mean(),
                     'beyond_2_rms': (np.abs(q) > 2).mean(), 'beyond_3_rms': (np.abs(q) > 3).mean()})
        speeds.append((v.std(), q, color))
        print('  s = {s:.2f}: kurtosis {kurtosis:.2f} (Gaussian 3), beyond 2 rms {beyond_2_rms:.4f} (0.0455), '
              'beyond 3 rms {beyond_3_rms:.4f} (0.0027)'.format(**rows[-1]))
    cc.write_csv(os.path.join(out, 'speeds.csv'), rows)

    nu = np.linspace(0.02, 14, 1400)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    x = np.linspace(-4, 4, 200)
    axes[0].plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.3, label='Gaussian')
    for s, q, color in speeds:
        p, edges = np.histogram(q, 41, (-4, 4), density=True)
        axes[0].plot((edges[1:] + edges[:-1]) / 2, np.where(p > 0, p, np.nan), 'o', ms=3.5, color=color, label=f's = {s:.2f}')
    axes[0].set(yscale='log', ylim=(1e-4, 1), title='Relative speeds of the internal masses',
                xlabel='Relative speed / rms value', ylabel='Probability density')
    axes[0].legend(loc='lower center', fontsize=9)

    for eps, color in COLORS.items():
        s = [r for r in data if r['eps'] == eps]
        X = np.array([r['simulation'] / r['s'] for r in s])
        felt = np.array([(r['no_mass'] / r['simulation'])**2 - 1 for r in s]) / eps
        form = np.array([(r['no_mass'] / r['formula'])**2 - 1 for r in s]) / eps
        keep = X < 14
        axes[1].plot(X[keep], felt[keep], 'o', ms=2.5, alpha=0.55, color=color)
        M = effective_mass(nu, eps)
        axes[1].plot(nu, (M.real - 1) / eps, color=color, lw=1.8, label=f'ε = {eps:g}')
        axes[2].plot(nu, M.imag / eps, color=color, lw=1.8, label=f'ε = {eps:g}')
        i = M.imag.argmax()
        half = nu[np.flatnonzero((M.real - 1) / eps < 0.5)[0]]
        print(f'  eps = {eps:g}: half of the mass felt at nu = {half:.2f}, largest loss Im M/mu = {M.imag[i] / eps:.2f} '
              f'at nu = {nu[i]:.2f}; mass felt, simulation - peak of the formula: median {np.median(np.abs(felt - form)):.2f} of mu')
    axes[1].axhline(1, color=INK, ls=':', lw=1.2)
    axes[1].axhline(0, color=INK, ls='--', lw=1.1)
    axes[1].set(title='Part of μ felt by the wave (dots: simulation)', xlabel='ν = ω D / σ',
                ylabel='(M / m − 1) / ε', ylim=(-1, 2))
    axes[2].set(title='Energy taken from the wave (formula)', xlabel='ν = ω D / σ', ylabel='Im M / μ')
    for ax in axes[1:]:
        ax.legend()
    for ax in axes:
        ax.grid(True)
    fig.suptitle('The nonlinearity of the impacts: an effective mass that depends on the energy')
    cc.save(fig, out, '1_nonlinear_law.png')


if __name__ == '__main__':
    main()
