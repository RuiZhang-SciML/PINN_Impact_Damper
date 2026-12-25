"""
impact_effect.py
----------------
Ways other than the dispersion curve to measure what the impacts do. Strike on container 1,
free ends, real impact, compared with the same chain without internal masses.

  1. energy: share taken by the internal masses (r = 1), energy lost (r < 1), time to lose half
  2. nonlinearity: response per unit strike, peak speed along the chain, spreading over wavelengths
  3. number of containers: the same strike per container for N = 2 to 100

Energies leave out the steady drift of the whole chain. Units k = m = D = 1, eps = 0.3.

Run from the repository root (needs numba):
    python Case_Comparison/impact_effect.py
Explanation: section 20 of ANALYSIS.md.
Output (Results_Case_Comparison/impact_effect/): three figures, energy.csv, length.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import branch_width as bw
import branches as br
import compare_cases as cc
import solve_cases as sc
from compare_cases import INK, plt

EPS = 0.3
MR = EPS / (1 + EPS)
N, STEP = 50, 0.2
LEVELS = (0.15, 0.45, 1.2)               # alpha / sqrt(N)
SHADES = {0.15: '#84b9f3', 0.45: '#257de0', 1.2: '#0c2f5e'}
LENGTHS = (2, 5, 16, 50, 100)
RUNS = 12


def history(n, start, t_end, r=1.0, eps=EPS):
    """States (x, vx, y, vy) every STEP. eps = 0: no internal mass. start = (x, vx)."""
    x, vx = (np.array(v, float) for v in start)
    y, vy = np.zeros(n), np.zeros(n)
    mu, p, A = (eps, 0, 0.0) if eps else (1.0, 2, 0.0)              # A = 0: no contact force
    out = np.empty((int(round(t_end / STEP)) + 1, 4, n))
    out[0] = x, vx, y, vy
    if eps:
        y += x
        out[0, 2] = y
    for row in range(1, len(out)):
        br.run(x, vx, y, vy, mu, p, A, 0.0, 0.01, 20, 1, r)
        out[row] = x, vx, y, vy
    return out


def energies(h, eps=EPS):
    """Energy of the containers with their springs, and of the internal masses, without drift."""
    x, vx, y, vy = (h[:, i] for i in range(4))
    drift = ((vx + eps * vy).mean(1) / (1 + eps))[:, None]
    box = 0.5 * ((vx - drift)**2).sum(1) + 0.5 * (np.diff(x, axis=1)**2).sum(1)
    return box, 0.5 * eps * ((vy - drift)**2).sum(1)


def struck(n, alpha):
    v = np.zeros(n)
    v[0] = alpha
    return np.zeros(n), v


def decay_time(level, n, r):
    """tau in E = E0 / (1 + t / tau)^2, energy shared equally (section 20)."""
    e0 = 0.5 * level**2 * n * (1 - 1 / (n * (1 + EPS)))
    s = np.sqrt(2 * e0 / (3 * n - 2) / MR)
    return 3 * np.sqrt(2 * np.pi) / ((1 - r * r) * s)


def energy_job(args):
    n, level, r, t_end, seed = args
    alpha = level * np.sqrt(n) * (1 + 0.02 * (seed / RUNS - 0.5))
    box, inner = energies(history(n, struck(n, alpha), t_end, r))
    return np.array([box, inner]) / (box[0] + inner[0])


def half_time(E):
    i = int(np.argmax(E < 0.5))
    return i * STEP if E[i] < 0.5 else np.nan


def spread_job(args):
    """Start in one standing wave (kappa near pi / 8); share of its container energy left."""
    s0, eps, m = args
    w, Q = br.modes(N)
    keep = []
    for phase in np.linspace(0.05, 0.45, RUNS) * np.pi:
        amp = s0 * np.sqrt(N)
        h = history(N, (Q[:, m] * amp * np.sin(phase) / w[m], Q[:, m] * amp * np.cos(phase)), 400, 1.0, eps)
        qx, qv = h[:, 0] @ Q, h[:, 1] @ Q
        E = 0.5 * (qv**2 + (w * qx)**2)[:, 1:]
        keep.append(E[:, m - 1] / E[0, m - 1])
    return np.mean(keep, 0)


def main():
    out = sc.result_dir('impact_effect')
    os.makedirs(out, exist_ok=True)
    grid = [(N, a, 1.0, 400) for a in LEVELS] + [(N, a, 0.7, 1000) for a in LEVELS]
    grid += [(N, a, r, 40 + 1.5 * decay_time(a, N, r)) for a in (0.1, 0.2, 0.3, 0.6, 0.9, 1.8) for r in (0.7,)]
    grid += [(N, a, r, 40 + 1.5 * decay_time(a, N, r)) for a in LEVELS for r in (0.5, 0.9)]
    grid += [(n, a, 0.7, 40 + 1.5 * decay_time(a, n, 0.7)) for n in LENGTHS if n != N for a in LEVELS]
    grid += [(n, 0.45, 1.0, 400) for n in LENGTHS if n != N]
    spread = [(s, EPS, m) for m in (N // 8, 2) for s in LEVELS] + [(0.45, 0.0, 2)]
    maps = [(n, EPS, 0.52, seed) for n in LENGTHS for seed in range(4)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        a = pool.map(energy_job, [(*g, seed) for g in grid for seed in range(RUNS)], chunksize=4)
        b = pool.map(spread_job, spread)
        c = pool.map(bw.job, maps)
        a, b, c = list(a), list(b), list(c)
    E = {g[:3]: np.mean(a[RUNS * i:RUNS * (i + 1)], axis=0) for i, g in enumerate(grid)}

    rows = []
    print('Time to lose half of the energy: simulation, formula 0.41 tau')
    for (n, level, r), e in E.items():
        if r < 1:
            f = (np.sqrt(2) - 1) * decay_time(level, n, r)
            rows.append({'N': n, 'alpha_over_sqrt_N': level, 'r': r, 'half_time': half_time(e.sum(0)), 'formula': f})
            print(f"  N={n:3d} alpha/sqrt(N)={level:4.2f} r={r}: {rows[-1]['half_time']:6.1f} {f:6.1f}  ratio {rows[-1]['half_time'] / f:.2f}")
    cc.write_csv(os.path.join(out, 'energy.csv'), rows)
    print('Share of energy in internal masses, r = 1, late (t > 200); equal sharing gives N / (3 N - 2) minus drift part')
    for (n, level, r), e in E.items():
        if r == 1:
            print(f'  N={n} alpha/sqrt(N)={level}: {e[1, 1000:].mean():.3f}   equal sharing {(n - 1 / (1 + EPS) * EPS) / (3 * n - 2):.3f}; '
                  f'energy error {abs(e.sum(0)[-1] - 1):.1e}')

    # ---- figure 1
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5), layout='constrained')
    t = np.arange(int(1000 / STEP) + 1) * STEP
    for level, color in SHADES.items():
        e = E[N, level, 1.0]
        axes[0].plot(t[:e.shape[1]], 100 * br.smooth(e[1], 25)[:e.shape[1]], color=color, label=f'α/√N = {level}')
        e = E[N, level, 0.7].sum(0)
        axes[1].semilogy(t, 100 * e, color=color, label=f'α/√N = {level}')
        axes[1].plot(t, 100 / (1 + t / decay_time(level, N, 0.7))**2, color=color, ls='--', lw=1.2)
    axes[0].axhline(100 / 3, color=INK, ls='--', lw=1, label='Equal sharing: 1/3')
    axes[0].set(title='Energy taken by the internal masses (r = 1)', xlabel='ω0 t', ylabel='% of the energy', xlim=(0, 380), ylim=(0, 60))
    axes[1].axhline(100, color=INK, ls=':', lw=1.4, label='No internal mass, or no impacts')
    axes[1].set(title='Energy left with loss (r = 0.7); dashed: formula', xlabel='ω0 t', ylabel='% of the energy', ylim=(0.3, 150))
    for r, m in ((0.9, 's'), (0.7, 'o'), (0.5, '^')):
        q = sorted((v['alpha_over_sqrt_N'], v['half_time'], v['formula']) for v in rows if v['N'] == N and v['r'] == r)
        line, = axes[2].loglog([v[0] for v in q], [v[1] for v in q], m, ms=6, label=f'r = {r}, simulation')
        axes[2].plot([v[0] for v in q], [v[2] for v in q], color=line.get_color(), lw=1.2)
    axes[2].set(title='Time to lose half of the energy; lines: formula', xlabel='Strike α / √N', ylabel='ω0 t')
    for ax in axes:
        ax.grid(True)
        ax.legend()
    fig.suptitle(f'Effect of the impacts on energy (N = {N}, ε = {EPS})')
    cc.save(fig, out, '1_energy.png')

    # ---- figure 2
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5), layout='constrained')
    n = 50
    linear = history(n, struck(n, 1.0), 60, eps=0.0)
    axes[0].plot(np.arange(1, n + 1), 100 * np.abs(linear[:, 1]).max(0), color=INK, ls=':', lw=1.6, label='No internal mass')
    index = []
    alphas = np.array([0.1, 0.2, 0.4, 0.7, 1, 1.5, 2, 3, 5, 8, 15, 30])
    first = lambda h: h[:int(60 / STEP) + 1, 1]
    for alpha in alphas:
        v = first(history(n, struck(n, alpha), 60)) / alpha
        index.append(100 * np.sqrt(((v - linear[:, 1])**2).mean() / (linear[:, 1]**2).mean()))
    for alpha, color in ((1.5, '#84b9f3'), (3, '#257de0'), (8, '#0c2f5e'), (30, '#f47230')):
        h = history(n, struck(n, alpha), 60)
        axes[0].plot(np.arange(1, n + 1), 100 * np.abs(h[:, 1]).max(0) / alpha, color=color, label=f'α = {alpha:g}')
    axes[0].set(title='Highest speed of each container (r = 1)', xlabel='Container', ylabel='% of the strike speed', ylim=(0, 100))
    axes[1].semilogx(alphas, index, 'o-', color='#257de0')
    axes[1].axhline(0, color=INK, lw=1)
    axes[1].set(title='Difference from the linear chain, first 60/ω0', xlabel='Strike α', ylabel='% (rms, response per unit strike)')
    for (s, eps, m), e in zip(spread, b):
        if eps and m == 2:
            continue
        axes[2].plot(t[:len(e)], 100 * e, color=SHADES[s] if eps else INK, ls='-' if eps else ':', label=f'Speed level {s}' if eps else 'No internal mass')
    axes[2].set(title='Energy left in the starting wave, κ ≈ π/8 (r = 1)', xlabel='ω0 t', ylabel='%', ylim=(0, 110))
    axes[0].legend()
    axes[2].legend()
    for ax in axes:
        ax.grid(True)
    fig.suptitle('Measures of the nonlinearity')
    cc.save(fig, out, '2_nonlinearity.png')
    print('Difference from linear chain, %:', dict(zip(alphas.tolist(), np.round(index, 1).tolist())))
    print('Time until the first wavelength keeps half:', {(m, s): half_time(e) for (s, eps, m), e in zip(spread, b) if eps},
          'late value %:', {(m, s, eps): round(100 * float(e[1000:].mean()), 1) for (s, eps, m), e in zip(spread, b)})

    # ---- figure 3
    fig, axes = plt.subplots(1, len(LENGTHS) + 1, figsize=(20, 4.6), layout='constrained')
    k = (bw.W > 0.03) & (bw.W < 3)
    rows = []
    for i, n in enumerate(LENGTHS):
        P = sum(q[0] for q in c[4 * i:4 * i + 4])
        w = br.modes(n)[0]
        Z = np.array([br.smooth(P[:, j], 15)[k] for j in range(1, n)]).T
        axes[i].pcolormesh(np.arange(1, n) / n, bw.W[k][::4], (10 * np.log10(Z / Z.max(0) + 1e-9))[::4], vmin=-25, vmax=0,
                           cmap=cc.SEQUENTIAL, shading='nearest', rasterized=True) if n > 2 else axes[i].pcolormesh(
                           [0.4, 0.6], bw.W[k][::4], (10 * np.log10(Z / Z.max(0) + 1e-9))[::4][:-1], vmin=-25, vmax=0, cmap=cc.SEQUENTIAL)
        fine = np.linspace(0.01, 1, 100)
        for branch in br.spring_branches(2 * np.sin(fine * np.pi / 2), EPS, 0.52):
            axes[i].plot(fine, branch, color='#f47230', lw=1.3)
        axes[i].set(title=f'N = {n}: {n - 1} wavelength{"s" if n > 2 else ""}', xlabel='κ / π', xlim=(0, 1), ylim=(0, 3))
        js = range(1, n, max(1, n // 25))
        peak = [bw.width(P[:, j])[0] for j in js]
        axes[-1].plot(w[list(js)], peak, 'os^Dx'[i], ms=5, label=f'N = {n}')
        for j, v in zip(js, peak):
            rows.append({'N': n, 'no_mass': w[j], 'main_peak': v})
    axes[0].set_ylabel('ω / ω0')
    axes[-1].set(title='Main peaks together', xlabel='Ω / ω0', ylabel='ω / ω0', ylim=(0, 3))
    axes[-1].legend()
    axes[-1].grid(True)
    fig.suptitle(f'Number of containers, same energy per container (s = 0.52, ε = {EPS})')
    cc.save(fig, out, '3_number_of_containers.png')
    cc.write_csv(os.path.join(out, 'length.csv'), rows)
    ref = np.array(sorted((v['no_mass'], v['main_peak']) for v in rows if v['N'] == 100))
    for n in LENGTHS[:-1]:
        d = [100 * abs(v['main_peak'] / np.interp(v['no_mass'], *ref.T) - 1) for v in rows if v['N'] == n and v['no_mass'] >= ref[0, 0]]
        print(f'  N={n}: main peak against N=100, median {np.median(d):.1f} %, largest {max(d):.0f} %')


if __name__ == '__main__':
    main()
