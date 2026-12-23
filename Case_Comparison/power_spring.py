"""
power_spring.py
---------------
Can the smooth spring  F = K k D (z/D)^19  (z = container - internal mass) replace the impact
when K is ONE fixed number for all energies?

  1. force, one container after the same strike, exact bouncing frequency
  2. dispersion maps with impact and with the spring at low, medium and high speed

K is chosen once, at s = 0.52: same rms z as a mass between walls. No other fitted value.
s = rms relative speed / (D w0); units k = m = D = 1; no loss, no forcing.

Run from the repository root (needs numba):
    python Case_Comparison/power_spring.py
Explanation: section 17 of ANALYSIS.md.
Output (Results_Case_Comparison/power_spring/): two figures, comparison.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor
from math import gamma

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import branches as br
import compare_cases as cc
import solve_cases as sc
from compare_cases import INK, Line2D, plt

EPS, N = 0.3, 50
MR = EPS / (1 + EPS)
SPEEDS = (0.05, 0.1, 0.15, 0.3, 0.52, 0.9, 1.5, 2.5)
POWERS = (4, 10, 20, 40)                 # of the energy; the force has one less
STARTS, PARTS = 16, 4
W = br.W
ORANGE, BLUE = '#f47230', '#257de0'


def coefficient(p, s=0.52):
    """A in the spring energy A |z|^p; the force coefficient is K = p A."""
    return br.spring_size(p, br.energy_scale(EPS, s))


def period(p, A, E):
    """Exact period of one mass (reduced mass MR) with energy E on the spring A |z|^p."""
    Z, u = (E / A)**(1 / p), np.sqrt(2 * E / MR)
    return 4 * Z / u * np.sqrt(np.pi) * gamma(1 + 1 / p) / gamma(0.5 + 1 / p)


def equivalent(p, A, s):
    """Linear spring with the same <zF> and <z^2> (exact means for equal sharing of energy)."""
    T = br.energy_scale(EPS, s)
    return T / (1 / 3 if p == 0 else (T / A)**(2 / p) * gamma(3 / p) / gamma(1 / p))


def branches(bare, kc):
    b, c = bare**2 + kc * (1 + EPS) / EPS, bare**2 * kc / EPS
    root = np.sqrt(b * b - 4 * c)
    return np.sqrt((b - root) / 2), np.sqrt((b + root) / 2)


def job(args):
    p, s, seed = args
    (w, Q), T = br.modes(N), br.energy_scale(EPS, s)
    A = coefficient(p) if p else 0.0
    rng = np.random.default_rng([seed, p, int(1000 * s)])
    L = br.L
    hann = np.hanning(L)[:, None]
    P, R, drift = 0, 0, 0
    for _ in range(STARTS // PARTS):
        q = rng.normal(size=N) * np.sqrt(T) * np.where(w > 1e-6, 1 / np.maximum(w, 1e-6), 0)
        x, vx, vy = Q @ q, rng.normal(size=N) * np.sqrt(T), rng.normal(size=N) * np.sqrt(T / EPS)
        z = (rng.gamma(1 / p, T / A, N)**(1 / p) * rng.choice([-1, 1], N)) if p else rng.uniform(-1, 1, N)
        y = x - z

        def energy():
            return 0.5 * ((vx**2).sum() + EPS * (vy**2).sum() + (np.diff(x)**2).sum()) + (A * (np.abs(x - y)**p).sum() if p else 0)
        E = energy()
        fine = 4 if p > 20 else 1                                   # z^39 needs smaller steps
        out = br.run(x, vx, y, vy, EPS, p, A, 0.0, 0.005 / fine, 40 * fine, 3 * L)
        drift = max(drift, abs(energy() / E - 1))
        for i in range(0, 2 * L + 1, L // 2):
            P = P + np.abs(np.fft.rfft(out[i:i + L, 0] @ Q * hann, axis=0))**2
            R = R + np.abs(np.fft.rfft(out[i:i + L, 1] @ Q * hann, axis=0))**2
    return P, R, drift


def strike(p, v0, t_end=30.0):
    """One container held by a spring w0, struck at v0; returns t and z."""
    x, vx, y, vy = np.zeros(1), np.array([v0]), np.zeros(1), np.zeros(1)
    z = [0.0]
    for _ in range(int(t_end / 0.005)):                             # run() moves x, vx, y, vy on
        br.run(x, vx, y, vy, EPS, p, coefficient(p) if p else 0.0, 1.0, 0.0005, 10, 1)
        z.append(x[0] - y[0])
    return np.arange(len(z)) * 0.005, np.array(z)


def turning_times(t, z, w_sign=0.5):
    """Times of the turns of z near the walls."""
    v = np.diff(z)
    i = np.flatnonzero((v[:-1] * v[1:] < 0) & (np.abs(z[1:-1]) > w_sign)) + 1
    return t[i]


def difference(a, b):
    """Share of the spectrum at the wrong frequency, mean over wavenumbers, %."""
    k = (W > 0.03) & (W < 5)
    share = lambda S: br.smooth(S, 15)[k] / S[k].sum()
    return 50 * np.mean([np.abs(share(a[:, j]) - share(b[:, j])).sum() for j in range(1, N)])


def main_peak(S):
    q = br.smooth(S, 7)
    return W[int(q[W < 5].argmax())]


def fig_spring(out):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6), layout='constrained')
    ax = axes[0, 0]
    z = np.linspace(-1.25, 1.25, 1001)
    for p, color in ((4, '#00b894'), (20, BLUE)):
        ax.plot(z, p * coefficient(p) * np.abs(z)**(p - 1) * np.sign(z), color=color, label=f'K z^{p - 1}, K = {p * coefficient(p):.2g}')
    for wall in (-1, 1):
        ax.axvline(wall, color=INK, lw=1.8, label='Rigid wall' if wall > 0 else None)
    ax.set(ylim=(-6, 6), title='Contact force', xlabel='z / D', ylabel='Force / (k D)')
    ax.legend()
    ax = axes[0, 1]
    u = np.logspace(-1.5, 1, 100)
    for p, color in ((4, '#00b894'), (20, BLUE)):
        A = coefficient(p)
        ax.loglog(u, [2 * np.pi / period(p, A, 0.5 * MR * v * v) for v in u], color=color, label=f'z^{p - 1}, exact')
    ax.loglog(u, np.pi * u / 2, color=INK, label='Impact, exact')
    ax.set(title='Bouncing frequency of one mass', xlabel='Speed at z = 0, u / (D ω0)', ylabel='ω / ω0')
    ax.legend()
    for ax, v0 in zip(axes[1], (1.5, 5.0)):
        for p, color, name in ((0, INK, 'Impact'), (20, BLUE, 'z^19')):
            t, z = strike(p, v0)
            ax.plot(t, z, color=color, lw=1.4, label=name)
        ax.set(title=f'One container after a strike, α = {v0:g}', xlabel='ω0 t', ylabel='z / D', ylim=(-1.6, 1.6))
        ax.legend(ncols=2, loc='upper right')
    for ax in axes.flat:
        ax.grid(True)
    fig.suptitle('Spring z^19 with one fixed coefficient in place of the impact (ε = 0.3)')
    cc.save(fig, out, '1_spring_z19.png')


def fig_maps(data, out):
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 15), sharex=True, sharey=True, layout='constrained')
    kappa, fine = np.arange(1, N) / N, np.linspace(0.01, 1, 200)
    bare = 2 * np.sin(fine * np.pi / 2)
    for row, (i, p, name) in enumerate(((0, 0, 'container, impact'), (0, 20, 'container, z^19'),
                                        (1, 0, 'internal mass, impact'), (1, 20, 'internal mass, z^19'))):
        for ax, s in zip(axes[row], (0.15, 0.52, 1.5)):
            im = br.draw(ax, kappa, data[p, s][i][:, 1:].T)
            for line in branches(bare, equivalent(p, coefficient(p) if p else 0, s)):
                ax.plot(fine, line, color=ORANGE, lw=1.5)
            ax.set_title(f's = {s:g}: {name}', fontsize=11)
            ax.set_ylim(0, 4)
    for ax in axes[-1]:
        ax.set_xlabel('κ / π')
    for ax in axes[:, 0]:
        ax.set_ylabel('ω / ω0')
    fig.colorbar(im, ax=axes, label='dB, per wavenumber', shrink=0.4)
    fig.legend(handles=[Line2D([], [], color=ORANGE, label='Two branches, formula with k_c')], loc='outside lower center')
    fig.suptitle(f'Dispersion: impact against the fixed spring z^19 (N = {N}, ε = {EPS})')
    cc.save(fig, out, '2_dispersion_z19.png')


def main():
    out = sc.result_dir('power_spring')
    os.makedirs(out, exist_ok=True)
    cases = [(p, s) for p in (0,) + POWERS for s in SPEEDS]
    jobs = [(*c, seed) for c in cases for seed in range(PARTS)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        results = list(pool.map(job, jobs))
    data, half = {}, {}
    for i, c in enumerate(cases):
        r = results[PARTS * i:PARTS * (i + 1)]
        data[c] = [sum(q[a] for q in r) for a in (0, 1)]
        half[c] = [[sum(q[a] for q in r[h:h + 2]) for a in (0, 1)] for h in (0, 2)]
        if max(q[2] for q in r) > 0.03:
            print(f'  largest energy error for {c}: {max(q[2] for q in r):.3f}')

    print('Fixed coefficients K:', {f'z^{p - 1}': round(p * coefficient(p), 4) for p in POWERS})
    A = coefficient(20)
    for E in (0.01, 1.0):                                           # check of the exact period
        x, vx = np.zeros(1), np.array([np.sqrt(2 * E / MR) * MR])
        y, vy = np.zeros(1), np.array([-np.sqrt(2 * E / MR) * MR / EPS])
        r = br.run(x, vx, y, vy, EPS, 20, A, 0.0, 0.0002, 5, int(40 * period(20, A, E) / 0.001))[:, 1, 0]
        up = np.flatnonzero((r[:-1] < 0) & (r[1:] >= 0))
        print(f'  period at E = {E}: exact {period(20, A, E):.4f}, simulated {(up[-1] - up[0]) / (len(up) - 1) * 0.001:.4f}')
    rows = []
    print('Difference from the impact, % (container / internal mass); last line: impact against itself')
    for p in POWERS + (0,):
        line = []
        for s in SPEEDS:
            pair = [(data[p, s][a], data[0, s][a]) if p else (half[0, s][0][a], half[0, s][1][a]) for a in (0, 1)]
            d = [difference(*q) for q in pair]
            shift = 100 * np.median([abs(main_peak(data[p, s][0][:, j]) / main_peak(data[0, s][0][:, j]) - 1) for j in range(1, N)])
            two = np.mean([len(br.visible(data[p, s][1][:, j])) == 2 for j in range(1, N)])
            rows.append({'force': f'z^{p - 1}' if p else 'impact', 's': s, 'container_%': d[0], 'internal_%': d[1],
                         'main_peak_shift_%': shift, 'two_peaks_internal_%': 100 * two})
            line.append(f'{s:g}: {d[0]:.0f}/{d[1]:.0f} (peak {shift:.1f}, two {100 * two:.0f})')
        print(f"  {rows[-1]['force']:7s}", ' | '.join(line))
    cc.write_csv(os.path.join(out, 'comparison.csv'), rows)
    print('Equivalent spring k_c, impact and z^19:', ', '.join(
        f'{s:g}: {equivalent(0, 0, s):.3g} {equivalent(20, A, s):.3g}' for s in SPEEDS))
    print('Turning times of z after a strike, impact and z^19')
    for v0 in (1.5, 5.0):
        a, b = (turning_times(*strike(p, v0)) for p in (0, 20))
        print(f'  alpha={v0:g}:', a[:8].round(2), b[:8].round(2))
    fig_spring(out)
    fig_maps(data, out)


if __name__ == '__main__':
    main()
