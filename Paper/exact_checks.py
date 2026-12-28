"""
exact_checks.py
---------------
Tests of the exact statements about the branches (Sections 3.4 to 3.6, 4.1, Appendix A) and of three details.

  A. rules     exact rules for the spectra, tested with simulations
  B. modes     the average spring with the dashpot has exactly two oscillating modes; the kinetic form gives two peaks
  C. details   change of the container peak, sum of the two indices with the kinetic form, position of the short waves

    python Paper/exact_checks.py      # about 1 minute on 4 cores
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import find_peaks
from scipy.signal.windows import blackmanharris

import peak_counts as pc

N, O = pc.N, pc.O
ROWS = 4096


def branches(bare, eps, s):
    """Both roots of the branch equation (13)."""
    b = bare**2 + 3 * s**2
    root = np.sqrt(b**2 - 12 * s**2 * bare**2 / (1 + eps))
    return np.sqrt((b - root) / 2), np.sqrt((b + root) / 2)


def positions(args):
    """Spectra of the container positions and their cross spectrum with the relative positions, summed over 6 starts.

    Positions are used because the velocities jump: their sampled values fold high frequencies back to low ones.
    """
    eps, s, seed = args
    rng = np.random.default_rng([11, seed, int(1e3 * s), int(1e3 * eps)])
    T, window = pc.br.energy_scale(eps, s), blackmanharris(ROWS)[:, None]
    auto = cross = mean = 0
    for _ in range(6):
        x = pc.Q @ (rng.normal(size=N) * np.sqrt(T) * np.where(O > 1e-6, 1 / np.maximum(O, 1e-6), 0))
        y = x - rng.uniform(-1, 1, N)
        vx, vy = rng.normal(size=N) * np.sqrt(T), rng.normal(size=N) * np.sqrt(T / eps)
        X, Z = np.empty((ROWS, N)), np.empty((ROWS, N))
        for row in range(ROWS):
            X[row], Z[row] = x, x - y
            pc.br.run(x, vx, y, vy, eps, 0, 0.0, 0.0, pc.STEP, pc.EVERY, 1)  # moves the arrays on in time
        X, Z = X @ pc.Q, Z @ pc.Q
        a, b = (np.fft.rfft(q * window, axis=0) for q in (X, Z))
        auto, cross = auto + abs(a) ** 2, cross + (a * b.conj()).real
        mean = mean + (X * Z).mean(0) / np.sqrt((X**2).mean(0) * (Z**2).mean(0)) / 6
    return auto, cross, mean


def rules(pool):
    print('A. Exact rules for equal energy sharing, simulation (48 starts), waves with kappa >= 0.1 pi')
    w = 2 * np.pi * np.fft.rfftfreq(ROWS, pc.STEP * pc.EVERY)
    dw = w[1]
    r = list(pool.map(positions, [(*c, seed) for c in pc.CASES for seed in range(8)]))
    for i, (eps, s) in enumerate(pc.CASES):
        auto, cross = (sum(q[a] for q in r[8 * i : 8 * i + 8]) for a in (0, 1))
        mean = np.mean([q[2] for q in r[8 * i : 8 * i + 8]], axis=0)[5:]
        P, below, above, low, high, share = auto * w[:, None] ** 2, [], [], [], [], []
        for j in range(5, N):
            line, (a, b) = O[j] / np.sqrt(1 + eps), branches(O[j], eps, s)
            below.append(cross[w < line, j].sum())
            above.append(cross[w > line, j].sum())
            energy = lambda f: np.interp(f, w + dw / 2, np.cumsum(P[:, j]) / P[:, j].sum())
            low.append(energy(a))
            high.append(energy(b))
            share.append((1 / O[j] ** 2 - 1 / b**2) / (1 / a**2 - 1 / b**2))
        low, high, share, below, above = map(np.array, (low, high, share, below, above))
        print(
            f'   eps={eps:g} s={s:g}: correlation of x and z {mean.mean():+.3f} (spread {mean.std():.3f}); its part below the line is '
            f'negative for {np.sum(below < 0)} of 45 waves, above positive for {np.sum(above > 0)}, -below / above: median '
            f'{np.median(-below / above):.2f} | container energy below omega_- <= share <= below omega_+: '
            f'{np.sum((low <= share) & (share <= high))} of {len(share)}, smallest margins {np.min(share - low):.4f}, {np.min(high - share):.4f}'
        )


def random_case(rng):
    return 10 ** rng.uniform(-2, 1), 10 ** rng.uniform(-1.5, 0.7), rng.uniform(0.05, 2)


def kinetic_job(seed):
    rng, count = np.random.default_rng(seed), [Counter(), Counter()]
    for _ in range(500):
        eps, s, bare = random_case(rng)
        near = 1 + np.linspace(-0.05, 0.05, 1001)
        w = np.unique(np.r_[np.geomspace(1e-3, 40, 6000), bare / np.sqrt(1 + eps) * near, bare * near])
        P = pc.container_spectrum(w, bare, eps, s)
        for c, S in zip(count, (P, P / pc.exact_ratio(w, bare, eps))):
            c[len(find_peaks(np.r_[-200, 10 * np.log10(np.maximum(S / S.max(), 1e-14)), -200], prominence=1e-3)[0])] += 1
    return count


def modes(pool):
    print('B. Random cases')
    rng, still, growing = np.random.default_rng(1), 0, 0
    for _ in range(20000):
        eps, s, bare = 10 ** rng.uniform(-3, 2), 10 ** rng.uniform(-3, 2), rng.uniform(0.01, 2)
        rate = np.sqrt(8 / np.pi) * s
        c = [1, rate, 3 * s**2 + bare**2, rate * bare**2 / (1 + eps), 3 * s**2 * bare**2 / (1 + eps)]
        root = np.roots(c)
        still += (abs(root.imag) < 1e-9 * abs(root)).any()
        growing += (root.real > 1e-9 * abs(root)).any()
    print(f'   dashpot form, 20000 cases: {still} with a mode that does not oscillate, {growing} with a growing mode')
    r = list(pool.map(kinetic_job, range(4)))
    for i, name in enumerate(('container', 'relative')):
        print(f'   kinetic form, 2000 cases, {name} motion: number of peaks {dict(sum((q[i] for q in r), Counter()))}')


def details():
    print('C. Details')
    w = np.linspace(0.02, 6, 6000)
    for eps in (0.3, 1.0):
        s, k = 0.52, np.linspace(0.1, 0.9, 321)
        top = np.array([w[np.argmax(pc.container_spectrum(w, 2 * np.sin(q * np.pi / 2), eps, s))] for q in k])
        upper = top > 2 * np.sin(k * np.pi / 2) / np.sqrt(1 + eps)
        print(
            f'   container peak, eps={eps:g}, s={s}: moves to the upper branch at kappa/pi = {k[np.argmax(upper)]:.2f} '
            f'({np.sum(np.diff(upper.astype(int)) != 0)} change); equal frequencies at {2 / np.pi * np.arcsin(np.sqrt(3) * s / 2):.2f}'
        )
    for bare in 2 * np.sin(np.pi * np.array([0.4, 0.5, 0.6]) / 2):
        p, line = [], bare / np.sqrt(1.5)
        for s in (0.5 * 0.85, 0.5 * 1.15):
            R = pc.container_spectrum(w, bare, 0.5, s) / pc.exact_ratio(w, bare, 0.5)
            p.append([w[w < line][R[w < line].argmax()], w[w > line][R[w > line].argmax()]])
        n = np.log(np.array(p[1]) / p[0]) / (2 * np.log(1.15 / 0.85))
        print(f'   indices with the kinetic form, eps=s=0.5, Omega={bare:.2f}: {n.round(2)}, sum {n.sum():.2f}')
    for s in (0.15, 0.52, 1.2, 1.5, 3.0):
        a = branches(2.0, 0.3, s)[0]
        print(
            f'   shortest wave, eps=0.3, s={s}: lower branch at {a:.3f}, {a / (2 / np.sqrt(1.3)):.2f} of the locked-mass line; '
            f'gap up to sqrt(3) s: {3**0.5 - a / s:.2f} s'
        )


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as workers:
        rules(workers)
        modes(workers)
    details()
