"""
container_springs.py
--------------------
Is the average spring the same in every container? (Section 5.2, Fig. 14.) No spring is used in the simulations of
parts A and B: every impact is resolved, and the stiffness of a container is read from its own motion as
m_r <zdot^2> / <z^2> over a time window.

  A. equal      chains with equal energy sharing: spread of the 50 stiffnesses against the length of the window
  B. strike     strike on container 1: stiffness of container 1 and of the others against time
  C. replaced   the impacts replaced by linear springs, all equal or as measured in each container during a window
                and then kept: position and width of the branches against the real impacts. The kinetic form (8),
                which uses free flights between the walls and no spring, is compared in the same way.
  D. overlap    common part of the whole spectrum with the real impacts, for the kinetic form and for the equal springs

Units k = m = D = 1, N = 50, eps = 0.3. Parts C and D need the spectra of peak_counts.py.

    python Paper/container_springs.py      # about 30 seconds on 4 cores
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import peak_counts as pk
from peak_counts import N, O, Q, br

EPS = 0.3
MR = EPS / (1 + EPS)
SPEEDS = (0.15, 0.52, 1.5)
STRIKES = (1.5, 3.5)
RUNS = 8
BLOCK = 100  # samples per block; one block lasts 10 time units
BLOCKS, BLOCKS_STRIKE = 1000, 300
WINDOWS = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])  # in blocks


def record(x, vx, y, vy, blocks):
    """Mean of z^2 and of zdot^2 for every block and container."""
    z2, w2 = np.zeros((blocks, N)), np.zeros((blocks, N))
    for b in range(blocks):
        for _ in range(BLOCK):
            z2[b] += (x - y) ** 2 / BLOCK
            w2[b] += (vx - vy) ** 2 / BLOCK
            br.run(x, vx, y, vy, EPS, 0, 0.0, 0.0, pk.STEP, pk.EVERY, 1)
    return z2, w2


def equal(job):
    """Chain that starts with equal energy sharing."""
    s, seed = job
    rng = np.random.default_rng([21, seed, int(100 * s), int(100 * EPS)])
    T = br.energy_scale(EPS, s)
    x = Q @ (rng.normal(size=N) * np.sqrt(T) * np.where(O > 1e-6, 1 / np.maximum(O, 1e-6), 0))
    y = x - rng.uniform(-1, 1, N)
    vx, vy = rng.normal(size=N) * np.sqrt(T), rng.normal(size=N) * np.sqrt(T / EPS)
    return record(x, vx, y, vy, BLOCKS)


def strike(job):
    """Chain at rest whose first container is struck."""
    v0, seed = job
    rng = np.random.default_rng([22, seed, int(10 * v0)])
    x, vx, vy = np.zeros(N), np.zeros(N), np.zeros(N)
    vx[0] = v0
    y = x - rng.uniform(-1, 1, N)
    return record(x, vx, y, vy, BLOCKS_STRIKE)


def ratio(z2, w2, size):
    """Stiffness of each container over windows of `size` blocks, divided by the average stiffness of equation (11)."""
    n = z2.shape[1] // size
    z2, w2 = (q[:, : n * size].reshape(len(q), n, size, N).mean(2) for q in (z2, w2))
    return w2 / z2 / (3 * w2.mean((1, 2), keepdims=True))


def lines(k, w, eps=EPS):
    """Velocity spectra of x and z for a chain with the linear springs k and equal energy sharing."""
    L = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    L[0, 0] = L[-1, -1] = 1
    K = np.block([[L + np.diag(k), -np.diag(k)], [-np.diag(k), np.diag(k)]])
    m = np.r_[np.ones(N), np.full(N, eps)] ** -0.5
    lam, V = np.linalg.eigh(K * m[:, None] * m)
    V = V * m[:, None]
    X, Z = (Q.T @ V[:N]) ** 2, (Q.T @ (V[:N] - V[N:])) ** 2
    i = np.clip(np.rint(np.sqrt(np.maximum(lam, 0)) / w[1]).astype(int), 0, len(w) - 1)
    P, R = np.zeros((len(w), N)), np.zeros((len(w), N))
    np.add.at(P, i, X.T)
    np.add.at(R, i, Z.T)
    return P, R


def replaced(job):
    """Mean spectra for the springs of one run, measured over windows of `size` blocks and then kept."""
    z2, w2, size, w = job
    n = len(z2) // size
    z2, w2 = (q[: n * size].reshape(n, size, N).mean(1) for q in (z2, w2))
    use = range(0, n, max(1, n // 80))
    r = [lines(MR * w2[q] / z2[q], w) for q in use]
    return sum(q[0] for q in r), sum(q[1] for q in r)


def branches(R, w, line):
    """Highest points of the relative motion below and above the locked-mass line."""
    S = pk.smooth(R, 9)
    lo, hi = (w > 0.03) & (w < 0.985 * line), (w > 1.015 * line) & (w < 8)
    return w[lo][S[lo].argmax()], w[hi][S[hi].argmax()]


def flights(w, s, eps=EPS):
    """Relative motion from the kinetic form (8)."""
    return np.array([pk.blurred(w, max(q, 1e-3), eps, s)[1] for q in O]).T


def overlap(a, b):
    """Common part of two spectra with equal energy: 1 if they are the same, 0 if they have nothing in common."""
    a, b = pk.smooth(a, 9), pk.smooth(b, 9)
    return np.minimum(a / a.sum(), b / b.sum()).sum()


def half(R, w, side):
    """Width of the band that holds the middle half of the energy on one side of the line."""
    c = np.cumsum(np.where(side, R, 0))
    a, b = np.interp((0.25, 0.75), c / c[-1], w)
    return b - a


def main():
    keep = {'windows': 10 * WINDOWS}
    with ProcessPoolExecutor(4) as pool:
        r = list(pool.map(equal, [(s, q) for s in SPEEDS for q in range(RUNS)]))
        h = list(pool.map(strike, [(v, q) for v in STRIKES for q in range(RUNS)]))
        chain = dict(pk.load('chain'))
        w = chain['w']
        print(f'A. Stiffness of single containers / equation (11), eps={EPS}, {RUNS} runs: range of the middle two thirds')
        for i, s in enumerate(SPEEDS):
            z2, w2 = (np.array([q[j] for q in r[RUNS * i : RUNS * (i + 1)]]) for j in (0, 1))
            band = np.array([np.percentile(ratio(z2, w2, size), (16, 50, 84)) for size in WINDOWS])
            keep[f'band{s}'], keep[f'short{s}'], keep[f'long{s}'] = band, ratio(z2, w2, 1)[2, 400], ratio(z2, w2, BLOCKS)[2, 0]
            for size, q in zip(WINDOWS, band):
                hits = 10 * size * s / np.sqrt(2 * np.pi)
                print(f'   s={s}, window {10 * size:5d} ({hits:6.1f} impacts): {q[0]:.2f} to {q[2]:.2f}, median {q[1]:.2f}')
            k = w2.mean((0, 1)) / z2.mean((0, 1)) / (3 * w2.mean())
            print(f'   s={s}, all runs together: ends {k[0]:.2f} and {k[-1]:.2f}, middle {k[5:45].mean():.2f}, spread {k.std():.3f}')
        print('B. After a strike on container 1: stiffness / equation (11) with the speed of equation (3)')
        edges = np.array([0, 3, 5, 10, 20, 30, 60, 100, 200, 300])
        keep['time'] = 5 * (edges[1:] + edges[:-1])
        for i, v in enumerate(STRIKES):
            z2, w2 = (np.array([q[j] for q in h[RUNS * i : RUNS * (i + 1)]]) for j in (0, 1))
            level = v * v / N / MR
            k = np.array([w2[:, a:b].mean((0, 1)) / z2[:, a:b].mean((0, 1)) / level for a, b in zip(edges[:-1], edges[1:])])
            keep[f'strike{v}'] = np.array([k[:, 0], k[:, 10:].mean(1)])
            for a, b, q in zip(edges[:-1], edges[1:], k):
                print(f'   v0={v}, t={10 * a}-{10 * b}: container 1 {q[0]:.2f}, 2 {q[1]:.2f}, 3-10 {q[2:10].mean():.2f}, 11-50 {q[10:].mean():.2f}')
        print('C. Impacts replaced: median difference of the peaks from the real impacts, kappa >= 0.2 pi,')
        print('   and width of the band with the middle half of the energy of the broad branch')
        waves = range(10, N)
        for i, s in enumerate(SPEEDS):
            real = chain[f'R{EPS}_{s}']
            sets = {'real impacts': real, 'one spring for all': lines(np.full(N, 3 * MR * s**2), w)[1]}
            for size in (1, 3, 10):
                R = list(pool.map(replaced, [(*r[RUNS * i + q], size, w) for q in range(RUNS)]))
                sets[f'own springs, window {10 * size}'] = sum(q[1] for q in R)
            sets['free flights, no spring'] = flights(w, s)
            for name, R in sets.items():
                sharp, broad, width = [], [], []
                for j in waves:
                    line = O[j] / np.sqrt(1 + EPS)
                    a, b = np.array(branches(real[:, j], w, line)), np.array(branches(R[:, j], w, line))
                    up = int(O[j] < np.sqrt(3) * s)  # the broad branch is the upper one
                    d = 100 * abs(b / a - 1)
                    sharp.append(d[1 - up])
                    broad.append(d[up])
                    side = ((w > line) if up else (w < line)) & (w > 0.02) & (w < 8)
                    width.append(half(R[:, j], w, side) / s)
                print(f'   s={s}, {name:24s}: sharp {np.median(sharp):4.1f} %, broad {np.median(broad):4.1f} %, width {np.median(width):.2f} s')
            if s == 0.52:
                keep['w'] = w
                for name, key in (('real impacts', 'real'), ('one spring for all', 'same'), ('own springs, window 10', 'own'), ('free flights, no spring', 'flights')):
                    keep[key] = sets[name]
    print('D. Common part of the spectrum of the relative motion with the real impacts, kappa >= 0.2 pi: median (smallest)')
    for eps, s in pk.CASES:
        real = chain[f'R{eps}_{s}']
        same = lines(np.full(N, 3 * eps / (1 + eps) * s**2), w, eps)[1]
        q = [[overlap(real[:, j], R[:, j]) for j in waves] for R in (flights(w, s, eps), same)]
        print(
            f'   eps={eps:g}, s={s}: free flights, no spring {np.median(q[0]):.2f} ({min(q[0]):.2f}), '
            f'one spring for all {np.median(q[1]):.2f} ({min(q[1]):.2f})'
        )
    pk.store('container_springs', **keep)


if __name__ == '__main__':
    main()
