"""
peak_counts.py
--------------
How many peaks do the container motion and the relative motion show? (Sections 3.5 and 4.1, Table 4, Fig. 4.)

  A. theory      equation (10) with the kinetic form (8) for 3125 cases: five mass ratios, 25 speeds, 25 waves
  B. chain       theory against simulation for 49 waves, counted in the same way (Table 4); test of equation (4)
  C. starts      number of peaks with 48 to 192 random starts: are third maxima real?
  D. light mass  masses with one common speed against Gaussian speeds, eps = 0.001 and 0.3

Units k = m = D = 1, N = 50. Needs numba; about 1 minute on 4 cores.

    python Paper/peak_counts.py            # all parts
    python Paper/peak_counts.py chain      # one part: theory, chain, starts or light
"""

import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np
from scipy.signal import find_peaks
from scipy.signal.windows import blackmanharris
from scipy.special import wofz

from style import DATA
import branches as br

N = 50
O, Q = br.modes(N)
STEP, EVERY = 0.01, 10  # time step; output every 10 steps
CASES = [(e, s) for e in (0.3, 1.0) for s in (0.15, 0.52, 1.5)]
WINDOW = 4096


def store(name, **arrays):
    np.savez(os.path.join(DATA, name + '.npz'), **arrays)


def load(name):
    return np.load(os.path.join(DATA, name + '.npz'))


def smooth(S, width):
    """Running mean, applied twice."""
    for _ in range(2):
        S = np.convolve(S, np.ones(width) / width, 'same')
    return S


def decibel(S):
    return 10 * np.log10(np.maximum(S, 1e-300))


def peaks(S, w, width, low, high, floor, dip=2):
    """Peaks between two frequencies, at most `floor` dB below the highest and separated by a dip of `dip` dB."""
    q = decibel(smooth(S, width))
    inside = (w > low) & (w < high)
    q -= q[inside].max()
    return w[find_peaks(np.where(inside, q, -300), prominence=dip, height=-floor)[0]]


def table(counts):
    """Number of waves with one, two, and more peaks."""
    return [counts.count(1), counts.count(2), sum(c > 2 for c in counts)]


# =============================================================================
# Theory
# =============================================================================

ODD = np.arange(1, 120, 2)[:, None]


def kinetic(w, s):
    """G of equation (8)."""
    z = np.sqrt(2) * w / (ODD * np.pi * s)
    return (32 / np.pi**4 / ODD**4 * (1 + 1j * np.sqrt(np.pi) * z * wofz(z))).sum(0) / s**2


def container_spectrum(w, bare, eps, s):
    """Linear response with equal energy sharing (Section 3.4)."""
    return w * (1 / (bare**2 - (1 + eps) * w**2 / (1 - eps * w**2 * kinetic(w, s)))).imag


def exact_ratio(w, bare, eps):
    """Container spectrum divided by relative spectrum, from the exact relation (4)."""
    return (eps * w**2 / ((1 + eps) * w**2 - bare**2 + 1e-30)) ** 2


FINE = 8  # points per frequency step of the simulation
_k = np.abs(np.fft.fft(blackmanharris(WINDOW), WINDOW * FINE)) ** 2
KERNEL = np.r_[_k[-6 * FINE :], _k[: 6 * FINE + 1]]
KERNEL /= KERNEL.sum()


def blurred(w, bare, eps, s):
    """Both spectra of the theory, seen through the time window of the simulation."""
    n, dw = len(w), 2 * np.pi / (WINDOW * STEP * EVERY)
    g = np.arange(-8 * FINE, (n + 8) * FINE) * dw / FINE
    P = container_spectrum(np.maximum(abs(g), 1e-5), bare, eps, s)
    R = P * (((1 + eps) * g**2 - bare**2) / (eps * np.maximum(g**2, 1e-9))) ** 2
    return [np.convolve(S, KERNEL, 'same')[8 * FINE : (n + 8) * FINE : FINE] for S in (P, R)]


def theory_job(eps):
    container, relative = Counter(), Counter()
    for s in np.geomspace(0.05, 3, 25):
        for bare in np.linspace(0.06, 2, 25):
            near = 1 + np.linspace(-0.05, 0.05, 2001)
            w = np.unique(np.r_[np.geomspace(1e-3, 30, 9000), bare / np.sqrt(1 + eps) * near, bare * near])
            P = container_spectrum(w, bare, eps, s)
            for S, count in ((P, container), (P / exact_ratio(w, bare, eps), relative)):
                level = 10 * np.log10(np.maximum(np.r_[0, S, 0] / S.max(), 1e-12))
                count[len(find_peaks(level, prominence=0.5)[0])] += 1
    return container, relative


def theory(pool):
    print('A. Theory: number of cases with 1, 2, ... peaks')
    total = Counter()
    for eps, (container, relative) in zip((0.05, 0.1, 0.3, 1.0, 3.0), pool.map(theory_job, (0.05, 0.1, 0.3, 1.0, 3.0))):
        print(f'   eps={eps:g}: container {dict(sorted(container.items()))}, relative {dict(sorted(relative.items()))}')
        total += container
    print(f'   one container peak in {100 * total[1] / sum(total.values()):.0f} % of {sum(total.values())} cases')


# =============================================================================
# Simulation
# =============================================================================


def chain_job(args):
    """Spectra summed over 6 random starts, equal energy sharing."""
    eps, s, seed = args
    rng = np.random.default_rng([seed, int(1e3 * s), int(1e3 * eps)])
    T, window = br.energy_scale(eps, s), blackmanharris(WINDOW)[:, None]
    P = R = 0
    for _ in range(6):
        x = Q @ (rng.normal(size=N) * np.sqrt(T) * np.where(O > 1e-6, 1 / np.maximum(O, 1e-6), 0))
        z = rng.uniform(-1, 1, N)
        vx, vy = rng.normal(size=N) * np.sqrt(T), rng.normal(size=N) * np.sqrt(T / eps)
        out = br.run(x, vx, x - z, vy, eps, 0, 0.0, 0.0, STEP, EVERY, 2 * WINDOW)
        for i in (0, WINDOW // 2, WINDOW):
            P = P + np.abs(np.fft.rfft(out[i : i + WINDOW, 0] @ Q * window, axis=0)) ** 2
            R = R + np.abs(np.fft.rfft(out[i : i + WINDOW, 1] @ Q * window, axis=0)) ** 2
    return P, R


def chain(pool):
    print('B. Simulation (48 starts) and theory: waves with 1, 2, 3+ peaks (dip 2 dB, down to 30 dB below the top)')
    r = list(pool.map(chain_job, [(*c, seed) for c in CASES for seed in range(8)]))
    w = 2 * np.pi * np.fft.rfftfreq(WINDOW, EVERY * STEP)
    data = {}
    count = lambda S: len(peaks(S, w, 9, 0.05, 6, 30))
    for i, (eps, s) in enumerate(CASES):
        P, R = (sum(q[a] for q in r[8 * i : 8 * i + 8]) for a in (0, 1))
        data[f'P{eps}_{s}'], data[f'R{eps}_{s}'] = P, R
        th = [blurred(w, O[j], eps, s) for j in range(1, N)]
        n = [[count(P[:, j]) for j in range(1, N)], [count(q[0]) for q in th]]
        n += [[count(R[:, j]) for j in range(1, N)], [count(q[1]) for q in th]]
        print(
            f'   eps={eps:g} s={s:g}: container {table(n[0])}, theory {table(n[1])}, '
            f'same for {sum(a == b for a, b in zip(n[0], n[1]))} waves | relative {table(n[2])}, theory {table(n[3])}'
        )
        # equation (4), away from the locked-mass line, where the ratio is zero over zero
        ratio = exact_ratio(w[:, None], O, eps)
        band = (w > 0.05) & (w < 6)
        use = band[:, None] & (abs(w[:, None] - O / np.sqrt(1 + eps)) > 0.1) & (np.arange(N) > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            error = decibel(P / (R * ratio))
        weak = np.any([decibel(S) - decibel(S[band].max(0)) < -30 for S in (P, R)], axis=0)
        big = use & (abs(error) > 1)
        print(
            f'      equation (4): median difference {np.median(error[use]):+.3f} dB; above 1 dB at {100 * big.sum() / use.sum():.1f} % '
            f'of the points, {100 * (big & weak).sum() / max(big.sum(), 1):.0f} % of them 30 dB below a peak'
        )
    store('chain', w=w, O=O, **data)


def starts(pool):
    print('C. Relative motion, peaks within 20 dB of the highest: waves with 1, 2, 3+ peaks')
    count = lambda R, width, dip: table([len(peaks(R[:, j], br.W, width, 0.03, 8, 20, dip)) for j in range(1, N)])
    cases = [(e, s) for e in (0.3, 1.0) for s in (0.15, 0.3, 0.52, 1.0, 1.5)]
    few = list(pool.map(br.job, [(N, *c, 0, seed + 50, 6) for c in cases for seed in range(8)]))
    options = [(7, 2), (13, 2)]
    for i, (eps, s) in enumerate(cases):
        R = np.mean([q[1] for q in few[8 * i : 8 * i + 8]], axis=0)
        print(
            f'   eps={eps:g} s={s:g}, 48 starts:', *(f'smoothed over {w} points {count(R, w, d)}' for w, d in options)
        )
    cases = [(0.3, 1.0), (0.3, 1.5)]
    many = list(pool.map(br.job, [(N, *c, 0, seed + 500, 12) for c in cases for seed in range(16)]))
    for i, (eps, s) in enumerate(cases):
        for m in (4, 8, 16):
            R = np.mean([q[1] for q in many[16 * i : 16 * i + m]], axis=0)
            print(
                f'   eps={eps:g} s={s:g}, {12 * m} new starts:',
                *(f'smoothed over {w} points {count(R, w, d)}' for w, d in options),
            )


def light_job(args):
    """Relative spectrum of a chain at rest whose internal masses start with one common speed u or Gaussian speeds."""
    eps, u, common, seed, n = args
    rng = np.random.default_rng([7, seed, 0 if common else 1])
    rows = 1024
    window, S, spread = np.hanning(rows)[:, None], 0, 0
    for _ in range(n):
        z = rng.uniform(-1, 1, N)
        v = u * (rng.choice([-1.0, 1.0], N) if common else rng.normal(size=N))
        out = br.run(np.zeros(N), np.zeros(N), -z, -v, eps, 0, 0.0, 0.0, STEP, EVERY, rows)[:, 1]
        S = S + np.abs(np.fft.rfft((out @ Q) * window, axis=0)) ** 2
        speed = abs(out[:100])
        spread += speed.std() / speed.mean() / n
    return S, spread


def light(pool):
    print('D. Common start speed against Gaussian speeds (45 waves with kappa >= 0.1 pi)')
    w = 2 * np.pi * np.fft.rfftfreq(1024, EVERY * STEP)
    data = {'w': w}
    for eps, common, n in ((0.001, True, 64), (0.001, False, 192), (0.3, True, 64)):
        r = list(pool.map(light_job, [(eps, 0.6, common, seed, n) for seed in range(8)]))
        S = sum(q[0] for q in r)
        found = [peaks(S[:, j], w, 3, 0.1, 6, 20) for j in range(5, N)]
        three = [p for p in found if len(p) == 3]
        print(
            f'   eps={eps:g}, {"common" if common else "Gaussian"} speeds: waves with 1, 2, 3+ peaks {table([len(p) for p in found])}; '
            f'spread of the speeds up to t = 10: {np.mean([q[1] for q in r]):.2f} of the mean'
        )
        if three:
            print(
                '      median positions',
                np.round(np.median(three, 0), 2),
                'theory q pi w / 2',
                np.round(np.pi * 0.3 * np.array([1, 3, 5]), 2),
            )
        if eps == 0.001:
            data['S0' if common else 'S1'] = S
    store('light', **data)


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as workers:
        for part in sys.argv[1:] or ['theory', 'chain', 'starts', 'light']:
            globals()[part](workers)
            print(flush=True)
