"""
chain_ends.py
-------------
Do the results depend on the ends of the chain or on the place of the strike (Section 4.2, Table 7)?
(about 3 minutes on 4 cores)

Chains of 50 containers with free ends, one fixed end, two fixed ends, or closed to a ring. The motion starts
either from the distribution of Section 2.2 or from a strike on container 1 or 26. For every wave with
Omega > 0.2 the spectrum of the main theory is compared with the simulation, using the measured s.

    python Paper/chain_ends.py
"""

import os
from multiprocessing import Pool

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

from free_flights import flights
from short_chains import shared, spectrum

N, STARTS, DT, EVERY, TIME = 50, 48, 0.01, 10, 1300
ENDS = ('free-free', 'free-fixed', 'fixed-fixed', 'ring')

# ends, start, eps, s, time before the measurement
CASES = [(ends, 'random', eps, s, 400) for eps, s in ((0.3, 0.15), (0.3, 0.52), (0.3, 1.5), (1.0, 1.5)) for ends in ENDS]
CASES += [
    (ends, place, 0.3, s, wait)
    for s, wait in ((0.15, 400), (0.15, 6000), (0.3, 400), (0.3, 6000))
    for ends in ENDS
    for place in ('container 1', 'container 26')
    if (ends, place) != ('ring', 'container 26')  # on a ring all places are equal
]


def stiffness(ends):
    K = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    if ends.startswith('free'):
        K[0, 0] = 1
    if ends.endswith('free'):
        K[-1, -1] = 1
    if ends == 'ring':
        K[0, -1] = K[-1, 0] = -1
    return K


def start(kind, eps, s, bare, modes, rng):
    z = rng.uniform(-1, 1, (N, STARTS))
    x, vx, vy = np.zeros((3, N, STARTS))
    if kind == 'random':
        T, moving = eps * s**2 / (1 + eps), bare > 1e-6
        x = modes[:, moving] @ (np.sqrt(T) * rng.normal(size=(moving.sum(), STARTS)) / bare[moving][:, None])
        vx = np.sqrt(T) * rng.normal(size=(N, STARTS))
        vy = np.sqrt(T / eps) * rng.normal(size=(N, STARTS))
        if not moving.all():  # no motion of the whole chain
            mean = (vx + eps * vy).sum(0) / (N * (1 + eps))
            vx, vy = vx - mean, vy - mean
    else:
        vx[int(kind.split()[1]) - 1] = s * np.sqrt(3 * N * eps / (1 + eps))  # equation (3)
    return x, x - z, vx, vy


def simulate(kind, eps, s, wait, K, bare, modes):
    """Velocity Verlet; each step is split at the impact."""
    x, y, vx, vy = start(kind, eps, s, bare, modes, np.random.default_rng(1))
    beta, f, qx, qz, s2 = eps / (1 + eps), -K @ x, [], [], []
    for i in range(int((wait + TIME) / DT)):
        vx += DT / 2 * f
        x += DT * vx
        y += DT * vy
        z = x - y
        hit = np.abs(z) > 1
        if hit.any():
            zn = 2 * np.sign(z[hit]) - z[hit]
            c = (x[hit] + eps * y[hit]) / (1 + eps)
            x[hit], y[hit] = c + beta * zn, c - zn / (1 + eps)
            u = vy[hit] - vx[hit]
            c = (vx[hit] + eps * vy[hit]) / (1 + eps)
            vx[hit], vy[hit] = c + beta * u, c - u / (1 + eps)
        f = -K @ x
        vx += DT / 2 * f
        if i % EVERY == 0 and i * DT >= wait:
            qx.append(modes.T @ vx)
            qz.append(modes.T @ (vx - vy))
            s2.append(((vx - vy) ** 2).mean())
    return np.sqrt(np.mean(s2)), np.array(qx), np.array(qz)


def case(job):
    ends, kind, eps, s, wait = job
    K = stiffness(ends)
    lam, modes = np.linalg.eigh(K)
    bare = np.sqrt(np.clip(lam, 0, None))
    s, qx, qz = simulate(kind, eps, s, wait, K, bare, modes)
    w = 2 * np.pi * np.fft.rfftfreq(4000, DT * EVERY)
    keep = (w > 0.03) & (w < 8)
    w = w[keep]
    G, result = flights(w, s), []
    for k in np.flatnonzero(bare > 0.2):
        O2 = bare[k] ** 2
        Sx = w * (1 / (O2 - (1 + eps) * w**2 / (1 - eps * w**2 * G))).imag
        Sz = Sx * (((1 + eps) * w**2 - O2) / (eps * w**2)) ** 2
        result.append([shared(spectrum(qz[:, k])[keep], Sz), shared(spectrum(qx[:, k])[keep], Sx)])
    # Energy of the container motion in long and short waves, relative to equal sharing with the measured s
    energy = (qx**2).mean((0, 2)) / (eps * s**2 / (1 + eps))
    long, short = (bare > 1e-6) & (bare < 0.5), bare > 1.5
    return s, np.median(result, 0), np.min(result, 0), energy[long].mean(), energy[short].mean()


if __name__ == '__main__':
    print('shared part of the spectra: median over the waves (smallest); energy of long / short waves: 1 = equal sharing')
    with Pool(4) as pool:
        for job, (s, mid, low, long, short) in zip(CASES, pool.imap(case, CASES)):
            print(
                f'{job[0]:11s} {job[1]:12s} eps={job[2]:g} s={job[3]:4.2f} after {job[4]:4d}: measured s {s:.3f}, '
                f'relative {mid[0]:.2f} ({low[0]:.2f}), container {mid[1]:.2f} ({low[1]:.2f}), '
                f'energy {long:.2f} / {short:.2f}',
                flush=True,
            )
