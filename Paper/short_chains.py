"""
short_chains.py
---------------
Does the theory of the free flights still hold for very short chains (Section 6)? (about 15 s on 4 cores)
For N = 2 every start has the same energy, or container 1 is struck. The part of the spectrum that theory and
simulation share is printed for the wave kappa = pi/2, together with a chain of 50 containers for comparison.

    python Paper/short_chains.py
"""

from multiprocessing import Pool

import numpy as np

from free_flights import flights

DT, EVERY, SKIP, TOTAL, WINDOW = 0.01, 10, 400, 1700, 4000

# N, number of starts, kind of start, eps, s
CASES = [
    (50, 24, 'gauss', 0.3, 0.52),
    (10, 100, 'fixed', 0.3, 0.52),
    (4, 300, 'fixed', 0.3, 0.52),
    (2, 500, 'fixed', 0.3, 0.52),
    (2, 500, 'fixed', 0.3, 0.15),
    (2, 500, 'fixed', 0.3, 1.5),
    (2, 500, 'fixed', 1.0, 0.52),
    (2, 500, 'strike', 0.3, 0.52),
    (2, 500, 'strike', 1.0, 0.52),
]


def start(N, starts, kind, eps, s, rng):
    """Positions and velocities; D = omega0 = m = 1."""
    x, z = np.zeros((N, starts)), rng.uniform(-1, 1, (N, starts))
    vx, vy = np.zeros((N, starts)), np.zeros((N, starts))
    if kind == 'strike':
        vx[0] = s * np.sqrt(3 * N * eps / (1 + eps))  # equation (3)
        return x, x - z, vx, vy
    T = eps * s**2 / (1 + eps)
    vx = np.sqrt(T) * rng.normal(size=(N, starts))
    vy = np.sqrt(T / eps) * rng.normal(size=(N, starts))
    mean = (vx + eps * vy).sum(0) / (N * (1 + eps))
    vx, vy = vx - mean, vy - mean
    x[1:] = np.cumsum(np.sqrt(T) * rng.normal(size=(N - 1, starts)), axis=0)
    if kind == 'fixed':  # the same energy in every start
        E = 0.5 * ((vx**2 + eps * vy**2).sum(0) + (np.diff(x, axis=0) ** 2).sum(0))
        f = np.sqrt(T * (3 * N - 2) / 2 / E)
        x, vx, vy = f * x, f * vx, f * vy
    return x, x - z, vx, vy


def force(x):
    d, f = np.diff(x, axis=0), np.zeros_like(x)
    f[:-1] += d
    f[1:] -= d
    return f


def simulate(N, starts, kind, eps, s, wave):
    """Velocity Verlet; each step is split at the impact. Returns the measured s and the two wave velocities."""
    x, y, vx, vy = start(N, starts, kind, eps, s, np.random.default_rng(1))
    beta, f, qx, qz, s2 = eps / (1 + eps), force(x), [], [], []
    for i in range(int(TOTAL / DT)):
        vx += DT / 2 * f
        x += DT * vx
        y += DT * vy
        z = x - y
        hit = np.abs(z) > 1
        if hit.any():
            # Mirror the relative motion at the wall; the common motion of the pair does not change
            zn = 2 * np.sign(z[hit]) - z[hit]
            c = (x[hit] + eps * y[hit]) / (1 + eps)
            x[hit], y[hit] = c + beta * zn, c - zn / (1 + eps)
            u = vy[hit] - vx[hit]
            c = (vx[hit] + eps * vy[hit]) / (1 + eps)
            vx[hit], vy[hit] = c + beta * u, c - u / (1 + eps)
        f = force(x)
        vx += DT / 2 * f
        if i % EVERY == 0 and i * DT >= SKIP:
            qx.append(wave @ vx)
            qz.append(wave @ (vx - vy))
            s2.append(((vx - vy) ** 2).mean())
    return np.sqrt(np.mean(s2)), np.array(qx), np.array(qz)


def spectrum(q):
    window = np.hanning(WINDOW)[:, None]
    parts = range(0, len(q) - WINDOW + 1, WINDOW // 2)
    return sum((np.abs(np.fft.rfft(q[j : j + WINDOW] * window, axis=0)) ** 2).mean(1) for j in parts)


def shared(a, b):
    return np.minimum(a / a.sum(), b / b.sum()).sum()


def case(job):
    N, starts, kind, eps, s = job
    wave = np.cos(np.pi * (N // 2) * (np.arange(N) + 0.5) / N)
    wave /= np.sqrt((wave**2).sum())
    s, qx, qz = simulate(N, starts, kind, eps, s, wave)
    w = 2 * np.pi * np.fft.rfftfreq(WINDOW, DT * EVERY)
    keep = (w > 0.05) & (w < 6)
    w, bare2 = w[keep], 2.0  # Omega^2 at kappa = pi/2
    G = flights(w, s)
    Sx = w * (1 / (bare2 - (1 + eps) * w**2 / (1 - eps * w**2 * G))).imag
    Sz = Sx * (((1 + eps) * w**2 - bare2) / (eps * w**2)) ** 2
    return s, shared(spectrum(qz)[keep], Sz), shared(spectrum(qx)[keep], Sx)


if __name__ == '__main__':
    with Pool(4) as pool:
        print('  N  start    eps  measured s   shared part: relative motion, container motion')
        for job, (s, rel, con) in zip(CASES, pool.imap(case, CASES)):
            print(f'{job[0]:3d}  {job[2]:6s}  {job[3]:4.1f}  {s:9.3f}   {rel:.2f}  {con:.2f}', flush=True)
