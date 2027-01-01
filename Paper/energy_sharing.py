"""
energy_sharing.py
-----------------
Why is the energy shared equally (Appendix D, Fig. D2), and how often does a mass strike (Section 4.4, Fig. 9(a))?
(about 1 minute on 4 cores)

Part 1: every second wave starts with 1.8 times, the others with 0.2 times the energy of equal sharing. The
        difference should fall as exp(-Lambda t), with the rate Lambda of equation (B3). Nothing is fitted.
Part 2: all internal masses start with the same speed; the kurtosis of the relative speed shows how fast the
        distribution becomes Gaussian (1 at the start, 3 for a Gaussian).
Part 3: number of impacts and time between impacts for 64 starts from the distribution of Section 2.2.

    python Paper/energy_sharing.py
"""

import os
from multiprocessing import Pool

import numpy as np

from free_flights import flights
from style import DATA

N, WAVES = 50, np.arange(1, 50)
BARE = 2 * np.sin(np.pi * WAVES / 2 / N)
MODES = np.sqrt(2 / N) * np.cos(np.pi * np.outer(WAVES, np.arange(N) + 0.5) / N)
SIGN = np.where(WAVES % 2 == 0, 1, -1)
GROUPS = [(1, 6), (7, 12), (13, 18), (19, 24), (25, 32), (33, 40), (41, 49)]
TOTAL, EVERY, BIN = 240, 0.6, 10


def force(x):
    d, f = np.diff(x, axis=1), np.zeros_like(x)
    f[:, :-1] += d
    f[:, 1:] -= d
    return f


def start(rng, starts, eps, s, level=1.0):
    """Waves with the energy level * T, Gaussian masses, every position between the walls equally likely."""
    T = eps * s**2 / (1 + eps)
    q = np.sqrt(level * T)
    x = (rng.normal(size=(starts, N - 1)) * q / BARE) @ MODES
    vx = (rng.normal(size=(starts, N - 1)) * q) @ MODES
    return x, rng.uniform(-1, 1, (starts, N)), vx, rng.normal(0, np.sqrt(T / eps), (starts, N))


def step(x, y, vx, vy, eps, dt):
    """Kick, free flight with exact reflections, kick. Returns also the state needed for the impact times."""
    vx = vx + dt / 2 * force(x)
    u, v, z = (vx + eps * vy) / (1 + eps), vx - vy, x - y
    c = (x + eps * y) / (1 + eps) + u * dt
    free = z + v * dt
    m = np.floor((free + 1) / 2)
    sign = np.where(m % 2 != 0, -1, 1)
    zn, vn = sign * (free - 2 * m), sign * v
    x, vx, vy = c + eps * zn / (1 + eps), u + eps * vn / (1 + eps), u - vn / (1 + eps)
    return x, x - zn, vx + dt / 2 * force(x), vy, z, v, m


def waves(job):
    """Energy of every wave, in units of T, in bins of BIN * EVERY."""
    eps, s, seed, dt = *job, 0.02
    rng = np.random.default_rng([seed, int(1000 * eps), int(100 * s)])
    x, z, vx, vy = start(rng, 72, eps, s, np.where(SIGN > 0, 1.8, 0.2))
    y, every, T = x - z, round(EVERY / dt), eps * s**2 / (1 + eps)
    E = np.zeros((round(TOTAL / EVERY / BIN), N - 1))
    for i in range(round(TOTAL / dt)):
        if i % every == 0:
            E[i // every // BIN] += (0.5 * (vx @ MODES.T) ** 2 + 0.5 * (BARE * (x @ MODES.T)) ** 2).mean(0) / T / BIN
        x, y, vx, vy, *_ = step(x, y, vx, vy, eps, dt)
    return E


def rate(eps, s):
    """Lambda of equation (B3) at the real solution of the dispersion relation."""
    w = BARE / np.sqrt(1 + eps)
    for _ in range(300):
        w = 0.7 * w + 0.3 * BARE / np.sqrt(np.maximum(1 + eps + eps * BARE**2 * flights(w, s).real, 0.2))
    return eps / (1 + eps) * BARE**2 * w * flights(w, s).imag


def speeds(job):
    """Kurtosis of the relative speed if all masses start with the same speed s."""
    eps, s = job
    rng = np.random.default_rng([5, int(1000 * eps)])
    x, z, vx, vy = start(rng, 72, eps, s)
    y, vy, out = x - z, vx - s * rng.choice([-1, 1], vx.shape), []
    for i in range(15000):
        x, y, vx, vy, *_ = step(x, y, vx, vy, eps, 0.02)
        if i % 20 == 0:
            v = vx - vy
            out.append(((v**4).mean(), (v**2).mean()))
    a = np.array(out).reshape(-1, 25, 2).mean(1)
    return a[:, 0] / a[:, 1] ** 2


def impacts(job):
    """Rate of the impacts over sigma / (sqrt(2 pi) D) and sorted times between impacts times sigma / D."""
    s, seed, eps = *job, 0.3
    rng = np.random.default_rng([seed, int(100 * s)])
    dt, starts = 0.01 if s < 1 else 0.005, 32
    x, z, vx, vy = start(rng, starts, eps, s)
    mean = (vx + eps * vy).mean(1, keepdims=True) / (1 + eps)
    vx, vy, y = vx - mean, vy - mean, x - z
    last, out, hits, s2, L = np.full((starts, N), np.nan), [], np.zeros(starts), np.zeros(starts), round(400 / s / dt)
    for i in range(L):
        x, y, vx, vy, z, v, m = step(x, y, vx, vy, eps, dt)
        a = np.nonzero(m)
        if len(a[0]):
            t = i * dt + (np.sign(v[a]) - z[a]) / v[a]
            out.append(np.c_[t, t - last[a]])
            last[a] = t + (np.abs(m[a]) - 1) * 2 / np.abs(v[a])
            np.add.at(hits, a[0], np.abs(m[a]))
        s2 += ((vx - vy) ** 2).mean(1)
    sigma, out = np.sqrt(s2 / L), np.concatenate(out)
    times = out[(out[:, 0] > 100 / s) & np.isfinite(out[:, 1]), 1]  # late ends: short and long times count alike
    return hits / (N * L * dt) / (sigma / np.sqrt(2 * np.pi)), times * sigma.mean()


def decay(t, y):
    """Rate of an exponential through the values above 0.12."""
    n = max(3, np.argmax(y < 0.12) if (y < 0.12).any() else len(y))
    return -np.polyfit(t[:n], np.log(np.maximum(y[:n], 0.02)), 1)[0]


if __name__ == '__main__':
    keep, t = {}, (np.arange(round(TOTAL / EVERY / BIN)) + 0.5) * EVERY * BIN
    cases = [(0.05, 0.15), (0.05, 0.52), (0.05, 1.2), (0.3, 0.52)]
    seeds = 3
    with Pool(4) as pool:
        runs = pool.map(waves, [(*c, k) for c in cases for k in range(seeds)], chunksize=1)
        kurt = pool.map(speeds, [(0.05, 0.52), (0.3, 0.52)], chunksize=1)
        hits = pool.map(impacts, [(s, k) for s in (0.15, 0.52, 1.5) for k in range(2)], chunksize=1)
    print('1. Energy difference of neighbouring waves: rate in the simulation and Lambda of equation (B3)')
    for i, (eps, s) in enumerate(cases):
        E, L = np.mean(runs[seeds * i : seeds * i + seeds], axis=0), rate(eps, s)
        print(f'  eps = {eps}, s = {s}')
        for k, (a, b) in enumerate(GROUPS):
            q = (WAVES >= a) & (WAVES <= b)
            y, th = (SIGN * (E - 1))[:, q].mean(1) / 0.8, np.exp(-np.outer(t, L[q])).mean(1)
            slow = th[-1] > 0.95
            r = (np.nan, np.nan) if slow else (decay(t, y), decay(t, th))
            keep[f'y{i}{k}'], keep[f'th{i}{k}'], keep[f'r{i}{k}'] = y, th, r
            print(f'    waves {a:2d}-{b:2d}: ' + ('too slow for the run' if slow else f'{r[0]:.4f}  {r[1]:.4f}  ratio {r[0] / r[1]:.2f}'))
    print('2. Kurtosis of the relative speed, all masses start with the same speed (s = 0.52)')
    tk = (np.arange(len(kurt[0])) + 0.5) * 10
    for eps, k in zip((0.05, 0.3), kurt):
        print(f'  eps = {eps}: ' + ', '.join(f'{k[j]:.2f} (t = {tk[j]:.0f})' for j in (0, 1, 2, 5, 10, 29)))
    print('3. Impacts, eps = 0.3, 64 starts: rate / equation (5), largest difference of the distributions from (6), median')
    for i, s in enumerate((0.15, 0.52, 1.5)):
        r, u = np.concatenate([h[0] for h in hits[2 * i : 2 * i + 2]]), np.sort(np.concatenate([h[1] for h in hits[2 * i : 2 * i + 2]]))
        gap = np.abs(np.arange(len(u)) / len(u) - np.exp(-2 / u**2))
        print(f'  s = {s}: {r.mean():.3f} +- {r.std() / 8:.3f}   {gap.max():.3f} at {u[gap.argmax()]:.2f}   {np.median(u):.3f} (theory 1.699)   {len(u)} flights')
        keep[f'hist{s}'] = np.histogram(u, np.linspace(0, 8, 81))[0] / len(u) / 0.1
    np.savez_compressed(os.path.join(DATA, 'energy_sharing.npz'), t=t, kurt=np.array(kurt), tk=tk, **keep)
