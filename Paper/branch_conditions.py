"""
branch_conditions.py
--------------------
When does the dispersion curve show one branch, two branches, or more? (Sections 3.5 and 4.1, Fig. 4, Table 4)
Every condition of the theory is tested with simulations. Each part needs 10 to 60 s on 4 cores.

  A. quiet    amplitudes below the gap: no impact, one branch
  B. map      container motion: where is a second peak visible? Theory for all eps and Omega / s, simulation for 588 waves
  C. window   relative motion: how long must the record be to separate both peaks?
  D. spread   more than two peaks: how equal must the impact speeds be?
  E. heavy    the weak third peak of the theory for heavy and very slow masses: is it real?

Units k = m = D = 1, N = 50. Needs numba.

    python Paper/branch_conditions.py            # all parts
    python Paper/branch_conditions.py window     # one part
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import find_peaks
from scipy.signal.windows import blackmanharris, hann

import more_peaks as mp
import peak_counts as pc
from peak_counts import EVERY, STEP, N, O, Q, br

DIP = 2  # dB between two peaks


def equal_sharing(rng, eps, s):
    """Start with equal energy sharing (Section 2.2): x, vx, y, vy."""
    T = br.energy_scale(eps, s)
    x = Q @ (rng.normal(size=N) * np.sqrt(T) * np.where(O > 1e-6, 1 / np.maximum(O, 1e-6), 0))
    return x, rng.normal(size=N) * np.sqrt(T), x - rng.uniform(-1, 1, N), rng.normal(size=N) * np.sqrt(T / eps)


def second_peak(w, S, low=0.0, high=np.inf, floor=60):
    """Number of peaks, and depth of the dip and level (dB) of the second most distinct peak."""
    q, use = pc.decibel(S), (w > low) & (w < high)
    q = np.where(use, q - q[use].max(), -300)
    i, p = find_peaks(q, prominence=1e-3, height=-floor)
    if len(i) < 2:
        return len(i), 0.0, 0.0
    o = np.argsort(-p['prominences'])[:2]
    return len(i), p['prominences'][o[1]], q[i[o]].min()


# =============================================================================
# A. No impacts
# =============================================================================


def quiet_job(args):
    """Masses at rest in the middle; waves from 5 on start from x = 0 with the same energy and random signs."""
    level, seed = args
    rng = np.random.default_rng([31, seed])
    a = np.r_[np.zeros(5), 1 / O[5:]]
    a *= level / (np.abs(Q) @ a).max()  # level: upper bound of the displacement for any time
    x, vx, y, vy = np.zeros(N), Q @ (a * O * rng.choice([-1.0, 1.0], N)), np.zeros(N), np.zeros(N)
    first = br.run(x, vx, y, vy, 0.3, 0, 0.0, 0.0, STEP, EVERY, 6000)
    hits = np.count_nonzero(np.abs(np.diff(first[:, 0] - first[:, 1], axis=0)) > 1e-9) / (600 * N)
    out = br.run(x, vx, y, vy, 0.3, 0, 0.0, 0.0, STEP, EVERY, 8192)
    S = [sum(np.abs(np.fft.rfft((out[b : b + 4096, k] @ Q) * blackmanharris(4096)[:, None], axis=0)) ** 2 for b in (0, 2048, 4096)) for k in (0, 1)]
    return hits, (out[:, 1] ** 2).mean(), S


def quiet(pool):
    print('A. No impacts below the gap (eps = 0.3, 45 waves): peaks within 30 dB, t = 600 to 1420')
    w = 2 * np.pi * np.fft.rfftfreq(4096, STEP * EVERY)
    levels = (0.5, 0.99, 3.0)
    r = list(pool.map(quiet_job, [(v, seed) for v in levels for seed in range(48)]))
    for i, v in enumerate(levels):
        q = r[48 * i : 48 * i + 48]
        S = [sum(a[2][k] for a in q) for k in (0, 1)]
        n = [[len(pc.peaks(S[k][:, j], w, 3 if v < 1 else 9, 0.05, 6, 30)) for j in range(5, N)] for k in (0, 1)]
        shift = max(abs(w[S[1][:, j].argmax()] - O[j]) for j in range(5, N))
        print(f'   largest possible displacement {v} D: impacts per mass and time {np.mean([a[0] for a in q]):.4f}, '
              f's = {np.mean([a[1] for a in q]) ** 0.5:.3f}; waves with 1, 2, 3+ peaks: container {pc.table(n[0])}, '
              f'relative {pc.table(n[1])}; highest relative peak within {shift:.3f} of Omega')


# =============================================================================
# B. Visibility of the second peak in the container motion
# =============================================================================

MAP_EPS, MAP_S = (0.1, 0.3, 0.6, 1.0, 2.0, 5.0), (0.2, 0.6)


def container(eps, r):
    """Velocity spectrum of the container from equation (10); frequencies in units of s, r = Omega / s."""
    near = r * (1 + np.outer([-1, 1], np.geomspace(1e-6, 0.6, 3000)).ravel())
    w = np.unique(np.r_[np.geomspace(5e-3, 200, 6000), near, near / np.sqrt(1 + eps)])
    G = mp.TABLE(np.log(w)) / (1 + w**2)
    return w, w * (1 / (r * r - (1 + eps) * w**2 / (1 - eps * w**2 * G))).imag


def map_job(eps):
    return [second_peak(*container(eps, r), floor=150)[1:] for r in MAP_R]


MAP_R, MAP_E = np.geomspace(0.1, 12, 90), np.geomspace(0.03, 12, 60)


def count_map(pool):
    print('B. Container motion: a second peak is visible if the dip has at least 2 dB')
    depth, level = np.moveaxis(np.array(list(pool.map(map_job, MAP_E))), 2, 0)
    for eps in (0.1, 0.3, 1.0, 3.0):
        i = np.argmin(abs(np.log(MAP_E / eps)))
        see = depth[i] >= DIP
        print(f'   theory, eps = {MAP_E[i]:.2f}: visible for Omega/s < {MAP_R[see].max():.2f}, second peak there '
              f'{level[i][see].max():.0f} to {level[i][see].min():.0f} dB below the first')
    # smallest mass ratio with any dip while the two parts exchange their character
    near = (MAP_R > 1.5) & (MAP_R < 2.5)
    print(f'   theory, dip at 1.5 < Omega/s < 2.5: first for eps = {MAP_E[(depth[:, near] > 0).any(1)].min():.2f}, '
          f'2 dB for eps = {MAP_E[(depth[:, near] >= DIP).any(1)].min():.2f}; estimate 4/(3 pi - 4) = {4 / (3 * np.pi - 4):.2f}')
    cases = [(e, s) for e in MAP_EPS for s in MAP_S]
    r = list(pool.map(pc.chain_job, [(*c, seed + 100) for c in cases for seed in range(16)]))
    w, rows, both = 2 * np.pi * np.fft.rfftfreq(pc.WINDOW, EVERY * STEP), [], []
    for i, (eps, s) in enumerate(cases):
        P, R = (sum(q[a] for q in r[16 * i : 16 * i + 16]) for a in (0, 1))
        width = max(3, round(0.3 * s / w[1]))
        for j in range(1, N):
            t = pc.blurred(w, O[j], eps, s)
            a, b = (second_peak(w, pc.smooth(q, width), 0.03, 2.4 + 3 * s) for q in (P[:, j], t[0]))
            rows.append((eps, O[j] / s, a[1], a[2], b[1], b[2]))
            a, b = (second_peak(w, pc.smooth(q, 3), 0.03, 2.4 + 3 * s) for q in (R[:, j], t[1]))
            both.append((eps, O[j] / s, a[1], a[2], b[1], b[2]))
    rows, both = np.array(rows), np.array(both)
    for eps in MAP_EPS:
        q, z = rows[rows[:, 0] == eps], both[both[:, 0] == eps]
        sim, th = q[:, 2] >= DIP, q[:, 4] >= DIP
        print(f'   eps = {eps:g}: visible for {sim.sum()} of {len(q)} waves, theory {th.sum()}, same answer for {(sim == th).sum()}; '
              f'largest Omega/s {q[sim, 1].max():.2f}, theory {q[th, 1].max():.2f}; relative motion: two peaks for '
              f'{(z[:, 2] >= DIP).sum()}, theory {(z[:, 4] >= DIP).sum()}, median level of the weaker one {np.median(z[z[:, 2] >= DIP, 3]):.1f} dB')
    pc.store('branch_map', r=MAP_R, eps=MAP_E, depth=depth, level=level, sim=rows, relative=both)


# =============================================================================
# C. Resolution of the relative motion
# =============================================================================

ROWS, LENGTHS = 32768, (1024, 4096, 16384)


def window_job(args):
    eps, s, seed = args
    rng = np.random.default_rng([33, seed, int(100 * s), int(10 * eps)])
    S = [0] * len(LENGTHS)
    for _ in range(4):
        z = br.run(*equal_sharing(rng, eps, s), eps, 0, 0.0, 0.0, STEP, EVERY, ROWS)[:, 1] @ Q
        for i, n in enumerate(LENGTHS):
            for b in range(0, ROWS - n + 1, n // 2):
                S[i] = S[i] + np.abs(np.fft.rfft(z[b : b + n] * blackmanharris(n)[:, None], axis=0)) ** 2
    return S


def window(pool):
    print('C. Relative motion: shortest resolved wave; distance of the sharp peak from the line, eps w_L^3 / (6 s^2),')
    print('   in units of the frequency step 2 pi / T_w')
    cases, rows = [(0.3, 0.3), (0.3, 0.6), (1.0, 0.3), (1.0, 0.6)], []
    r = list(pool.map(window_job, [(*c, seed) for c in cases for seed in range(8)]))
    for i, (eps, s) in enumerate(cases):
        for k, n in enumerate(LENGTHS):
            S, w = sum(q[k] for q in r[8 * i : 8 * i + 8]), 2 * np.pi * np.fft.rfftfreq(n, STEP * EVERY)
            line, seen = O[1:] / np.sqrt(1 + eps), []
            for j in range(1, N):
                q, l = pc.decibel(S[:, j]), line[j - 1]
                dip = q[abs(w - l) < 1.01 * w[1]].min()
                seen.append(min(q[(w < l) & (w > l / 2)].max(initial=-300), q[w > l].max()) - dip >= DIP)
            first = next(j for j in range(N - 1) if all(seen[j:]))
            x = eps * line**3 / (6 * s**2) / w[1]
            rows.append((eps, s, n * STEP * EVERY, first + 1, x[first]))
            print(f'   eps = {eps:g}, s = {s:g}, T_w = {n * STEP * EVERY:.0f}: two peaks from kappa = {(first + 1) / N:.2f} pi on, '
                  f'{sum(seen)} of 49 waves; distance there {x[first]:.2f} steps')
    pc.store('branch_window', rows=np.array(rows))


# =============================================================================
# D. Spread of the speeds
# =============================================================================

SPEED, SPREAD = 1.5, (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, np.inf)  # rms speed; standard deviation / mean


def mean_speed(rho):
    return SPEED / np.sqrt(1 + rho**2) if np.isfinite(rho) else 0.0


def spread_job(args):
    i, seed = args
    rng, S, m4, hits = np.random.default_rng([34, i, seed]), 0, 0, 200
    w0 = mean_speed(SPREAD[i])
    for _ in range(hits):
        v = rng.choice([-1.0, 1.0], N) * (w0 + np.sqrt(SPEED**2 - w0**2) * rng.normal(size=N))
        out = br.run(np.zeros(N), np.zeros(N), rng.uniform(-1, 1, N), v, 1e-4, 0, 0.0, 0.0, STEP, EVERY, 1024)[:, 1]
        S = S + (np.abs(np.fft.rfft((out @ Q)[:, 5:] * hann(1024)[:, None], axis=0)) ** 2).sum(1)
        m4 += (out**4).mean() / (out**2).mean() ** 2 / hits
    return S, m4


def flights_spectrum(w, rho, blur=0.045):
    """Light masses: sum over the odd multiples j of w_j^2 p(w_j) / j^3 with w_j = 2 w / (j pi)."""
    f, w0 = np.arange(0, 16, 0.002), mean_speed(rho)
    d = max(np.sqrt(SPEED**2 - w0**2), 2e-3)
    S = 0
    for j in range(1, 80, 2):
        u = 2 * f / (j * np.pi)
        S = S + u**2 * (np.exp(-((u - w0) ** 2) / 2 / d**2) + np.exp(-((u + w0) ** 2) / 2 / d**2)) / j**3
    g = np.exp(-((np.arange(-200, 201) * 0.002) ** 2) / 2 / blur**2)
    return np.interp(w, f, np.convolve(S, g / g.sum(), 'same'))


def third(w, S, rho):
    """Dip (dB) in front of the peak near three times the bouncing frequency; 0 if there is no such peak."""
    q, use = pc.decibel(pc.smooth(S, 5)), (w > 1) & (w < 4 * SPEED * np.pi / 2)
    i, p = find_peaks(np.where(use, q, -300), prominence=1e-3)
    far = w[i] > 2 * SPEED * np.pi / 2
    return p['prominences'][far].max(initial=0)


def spread(pool):
    print('D. Extra peak at three times the bouncing frequency, eps = 0.0001, rms speed 1.5: dip in front of it')
    w, parts = 2 * np.pi * np.fft.rfftfreq(1024, STEP * EVERY), 4
    r = list(pool.map(spread_job, [(i, seed) for i in range(len(SPREAD)) for seed in range(parts)]))
    rows, spectra = [], {}
    for i, rho in enumerate(SPREAD):
        S, m4 = (sum(q[a] for q in r[parts * i : parts * (i + 1)]) for a in (0, 1))
        rows.append((rho, m4 / parts, third(w, S, rho), third(w, flights_spectrum(w, rho), rho)))
        spectra[f'S{i}'], spectra[f'T{i}'] = S, flights_spectrum(w, rho)
        print('   spread / mean = {:.1f}: kurtosis {:.2f}, dip {:.2f} dB, theory {:.2f} dB'.format(*rows[-1]))
    fine = np.linspace(0.05, 3, 591)
    dips = np.array([third(w, flights_spectrum(w, q), q) for q in fine])
    kurt = 3 - 2 / (1 + fine**2) ** 2
    last = np.flatnonzero(dips >= DIP).max()
    print(f'   theory: 2 dB for spread / mean < {fine[last]:.2f}, kurtosis < {kurt[last]:.2f}')
    pc.store('branch_spread', w=w, rows=np.array(rows), kurt=kurt, dips=dips, **spectra)


# =============================================================================
# E. Heavy and very slow masses
# =============================================================================

SLOW, LONG = 0.01, 16384


def heavy_job(args):
    eps, seed = args
    rng, S = np.random.default_rng([35, seed, int(eps)]), 0
    for _ in range(4):
        z = br.run(*equal_sharing(rng, eps, SLOW), eps, 0, 0.0, 0.0, 0.05, 20, 2 * LONG)[:, 1] @ Q
        for b in (0, LONG // 2, LONG):
            S = S + np.abs(np.fft.rfft(z[b : b + LONG] * blackmanharris(LONG)[:, None], axis=0)[:400]) ** 2
    return S


def heavy(pool):
    print('E. Broad branch for heavy and very slow masses, s = 0.01: is there a peak near 7 s?')
    cases, parts, data = (10, 100), 12, {}
    r = list(pool.map(heavy_job, [(e, seed) for e in cases for seed in range(parts)]))
    u = 2 * np.pi * np.arange(400) / LONG / SLOW
    use = (u > 0.1) & (u < 12)
    for i, eps in enumerate(cases):
        line = O / np.sqrt(1 + eps) / SLOW
        waves = np.flatnonzero((line > 15) & (line > 1.2 * u.max() if eps < 50 else line > 15))
        S = sum(r[parts * i : parts * (i + 1)])[:, waves]
        sim = pc.smooth((S / S[use].sum(0)).mean(1), 9)
        rise = [mp.peaks(eps, l) for l in line[waves]]
        rise = [(p, q) for p, q in rise if len(p) > 2]
        S = [np.exp(np.interp(u, *mp.spectrum(eps, l))) for l in line[waves]]
        theory = np.mean([q / q[use].sum() for q in S], 0)
        at = [np.interp(a, u, pc.decibel(sim)) for a in (5, 6, 7, 8)]
        where = f'{np.median([p[1] for p, _ in rise]):.1f} s, at most {100 * max(q for _, q in rise):.2f} % high' if rise else 'none'
        print(f'   eps = {eps}: theory has a third peak for {len(rise)} of {len(waves)} waves, {where}')
        print('      simulation at 5, 6, 7 and 8 s relative to the value at 5 s (dB):', np.round(np.array(at) - at[0], 2),
              f'; peaks with at least 0.05 dB between 4 and 10 s: '
              f'{len(find_peaks(np.where((u > 4) & (u < 10), pc.decibel(sim), -300), prominence=(0.05, 250))[0])}')
        q = [np.interp(a, u, pc.decibel(theory)) - np.interp(a, u, pc.decibel(sim)) for a in (1, 7)]
        print(f'      theory minus simulation: {q[0]:+.1f} dB at 1 s, {q[1]:+.1f} dB at 7 s')
        data[f'sim{eps}'], data[f'theory{eps}'] = sim, theory
    pc.store('branch_heavy', u=u, **data)


if __name__ == '__main__':
    parts = {'quiet': quiet, 'map': count_map, 'window': window, 'spread': spread, 'heavy': heavy}
    with ProcessPoolExecutor(4) as workers:
        for name in sys.argv[1:] or parts:
            parts[name](workers)
            print(flush=True)
