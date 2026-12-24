"""
strong_loss.py
--------------
Chain with strong energy loss at the impacts (restitution r = 0.98 to 0.5). Derived in THEORY.md, section 21.
Nothing is fitted.

  A. speed of the internal masses: equal energy sharing (THEORY.md, section 13) against the wave-by-wave theory
  B. energy of long and short waves
  C. one long wave alone: its amplitude falls along a straight line and stops
  D. both branches of the relative motion while the chain cools

Units k = m = D = 1, N = 50.
Run from the repository root (needs numba):
    python Case_Comparison/strong_loss.py
Output (Results_Case_Comparison/strong_loss/): one figure, printed tables
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import branches as br
import compare_cases as cc
import impact_dispersion as gas
import picked_curve as pc
import solve_cases as sc
import theory_equations as te
from compare_cases import plt

N, STEP = 50, 0.2                                                  # containers, output step
BARE, Q = br.modes(N)
BARE[0] = 0
EDGES = np.array([10, 40, 100, 250, 500, 1000, 2000, 3500, 5000])  # averaging windows, in output steps
GROUPS = {'long': (1, 6), 'middle': (6, 16), 'short': (16, 50)}    # waves by number of half wavelengths
RATIO = np.logspace(-4, 4, 4000)
UNIT = gas.response(RATIO + 0j, 1.0)
LONG = 0.26327                                                     # Im G = LONG w / s^3 for w -> 0
ORANGE, BLUE, GREEN = '#f47230', '#257de0', '#00b894'


# =============================================================================
# Theory
# =============================================================================

def equal_sharing(eps, r, s0, times):
    return s0 / (1 + times * (1 - r * r) * s0 / (3 * np.sqrt(2 * np.pi)))


def wave_by_wave(eps, r, s0, times):
    """Every wave loses energy at its own rate g = beta W^2 w Im G(w); the masses receive it and lose it at impacts."""
    b = eps / (1 + eps)
    T = b * s0**2
    e, s, E, t = np.full(N, T), s0, 1.5 * T, 0.0                   # wave energies, speed, energy per container
    out = []
    for stop in times:
        while t < stop:
            w = BARE.copy()
            for _ in range(3):                                     # h: share of the mass that stays behind
                u = np.maximum(w, 1e-9) / s
                G = (np.interp(u, RATIO, UNIT.real) + 1j * np.interp(u, RATIO, UNIT.imag)) / s**2
                h = np.minimum(np.abs(BARE**2 * G)**2, 1)
                w = BARE / np.sqrt(1 + eps * (1 - h))
            rate = b * BARE**2 * w * G.imag
            dt = min(0.05 / s, 0.02 * max(t, 1), stop - t + 1e-12)
            rest = (1 + r) / 2 * b * s * s
            e = rest + (e - rest) * np.exp(-rate * dt)
            E -= dt * (1 - r * r) * b * s**3 / np.sqrt(2 * np.pi)
            s = np.sqrt(max(2 * (E - (e * (1 - eps * h / 2)).mean()) / (b * (1 + eps * h.mean())), 1e-10))
            t += dt
        lag = eps * (1 - h)
        out.append((s, (e + lag * b * s * s) / (1 + lag)))
    return np.array([q[0] for q in out]), np.array([q[1] for q in out])


def straight_line(eps, r, w):
    """-d sqrt(E)/dt of one long wave, E = energy per container."""
    b = eps / (1 + eps)
    return 0.5 * w * w * np.sqrt((1 - r * r) * b * eps * LONG / np.sqrt(2 * np.pi))


# =============================================================================
# Simulation
# =============================================================================

def cooling(args):
    eps, r, s0, dt, seed = args
    rng, total = np.random.default_rng([seed, 31]), 0
    for _ in range(6):
        out = br.run(*te.start(rng, eps, s0), eps, 0, 0.0, 0.0, dt, int(round(STEP / dt)), EDGES[-1], r)
        q = np.c_[(out[:, 1]**2).mean(1), (out[:, 0] @ Q)**2]
        total = total + np.array([q[i:j].mean(0) for i, j in zip(EDGES[:-1], EDGES[1:])])
    return total / 6


def single(args):
    eps, r, j, speed, seed = args
    rng = np.random.default_rng([seed, 32])
    vx, x = speed * np.cos(np.pi * j * (np.arange(N) + 0.5) / N), np.zeros(N)
    out = br.run(x, vx.copy(), x - rng.uniform(-1, 1, N), vx.copy(), eps, 0, 0.0, 0.0, 0.01, 20, 4500, r)
    n = int(2 * np.pi * np.sqrt(1 + eps) / BARE[j] / STEP)         # one period
    p = (out[:, 0] @ Q[:, j])**2 / N
    return (1 + eps) * np.array([p[i:i + n].mean() for i in range(0, len(p) - n, n)]), n * STEP


def spectra(args):
    eps, r, seed = args
    rng, length, hop, frames = np.random.default_rng([seed, 33]), 400, 200, 4
    hann = np.hanning(length)[:, None]
    P, R, S = 0, 0, 0
    for _ in range(10):
        out = br.run(*te.start(rng, eps, 1.2), eps, 0, 0.0, 0.0, 0.01, 20, length + hop * (frames - 1), r)
        q = [out[hop * f:hop * f + length] for f in range(frames)]
        P = P + np.array([np.abs(np.fft.rfft(k[:, 0] @ Q * hann, 2000, axis=0))**2 for k in q])
        R = R + np.array([np.abs(np.fft.rfft(k[:, 1] @ Q * hann, 2000, axis=0))**2 for k in q])
        S = S + np.array([(k[:, 1]**2).mean() for k in q]) / 10
    return P, R, S


def main():
    out = sc.result_dir('strong_loss')
    os.makedirs(out, exist_ok=True)
    cases = [(e, r, s, 0.01) for e, s in ((0.3, 1.2), (1.0, 1.2), (0.3, 0.5)) for r in (0.98, 0.9, 0.7, 0.5)]
    cases.append((0.3, 0.7, 1.2, 0.005))                           # same as above with half the time step
    lone = [(0.3, 0.7, 2, 1.0), (0.3, 0.5, 2, 1.0), (0.3, 0.9, 3, 1.0), (0.3, 0.7, 3, 0.5), (0.3, 0.7, 3, 2.0),
            (0.3, 0.7, 4, 1.0), (1.0, 0.7, 3, 1.0)]
    hot = [(e, r) for e in (0.3, 1.0) for r in (0.9, 0.7, 0.5)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        a = pool.map(cooling, [(*c, k) for c in cases for k in range(8)])
        b = pool.map(single, [(*c, k) for c in lone for k in range(8)])
        c = pool.map(spectra, [(*q, k) for q in hot for k in range(6)])
        a, b, c = list(a), list(b), list(c)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    t = (EDGES[:-1] + EDGES[1:]) / 2 * STEP

    print('A, B. Simulation / theory of the speed s, and of the energy of long, middle and short waves')
    print('      times', t)
    for i, (e, r, s0, dt) in enumerate(cases):
        sim = np.mean(a[8 * i:8 * i + 8], axis=0)
        s, m = np.sqrt(sim[:, 0]), sim[:, 1:]
        s_th, m_th = wave_by_wave(e, r, s0, t)
        print(f'  eps={e:g} r={r:g} s0={s0:g} dt={dt:g}')
        print('     s, wave by wave ', np.round(s / s_th, 2))
        print('     s, equal sharing', np.round(s / equal_sharing(e, r, s0, t), 2))
        for name, (p, q) in GROUPS.items():
            print(f'     {name:16s}', np.round(m[:, p:q].mean(1) / m_th[:, p:q].mean(1), 2), ' long / short' if name == 'long' else '',
                  np.round(m[:, 1:6].mean(1) / m[:, 16:].mean(1), 0) if name == 'long' else '')
        fine = np.geomspace(1, 950, 80)
        if (e, s0, dt) == (0.3, 1.2, 0.01) and r != 0.9:
            color = {0.98: BLUE, 0.7: GREEN, 0.5: ORANGE}[r]
            ax = axes[0, 0]
            ax.loglog(t, s, 'o', ms=6, mfc='none', color=color)
            ax.loglog(fine, wave_by_wave(e, r, s0, fine)[0], color=color, lw=2, label=f'r = {r:g}')
            ax.loglog(fine, equal_sharing(e, r, s0, fine), color=color, lw=1.4, ls=':')
        if (e, r, s0, dt) == (0.3, 0.7, 1.2, 0.01):
            ax, fine_m = axes[0, 1], wave_by_wave(e, r, s0, fine)[1]
            for (name, (p, q)), color in zip(GROUPS.items(), (ORANGE, GREEN, BLUE)):
                T = br.energy_scale(e, s0)
                ax.loglog(t, m[:, p:q].mean(1) / T, 'o', ms=6, mfc='none', color=color)
                ax.loglog(fine, fine_m[:, p:q].mean(1) / T, color=color, lw=2, label=f'{name.capitalize()} waves')
    axes[0, 0].set(title='A. Speed of the internal masses, ε = 0.3\n(solid: wave by wave, dotted: equal sharing)', xlabel='ω0 t', ylabel='s')
    axes[0, 1].set(title='B. Wave energy, r = 0.7, ε = 0.3', xlabel='ω0 t', ylabel='Energy / start value')

    print('C. One long wave: slope of the amplitude, simulation / theory')
    ax = axes[1, 0]
    for i, (e, r, j, speed) in enumerate(lone):
        A = np.sqrt(np.mean([q[0] for q in b[8 * i:8 * i + 8]], axis=0))
        time = (np.arange(len(A)) + 0.5) * b[8 * i][1]
        k = (A < 0.9 * A[0]) & (A > 0.3 * A[0])
        slope, theory = -np.polyfit(time[k], A[k], 1)[0], straight_line(e, r, BARE[j] / np.sqrt(1 + e))
        bend = np.abs(A[k] - np.polyval(np.polyfit(time[k], A[k], 1), time[k])).max() / A[0]
        print(f'  eps={e:g} r={r:g} wave {j} start speed {speed:g}: {slope / theory:.2f}, largest distance from a line {100 * bend:.1f} % of the start')
        if i in (0, 1, 5):
            color = {0: BLUE, 1: ORANGE, 5: GREEN}[i]
            ax.plot(time, A / A[0], 'o', ms=4, mfc='none', color=color)
            ax.plot(time, np.maximum(1 - theory * (time - time[0]) / A[0], 0), color=color, lw=2, label=f'Wave {j}, r = {r:g}')
    ax.set(title='C. Amplitude of one long wave (lines: theory)', xlabel='ω0 t', ylabel='Amplitude / start value', ylim=(0, 1.05))

    print('D. Branches with the simulated s: median error of the lower (absolute) and upper branch (%)')
    ax = axes[1, 1]
    for i, (e, r) in enumerate(hot):
        P, R, S = (np.mean([q[n] for q in c[6 * i:6 * i + 6]], axis=0) for n in range(3))
        for f in range(4):
            v = np.array([pc.pick(P[f, :, j], R[f, :, j]) for j in range(1, N)]).T
            lo, hi = pc.spring(BARE[1:], e, 3 * br.energy_scale(e, np.sqrt(S[f])))
            print(f'  eps={e:g} r={r:g} t={40 + 40 * f}: s = {np.sqrt(S[f]):.3f}, found {np.isfinite(v[1]).sum()} of {N - 1}, '
                  f'lower {np.nanmedian(np.abs(lo - v[1])):.3f} of {np.nanmedian(v[1]):.2f}, upper {100 * np.nanmedian(np.abs(hi / v[2] - 1)):.1f} %')
            if (e, r) == (0.3, 0.7) and f in (0, 1, 3):
                color, k = {0: ORANGE, 1: GREEN, 3: BLUE}[f], np.arange(1, N) / N
                ax.plot(k, v[1], '^', ms=4, mfc='none', color=color)
                ax.plot(k, v[2], 's', ms=4, mfc='none', color=color)
                ax.plot(k, lo, color=color, lw=1.6, label=f'ω0 t = {40 + 40 * f}, s = {np.sqrt(S[f]):.2f}')
                ax.plot(k, hi, color=color, lw=1.6)
    ax.set(title='D. Both branches while cooling, r = 0.7, ε = 0.3', xlabel='κ / π', ylabel='ω / ω0', ylim=(0, 2.5))
    for ax in axes.flat:
        ax.grid(True)
        ax.legend()
    fig.suptitle('Strong loss at the impacts, nothing fitted')
    cc.save(fig, out, 'strong_loss.png')


if __name__ == '__main__':
    main()
