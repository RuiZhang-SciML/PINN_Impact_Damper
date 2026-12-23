"""
realistic.py
------------
The practical system: energy loss at impact (r = 0.7, a usual value for steel on steel),
1 % damping in every mode, continuous forcing, small differences between containers.
Container 1 is forced; the last one is held to a wall by a spring.

  1. Does the motion repeat? (harmonic force)
  2. What do the internal masses do under a random force: mass felt by the container,
     energy lost in impacts, vibration reduction?

Units: k = m = D = 1, w0 = sqrt(k/m). Only force / (k D) matters, not force and D apart.

Run from the repository root (needs numba: pip install numba):
    python Case_Comparison/realistic.py
Explanation: section 14 of ANALYSIS.md.
Output (Results_Case_Comparison/realistic/):
  1_does_it_repeat.png, 2_random_force.png, periodic.csv, random.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np
from numba import njit

import compare_cases as cc
import nonlinear_law as law
import solve_cases as sc
from compare_cases import INK, Line2D, plt

MU, R, ZETA = 0.3, 0.7, 0.01
BLUE, ORANGE, GREEN, DARK = '#257de0', '#f47230', '#00b894', '#0c2f5e'
W_ONE = (0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)
A_ONE = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4)
W_CHAIN, A_CHAIN = (0.3, 0.6, 0.9, 1.2, 1.5), (0.2, 0.4, 0.8, 1.6, 3.2, 6.4)
LEVELS = (0.1, 0.2, 0.4, 0.7, 1.2, 2, 4, 8, 16, 32)
SETTLE = 2000.0


# =============================================================================
# Solver
# =============================================================================

@njit(cache=False)
def run(x, vx, y, vy, K, C, D, mu, r, F, dt, every, fixed_hits):
    """
    m = 1. K, C: stiffness (tridiagonal) and damping matrix of the containers.
    F[step]: force on container 1. Heun-type steps (velocity Verlet); an impact is located inside
    the step and the rest of the step uses the new speeds. Returns samples and impacts.
    """
    n, steps = len(x), len(F) - 1
    out = np.zeros((steps // every + 1, 4, n))
    hits = np.zeros((fixed_hits, 4))
    nh = 0
    a = np.zeros(n)

    def force(x, v, f, a):
        for i in range(n):
            s = -K[i, i] * x[i]
            if i > 0:
                s -= K[i, i - 1] * x[i - 1]
            if i < n - 1:
                s -= K[i, i + 1] * x[i + 1]
            for j in range(n):
                s -= C[i, j] * v[j]
            a[i] = s
        a[0] += f

    force(x, vx, F[0], a)
    new = np.zeros(n)
    for s in range(steps + 1):
        if s % every == 0:
            out[s // every, 0], out[s // every, 1] = x, vx
            out[s // every, 2], out[s // every, 3] = y, vy
        if s == steps:
            break
        z_old = x - y
        half = vx + 0.5 * dt * a
        x += dt * half
        y += dt * vy
        force(x, half, F[s + 1], new)
        vx[:] = half + 0.5 * dt * new
        a[:] = new
        for i in range(n):
            z = x[i] - y[i]
            if abs(z) <= D[i]:
                continue
            wall = 1.0 if z > 0 else -1.0
            w = vx[i] - vy[i]
            if w * wall > 0:
                q = (wall * D[i] - z_old[i]) / (z - z_old[i]) if z != z_old[i] else 1.0
                q = min(max(q, 0.0), 1.0)
                J = -(1 + r) * w * mu / (1 + mu)                  # impulse on the container
                vx[i] += J
                vy[i] -= J / mu
                x[i] += J * (1 - q) * dt
                y[i] -= J / mu * (1 - q) * dt
                if nh < fixed_hits:
                    hits[nh, 0], hits[nh, 1], hits[nh, 2], hits[nh, 3] = (s + q) * dt, i, wall, abs(w)
                    nh += 1
            z = x[i] - y[i]
            if abs(z) > D[i]:                                     # remains at the wall
                y[i] = x[i] - (1.0 if z > 0 else -1.0) * D[i]
        force(x, vx, F[s + 1], a)
    return out, hits[:nh]


def solve(n, F, dt, mu=MU, r=R, zeta=ZETA, D=1.0, v0=0.0, every=20, wall=True):
    """
    zeta: damping ratio, the same for every mode of the chain.
    wall: the last container is held to a wall by a spring k (otherwise free ends).
    """
    K = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    K[0, 0] -= 1
    K[-1, -1] -= 0 if wall else 1
    w2, modes = np.linalg.eigh(K)
    C = modes @ np.diag(2 * zeta * np.sqrt(np.maximum(w2, 0))) @ modes.T
    x, vx = np.zeros(n), np.zeros(n)
    vx[0] = v0
    return run(x, vx, np.zeros(n), np.zeros(n), K, np.ascontiguousarray(C),
               np.broadcast_to(np.asarray(D, float), n).copy(), mu, r, np.asarray(F, float), dt, every, 3000000)


# =============================================================================
# 1. Harmonic force: does the motion repeat?
# =============================================================================

def harmonic(job):
    n, w, A, r, spread, seed = job
    period = 2 * np.pi / w
    per = int(np.ceil(period / 0.005 / 20)) * 20                    # steps per period
    settle, keep = (400, 200) if n == 1 else (1200, 200)
    dt = period / per
    t = np.arange((settle + keep) * per + 1) * dt
    gaps = 1 + spread * np.random.default_rng(seed).uniform(-1, 1, n)
    out, hits = solve(n, A * np.sin(w * t), dt, r=r, D=gaps, v0=0.3 * seed, every=per)
    s = out[settle:]
    speed = max(np.sqrt((s[:, 1]**2).mean()), 1e-12)
    state = np.concatenate([s[:, 0] - s[:, 2], s[:, 1] / speed, s[:, 3] / speed], axis=1)
    hits = hits[hits[:, 0] > settle * period]
    strong = hits[hits[:, 3] > 0.05 * speed]                        # leave out chatter at the wall
    if len(strong) < 20:
        kind = -1
    else:
        change = [np.sqrt(((state[q:] - state[:-q])**2).mean()) for q in range(1, 9)]
        kind = next((q + 1 for q, d in enumerate(change) if d < 0.02), 0)
    counts = np.array([np.bincount(((strong[strong[:, 1] == i, 0]) / period - settle).astype(int),
                                   minlength=keep)[:keep] for i in range(n)])
    first = np.diff(strong[strong[:, 1] == 0, 0])
    return {'N': n, 'w': w, 'A': A, 'r': r, 'spread': spread, 'seed': seed, 'repeats_after': kind,
            'impacts_per_period': counts.mean(), 'periods_with_two_impacts': (counts == 2).mean(),
            'interval_cv': first.std() / first.mean() if len(first) > 10 else np.nan}, first / period


# =============================================================================
# 2. Random force
# =============================================================================

def random_force(level, steps, seed, hold=20):
    """Wide-band force with rms value `level` (time between random values 0.1 / w0)."""
    g = np.random.default_rng(seed).normal(size=steps // hold + 2)
    return level * np.interp(np.arange(steps) / hold, np.arange(len(g)), g) / np.sqrt(2 / 3)


def random_run(job):
    n, level, r, kind, seed = job
    dt, every, t_end = 0.005, 40, 12000.0
    F = random_force(level, int(t_end / dt) + 1, seed)
    if kind == 'impact':
        out, hits = solve(n, F, dt, r=r, every=every)
    else:                                                           # same chain, masses removed or locked
        mass = 1.0 if kind == 'empty' else 1 + MU
        scale = 1 / np.sqrt(mass)                                   # time in units of the heavier chain
        out, hits = solve(n, F, dt * scale, r=1.0, D=1e9, every=every, zeta=ZETA * scale)
        out[:, 1] *= scale
        out[:, 3] = out[:, 1]
    first = int(SETTLE / (dt * every))
    out = out[first:]
    row = {'N': n, 'level': level, 'r': r, 'kind': kind, 'seed': seed,
           'x_rms_end': (out[:, 0, -1]).std(), 'x_rms_mean': np.sqrt((out[:, 0]**2).mean())}
    if kind != 'impact':
        return row, None
    hits = hits[hits[:, 0] > SETTLE]
    w = out[:, 1] - out[:, 3]
    sigma, mr = w.std(0), MU / (1 + MU)
    lost = np.array([(hits[hits[:, 1] == i, 3]**2).sum() for i in range(n)]) * (1 - r * r) * mr / 2 / (t_end - SETTLE)
    formula = (1 - r * r) * mr * sigma**3 / np.sqrt(2 * np.pi)
    f = F[::every][first:first + len(out)]
    row.update(sigma_1=sigma[0], sigma_end=sigma[-1], loss_formula_ratio=lost.sum() / formula.sum(),
               impact_share_of_loss=lost.sum() / (f * out[:, 1, 0]).mean(),
               kurtosis=((w / sigma)**4).mean())
    L = 512
    hann = np.hanning(L)[:, None]
    omega = 2 * np.pi * np.fft.rfftfreq(L, dt * every)
    X, Y, G = (np.array([np.fft.rfft(hann * (q[i:i + L] - q[i:i + L].mean(0)), axis=0)
                         for i in range(0, len(out) - L, L // 2)]) for q in (out[:, 1], out[:, 3], f[:, None]))
    sx, sy = (X * G.conj()).mean(0), (Y * G.conj()).mean(0)
    coherence = np.abs(sx)**2 / ((np.abs(X)**2).mean(0) * (np.abs(G)**2).mean(0))
    felt = []                                                       # y / x at the forced frequency
    for i in range(min(n, 6)):
        for a in range(2, len(omega) - 3, 3):
            b = slice(a, a + 3)
            if omega[a + 1] < 2.1 and coherence[b, i].min() > 0.2:
                ratio = (sy[b, i] * sx[b, i].conj()).sum() / (np.abs(sx[b, i])**2).sum()
                felt.append((omega[a + 1] / sigma[i], ratio.real, -ratio.imag))
    return row, np.array(felt).reshape(-1, 3)


def felt_law(nu):
    """(M/m - 1)/eps of nonlinear_law.py, which equals y/x."""
    return (law.effective_mass(nu, MU) - 1) / MU


# =============================================================================
# Figures
# =============================================================================

def fig_repeat(rows, intervals, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9), layout='constrained')
    ax = axes[0]
    for r in (q for q in rows if q['N'] == 1 and q['r'] == R and q['seed'] < 2):
        k = r['repeats_after']
        two = k == 1 and abs(r['impacts_per_period'] - 2) < 0.02
        style = (dict(marker='.', color='#b8b8b8', s=20) if k < 0 else
                 dict(marker='o', color=ORANGE, s=34) if k == 0 else
                 dict(marker='s', color=DARK if two else '#84b9f3', s=30))
        ax.scatter(r['w'] + (0.012 if r['seed'] else -0.006), r['A'], **style)
    ax.set(yscale='log', title='One container (two starts per point)', xlabel='Forcing frequency / ω0',
           ylabel='Force / (k D)', ylim=(0.035, 60))
    ax.legend(handles=[Line2D([], [], ls='', marker=m, color=c, label=t) for m, c, t in (
        ('.', '#b8b8b8', 'No impacts'), ('o', ORANGE, 'Does not repeat'),
        ('s', DARK, 'Repeats, two impacts'), ('s', '#84b9f3', 'Repeats, other pattern'))],
        ncols=2, loc='upper center', fontsize=9)
    ax = axes[1]
    groups = [(1, 0.0, '1'), (2, 0.0, '2'), (5, 0.0, '5'), (20, 0.0, '20'), (20, 0.05, '20, ±5 %\nclearance')]
    for i, (n, spread, _) in enumerate(groups):
        s = [q for q in rows if q['N'] == n and q['r'] == R and q['spread'] == spread and q['repeats_after'] >= 0]
        repeat = np.mean([q['repeats_after'] > 0 for q in s])
        two = np.mean([q['repeats_after'] == 1 and abs(q['impacts_per_period'] - 2) < 0.02 for q in s])
        ax.bar(i, 100 * repeat, color='#84b9f3', width=0.6)
        ax.bar(i, 100 * two, color=DARK, width=0.6)
        ax.text(i, 100 * repeat + 1.5, f'{100 * repeat:.0f} %', ha='center')
    ax.set_xticks(range(len(groups)), [g[2] for g in groups])
    ax.set(title='Runs that repeat (dark: with two impacts)', xlabel='Number of containers',
           ylabel='% of runs with impacts', ylim=(0, 100))
    ax = axes[2]
    for (n, color) in ((1, BLUE), (20, ORANGE)):
        q = np.concatenate([v for r, v in zip(rows, intervals) if r['N'] == n and r['r'] == R and r['repeats_after'] == 0])
        ax.hist(q, 40, range=(0, 1.5), density=True, histtype='step', lw=1.8, color=color, label=f'N = {n}, container 1')
    ax.axvline(0.5, color=INK, ls='--', lw=1.2, label='Two equal impacts per period')
    ax.set(title='Time between impacts, runs that do not repeat', xlabel='Time / forcing period', ylabel='Probability density')
    ax.legend()
    for ax in axes:
        ax.grid(True, axis='y')
    fig.suptitle(f'Does the motion repeat under a harmonic force? (r = {R}, damping {ZETA})')
    cc.save(fig, out, '1_does_it_repeat.png')


def fig_random(rows, felt, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    nu = np.linspace(0.02, 5, 400)
    for ax, col, title in ((axes[0, 0], 1, 'Part of μ felt by the container'), (axes[0, 1], 2, 'Loss part')):
        for level, color in ((0.4, '#f9b48f'), (2, ORANGE), (8, BLUE), (32, DARK)):
            q = np.concatenate([v for r, v in zip(rows, felt) if r['kind'] == 'impact' and r['N'] == 10
                                and r['r'] == R and r['level'] == level])
            ax.plot(q[:, 0], q[:, col], 'o', ms=3.5, color=color, label=f'Force {level:g}')
        y = felt_law(nu)
        ax.plot(nu, y.real if col == 1 else y.imag, color=INK, lw=1.6, label='Law without loss')
        ax.set(title=f'{title} (N = 10, r = {R})', xlabel='ν = ω D / σ', ylabel='Part of μ', xlim=(0, 5), ylim=(-0.8, 2))
        ax.legend(ncols=2)
        ax.grid(True)

    def mean(n, kind, r, key):
        return np.array([np.mean([q[key] for q in rows if (q['N'], q['kind'], q['r'], q['level']) == (n, kind, r, a)])
                         for a in LEVELS])

    ax = axes[1, 0]
    for n, color in ((1, BLUE), (10, ORANGE)):
        base = mean(n, 'empty', 1.0, 'x_rms_mean')
        ax.plot(LEVELS, mean(n, 'impact', R, 'x_rms_mean') / base, 'o-', ms=4, color=color, label=f'N = {n}, impacts')
        ax.plot(LEVELS, mean(n, 'locked', 1.0, 'x_rms_mean') / base, ls=':', lw=1.6, color=color, label=f'N = {n}, locked mass')
    ax.axhline(1, color=INK, ls='--', lw=1)
    ax.set(xscale='log', ylim=(0, 1.3), title='Vibration compared with no internal mass',
           xlabel='rms force / (k D)', ylabel='rms displacement ratio')
    ax.legend()
    ax.grid(True)
    ax = axes[1, 1]
    for n, color in ((1, BLUE), (10, ORANGE)):
        ax.plot(LEVELS, mean(n, 'impact', R, 'impact_share_of_loss'), 'o-', ms=4, color=color, label=f'N = {n}: share lost in impacts')
        ax.plot(LEVELS, mean(n, 'impact', R, 'loss_formula_ratio'), 's:', ms=4, color=color, label=f'N = {n}: loss / simple formula')
    ax.axhline(1, color=INK, ls='--', lw=1)
    ax.set(xscale='log', yscale='log', title='Energy lost in impacts', xlabel='rms force / (k D)', ylabel='Ratio')
    ax.legend(fontsize=9)
    ax.grid(True)
    fig.suptitle('Random force on container 1, far end held to a wall')
    cc.save(fig, out, '2_random_force.png')


def main():
    out = sc.result_dir('realistic')
    os.makedirs(out, exist_ok=True)
    jobs1 = [(n, w, A, R, s, seed) for n, s in ((20, 0.0), (20, 0.05), (5, 0.0), (2, 0.0))
             for w in W_CHAIN for A in A_CHAIN for seed in (0,)]
    jobs1 += [(1, w, A, r, 0.0, seed) for r in (R, 1.0) for w in W_ONE for A in A_ONE for seed in (0, 1, 2)]
    jobs2 = [(n, a, r, kind, seed) for n in (10, 1) for a in LEVELS for r, kind in
             ((R, 'impact'), (1.0, 'empty'), (1.0, 'locked')) for seed in (0, 1)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        a = pool.map(harmonic, jobs1, chunksize=2)
        b = pool.map(random_run, jobs2, chunksize=2)
        rows1, intervals = zip(*a)
        rows2, felt = zip(*b)
    cc.write_csv(os.path.join(out, 'periodic.csv'), list(rows1))
    cc.write_csv(os.path.join(out, 'random.csv'), [r for r in rows2 if r['kind'] == 'impact'])

    print('Harmonic force: runs that repeat (within 2 %, after 1 to 8 periods)')
    for n, r, s in ((1, 1.0, 0.0), (1, R, 0.0), (2, R, 0.0), (5, R, 0.0), (20, R, 0.0), (20, R, 0.05)):
        q = [x for x in rows1 if (x['N'], x['r'], x['spread']) == (n, r, s) and x['repeats_after'] >= 0]
        two = sum(x['repeats_after'] == 1 and abs(x['impacts_per_period'] - 2) < 0.02 for x in q)
        free = [x for x in q if x['repeats_after'] == 0]
        print(f"  N={n} r={r} spread={s}: {sum(x['repeats_after'] > 0 for x in q)} of {len(q)}, with exactly two impacts {two}; "
              f"others: periods with two impacts {100 * np.mean([x['periods_with_two_impacts'] for x in free]):.0f} %, "
              f"spread of time between impacts / mean {np.nanmedian([x['interval_cv'] for x in free]):.2f}")
    print('Random force')
    for n in (1, 10):
        for level in LEVELS:
            pick = {k: np.mean([x['x_rms_mean'] for x in rows2 if (x['N'], x['level'], x['kind']) == (n, level, k)])
                    for k in ('impact', 'empty', 'locked')}
            pairs = [(x, v) for x, v in zip(rows2, felt) if (x['N'], x['level'], x['kind']) == (n, level, 'impact')]
            q = np.concatenate([v for _, v in pairs])
            err = np.median(np.abs(q[:, 1] + 1j * q[:, 2] - felt_law(q[:, 0]))) if len(q) else np.nan
            lock = np.median(np.abs(q[:, 1] + 1j * q[:, 2] - 1)) if len(q) else np.nan
            x = pairs[0][0]
            print(f"  N={n} force {level:g}: rms x empty {pick['empty']:.2f}, ratio with impacts {pick['impact'] / pick['empty']:.2f}, "
                  f"locked {pick['locked'] / pick['empty']:.2f} | s {x['sigma_1']:.2f}/{x['sigma_end']:.2f} kurtosis {x['kurtosis']:.1f} | "
                  f"impact share of loss {x['impact_share_of_loss']:.2f}, loss/formula {x['loss_formula_ratio']:.1f} | "
                  f'mass felt: error of law {err:.2f}, of locked mass {lock:.2f} ({len(q)} points)')
    fig_repeat(rows1, intervals, out)
    fig_random(rows2, felt, out)


if __name__ == '__main__':
    main()
