"""
impact_laws.py
--------------
Laws of the impact itself, derived in THEORY.md sections 15 to 19 and tested here. Nothing is fitted.

  A. gas law             mean force on one wall = mr sigma^2 / (2 D)
  B. entropic spring     <z>/D = coth(u) - 1/u,  u = f D / (mr sigma^2)
  C. one speed w         G_w(om) = -[1 + sec^2 a - 2 tan(a)/a] / om^2,  a = om D / w;  static value -D^2/(3 w^2)
  D. radiation           dw/dt = -beta w^3 S(w),  S = sum over odd q < 4/(pi w) of 1/sqrt(1 - (q pi w/4)^2)
  E. trapped mass        exact periodic state above the band; it needs a least energy
  F. exchange            random change of the speed in an irregular chain, D(w) = beta s^2 w^2 S(w)

Units k = m = D = 1.
Run from the repository root (needs numba):
    python Case_Comparison/impact_laws.py
Output (Results_Case_Comparison/impact_laws/): one figure, printed tables
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np
from numba import njit

import branches as br
import compare_cases as cc
import impact_dispersion as gas
import solve_cases as sc
from compare_cases import INK, plt

ORANGE, BLUE, GREEN = '#f47230', '#257de0', '#00b894'
Q = np.arange(1, 2001, 2)


# =============================================================================
# Laws
# =============================================================================

def harmonics(w):
    """S(w): only harmonics q pi w / 2 of the bouncing below the band edge 2 take part."""
    a = Q * np.pi * np.atleast_1d(np.abs(w))[:, None] / 4
    return np.where(a < 1, 1 / np.sqrt(np.where(a < 1, 1 - a * a, 1)), 0).sum(1)


def one_speed(om, w):
    a = om / np.abs(w)
    t = np.tan(a)
    return -(2 + t * t - 2 * t / a) / om**2


def radiation(w0, eps, times):
    grid = np.linspace(1e-3, w0, 40001)
    middle = (grid[1:] + grid[:-1]) / 2
    rate = eps / (1 + eps) * middle**3 * harmonics(middle)
    t = np.r_[0, np.cumsum((np.diff(grid) / np.maximum(rate, 1e-12))[::-1])]
    return np.interp(times, t, grid[::-1])


def trapped(om, eps):
    """Exact state with one impact per wall and period, frequency om > 2: speed of the mass, total energy."""
    x2 = (Q * om)**2
    g = 1 / np.sqrt(x2 * (x2 - 4))                                 # response of the struck container
    v = 1 / (np.pi / (2 * om) + 4 * eps * om / np.pi * g.sum())
    force = 4 * eps * v * om / np.pi
    spread = g * (1 / x2 + 1 / (x2 - 4)) / 2                       # sum over the containers of response^2
    return v, eps * v * v / 2 + (force**2 / 4 * (2 * x2 * spread - g)).sum()


# =============================================================================
# Simulation
# =============================================================================

@njit(cache=False)
def simulate(x, vx, y, vy, mu, f, dt, steps, every, lo, hi):
    """Masses lo..hi-1 can hit their walls, the others stay out. f: constant force on z. Returns |vy| of
    mass lo, impacts and impulses on both walls, mean z and mean (relative speed)^2 of the active masses."""
    n = len(x)
    a, b = np.zeros(n), np.zeros(n)
    speed = np.zeros(steps // every)
    hits, push_r, push_l, z1, w2 = 0, 0.0, 0.0, 0.0, 0.0

    def forces():
        for i in range(n):
            a[i] = 0.0
            if i > 0:
                a[i] += x[i - 1] - x[i]
            if i < n - 1:
                a[i] += x[i + 1] - x[i]
            if lo <= i < hi:
                a[i] += f
                b[i] = -f / mu

    forces()
    for k in range(steps):
        left = dt
        while True:
            t, j = br.next_hit(x[lo:hi], vx[lo:hi], y[lo:hi], vy[lo:hi], a[lo:hi], b[lo:hi], left)
            for i in range(n):
                vx[i] += 0.5 * t * a[i]
                x[i] += t * vx[i]
            for i in range(lo, hi):
                vy[i] += 0.5 * t * b[i]
                y[i] += t * vy[i]
            forces()
            for i in range(n):
                vx[i] += 0.5 * t * a[i]
            for i in range(lo, hi):
                vy[i] += 0.5 * t * b[i]
            if j < 0:
                break
            i = lo + j
            w = vx[i] - vy[i]
            vx[i] -= 2 * mu * w / (1 + mu)
            vy[i] += 2 * w / (1 + mu)
            hits += 1
            if w > 0:
                push_r += 2 * mu * w / (1 + mu)
            else:
                push_l -= 2 * mu * w / (1 + mu)
            left -= t
        speed[k // every] += abs(vy[lo]) / every
        for i in range(lo, hi):
            z1 += x[i] - y[i]
            w2 += (vx[i] - vy[i])**2
    m = steps * (hi - lo)
    return speed, hits, push_r, push_l, z1 / m, w2 / m


def start(rng, n, eps, s):
    (w, modes), T = br.modes(n), br.energy_scale(eps, s)
    x = modes @ (rng.normal(size=n) * np.sqrt(T) * np.where(w > 1e-6, 1 / np.maximum(w, 1e-6), 0))
    return x, rng.normal(size=n) * np.sqrt(T), x - rng.uniform(-1, 1, n), rng.normal(size=n) * np.sqrt(T / eps)


def pressed(args):
    """Constant force up to f = load * T applied in 50 small steps to an irregular chain, then averaged."""
    eps, s, load, seed = args
    rng, n, T = np.random.default_rng([seed, 21]), 50, br.energy_scale(eps, s)
    state, steps = start(rng, n, eps, s), int(250 / s / 0.01)
    for q in range(1, 51):
        simulate(*state, eps, load * T * q / 50, 0.01, steps // 50, steps // 50, 0, n)
    _, _, right, left, z, w2 = simulate(*state, eps, load * T, 0.01, steps, steps, 0, n)
    return z, eps / (1 + eps) * w2, right / (n * steps * 0.01), left / (n * steps * 0.01)


def lonely(args):
    """One moving mass in a long chain at rest (no other masses)."""
    eps, w0, t_end = args
    n = 2 * int(0.55 * t_end) + 1
    x, vx, y, vy = (np.zeros(n) for _ in range(4))
    c = n // 2
    vy[c] = w0
    dt, every = 0.02, 200
    steps = int(t_end / dt)
    last = int(100 / dt)
    a = simulate(x, vx, y, vy, eps, 0.0, dt, steps - last, every, c, c + 1)
    b = simulate(x, vx, y, vy, eps, 0.0, dt, last, last, c, c + 1)
    return (np.arange(len(a[0])) + 0.5) * every * dt, a[0], b[0][0], np.pi * b[1] / 100


def exact_start(args):
    """Chain started on the exact trapped state of frequency om, just after an impact; same output as lonely."""
    eps, om, t_end = args
    v, _ = trapped(om, eps)
    c = 60
    x2 = (Q * om)**2
    root = np.sqrt(x2 * (x2 - 4))
    ratio = -2 / (x2 - 2 + root)                                   # from one container to the next
    x = np.array([-(4 * eps * v * om / np.pi * ratio**abs(i - c) / root).sum() for i in range(2 * c + 1)])
    vx, y, vy = (np.zeros(2 * c + 1) for _ in range(3))
    vx[c], vy[c], y[c] = eps * v, -v, x[c] + 1
    steps = int(t_end / 0.005)
    speed, hits, *_ = simulate(x, vx, y, vy, eps, 0.0, 0.005, steps, 2000, c, c + 1)
    return v, speed.min(), speed.max(), np.pi * hits / t_end


def exchange(args):
    """Mean square change of the speed of internal masses between two delays, by speed."""
    eps, s, seed, lags, edges = args
    rng, n = np.random.default_rng([seed, 22]), 400
    x, vx, y, vy = start(rng, n, eps, s)
    out = br.run(x, vx, y, vy, eps, 0, 0.0, 0.0, 0.02, 25, 3000)                   # output step 0.5
    v = np.abs(out[:, 0] - out[:, 1])
    a, b = (int(q / 0.5) for q in lags)
    k = np.arange(0, len(v) - b, 5)
    d = ((v[k + b] - v[k])**2 - (v[k + a] - v[k])**2) / (2 * (lags[1] - lags[0]))
    place = np.digitize(v[k], edges)
    return np.array([[d[place == i].sum(), (place == i).sum()] for i in range(1, len(edges))])


# =============================================================================
# Main
# =============================================================================

def main():
    out = sc.result_dir('impact_laws')
    os.makedirs(out, exist_ok=True)
    loads = (0.0, 0.5, 1, 2, 4, 8)
    pressed_cases = [(0.3, s, q) for s in (0.3, 0.8) for q in loads]
    speeds = {0.01: (0.5, 0.8, 1.0), 0.05: (0.6, 1.0, 1.7, 1.8, 2.0, 2.5, 3.0), 0.3: (0.6, 1.0, 2.2, 2.4, 2.8, 3.2, 4.0)}
    lonely_cases = [(e, w0, 300) for e in speeds for w0 in speeds[e]]
    edges = np.array([0.1, 0.3, 0.45, 0.6, 0.8, 1.0, 1.15, 1.27, 1.4, 1.6, 2.0, 2.6])
    kicks = ((0.0003, 1.0, (20, 40)), (0.0003, 1.0, (40, 80)), (0.05, 0.8, (6, 12)))
    exact = [(e, om, 1000) for e in (0.05, 0.3) for om in (2.2, 2.6, 3.5)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        a = pool.map(pressed, [(*c, seed) for c in pressed_cases for seed in range(4)])
        b = pool.map(lonely, lonely_cases)
        c = pool.map(exchange, [(e, s, seed, lags, edges) for e, s, lags in kicks for seed in range(12)])
        d = pool.map(exact_start, exact)
        a, b, c, d = list(a), list(b), list(c), list(d)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5), layout='constrained')

    print('A, B. Constant force: load u (from the measured energy), <z> simulation / law, wall forces / law')
    ax = axes[0, 0]
    u = np.linspace(0.01, 9, 300)
    ax.plot(u, 1 / np.tanh(u) - 1 / u, color=ORANGE, lw=2.2, label='Law: coth u − 1/u')
    ax.plot(u, u / 3, color=INK, ls=':', label='Linear spring $k_c$')
    for i, (e, s, q) in enumerate(pressed_cases):
        z, T, right, left = np.mean(a[4 * i:4 * i + 4], axis=0)
        load = q * br.energy_scale(e, s) / T
        law = 1 / np.tanh(load) - 1 / load if load else 0.0
        # wall force = T * density at the wall
        wall = (T * load / (1 - np.exp(-2 * load)), T * load / (np.exp(2 * load) - 1)) if load else (T / 2, T / 2)
        print(f'  s={s:g} u={load:.2f}: {z:+.3f} / {law:.3f};  right {right / wall[0]:.3f}  left {left / wall[1]:.3f}')
        ax.plot(load, z, 'os'[s > 0.5], ms=6, mfc='none', color=(BLUE, GREEN)[s > 0.5], label=f'Simulation s = {s:g}' if q == 0 else None)
    ax.set(title='1. Restoring force of the impacts', xlabel='u = f D / (m_r σ²)', ylabel='⟨z⟩ / D', ylim=(0, 1))
    ax.legend()

    print('C. One speed: average over Gaussian speeds against the kinetic formula; static value')
    w = (np.arange(-400000, 400000) + 0.5) * 1e-5 * 6
    p = np.exp(-w * w / 2) / np.sqrt(2 * np.pi) * 6e-5
    for om in (0.3, 1.0, 3.0):
        z = om + 0.05j
        print(f'  om={om:g}: {np.sum(p * one_speed(z, w)):.5f}  {gas.response(np.array([z]), 1.0)[0]:.5f}')
    print(f'  static: {one_speed(np.array([0.01]), 1.0)[0]:.4f}')
    ax = axes[0, 1]
    om = np.linspace(0.02, 5, 4000)
    G = one_speed(om, 1.0)
    G[np.abs(G) > 4] = np.nan
    ax.plot(om, G, color=BLUE, lw=1.6, label='All masses with one speed w = 1')
    ax.plot(om, gas.response(om + 0j, 1.0).real, color=ORANGE, lw=2.2, label='Gaussian speeds, σ = 1')
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(1 / 3, color=ORANGE, ls=':')
    ax.axhline(-1 / 3, color=BLUE, ls=':')
    ax.set(title='2. Response of a bouncing mass', xlabel='ω', ylabel='G (real part)', ylim=(-3, 1))
    ax.legend(loc='lower right')

    print('D, E. One moving mass in a chain at rest: final speed and frequency; trapped state at that frequency')
    for (e, om, _), (v, low, high, f) in zip(exact, d):
        print(f'  started on the exact state eps={e:g} om={om:g}: speed {v:.4f}, during t = 1000 {low:.4f} to {high:.4f}, frequency {f:.3f}')
    ax = axes[0, 2]
    oms = 2 + np.logspace(-4, 1, 500)
    state = {e: np.array([trapped(q, e) for q in oms]).T for e in (0.05, 0.3)}
    least = {e: np.sqrt(2 * state[e][1].min() / e) for e in state}
    for e in state:
        i = state[e][1].argmin()
        print(f'  eps={e:g}: least start speed {least[e]:.3f}, at frequency {oms[i]:.3f}, speed there {state[e][0][i]:.3f}')
    for (e, w0, _), (t, v, end, freq) in zip(lonely_cases, b):
        law = radiation(w0, e, t) if w0 <= 1 else None
        near = trapped(freq, e)[0] if freq > 2 else np.nan
        inside = '' if law is None else '; simulation/radiation law at t = 50, 100, 190: ' + ', '.join(f'{np.interp(q, t, v):.3f}/{np.interp(q, t, law):.3f}' for q in (50, 100, 190))
        print(f'  eps={e:g} w0={w0:g}: end speed {end:.3f}, frequency {freq:.3f}, trapped state {near:.3f}, last loss rate {(v[-26] - v[-1]) / (t[-1] - t[-26]) / max(end, 1e-9):.1e}{inside}')
        color = plt.get_cmap('viridis')((w0 - 0.6) / 3.6)
        if e == 0.05:
            ax.plot(t, v, color=color, lw=1.6, label=f'start {w0:g}')
            if law is not None:
                ax.plot(t, law, color=ORANGE, ls='--', lw=1.6)
    ax.set(title='3. One mass in a quiet chain, ε = 0.05\n(dashed: radiation law)', xlabel='ω0 t', ylabel='Speed / (D ω0)', ylim=(0, 3.8))
    ax.legend(fontsize=8, ncols=2)
    ax = axes[1, 0]
    for e, color in ((0.05, BLUE), (0.3, ORANGE)):
        ax.plot(oms, state[e][0], color=color, lw=2, label=f'Exact trapped state, ε = {e:g}')
        pts = np.array([(f, v) for (q, _, _), (_, _, v, f) in zip(lonely_cases, b) if q == e and f > 2])
        if len(pts):
            ax.plot(pts[:, 0], pts[:, 1], 'o', ms=7, mfc='none', color=color)
    ax.axvline(2, color=INK, ls=':')
    ax.set(title='4. Trapped masses (circles: simulation)', xlabel='Bouncing frequency / ω0', ylabel='Speed / (D ω0)', xlim=(1.8, 6), ylim=(0, 4))
    ax.legend()
    ax = axes[1, 1]
    for e, color in ((0.05, BLUE), (0.3, ORANGE)):
        ax.plot(oms, state[e][1] / e, color=color, lw=2, label=f'ε = {e:g}')
    ax.axvline(2, color=INK, ls=':')
    ax.set(title='5. Energy of the trapped state has a minimum', xlabel='Bouncing frequency / ω0', ylabel='E / (μ D² ω0²)', xlim=(1.8, 6), ylim=(0, 8))
    ax.legend()

    print('F. Exchange with an irregular chain: D(w) / (beta s^2), simulation, law')
    ax = axes[1, 2]
    fine = np.linspace(0.05, 2.6, 3000)
    ax.plot(fine, fine**2 * harmonics(fine), color=ORANGE, lw=1.8, label='Law')
    ax.plot(fine, fine, color=INK, ls=':', label='Independent kicks')
    for i, (e, s, lags) in enumerate(kicks):
        q = np.array(c[12 * i:12 * i + 12])
        value = q.sum(0)[:, 0] / q.sum(0)[:, 1] / (e / (1 + e) * s * s)
        each = q[:, :, 0] / np.maximum(q[:, :, 1], 1) / (e / (1 + e) * s * s)
        error = each.std(0) / np.sqrt(12)
        law = [np.mean(g**2 * harmonics(g)) for g in (np.linspace(p, q, 2000) for p, q in zip(edges[:-1], edges[1:]))]
        print(f'  eps={e:g} s={s:g}:', ' '.join(f'{(p + q) / 2:.2f}:{v:.2f}±{g:.2f}/{l:.2f}' for p, q, v, g, l in zip(edges[:-1], edges[1:], value, error, law)))
        ax.errorbar((edges[1:] + edges[:-1]) / 2, value, error, fmt='osD'[i], ms=6, mfc='none', color=(BLUE, GREEN, '#b23a8f')[i], label=f'Simulation ε = {e:g}, time {lags[0]}–{lags[1]}')
    ax.axvline(4 / np.pi, color=INK, ls='--', lw=1)
    ax.set(title='6. Random change of the speed (dashed: 4/π)', xlabel='Speed of the mass / (D ω0)', ylabel='D(w) / (β s²)', ylim=(-0.3, 4))
    ax.legend()
    for ax in axes.flat:
        ax.grid(True)
    fig.suptitle('Laws of the impact, nothing fitted')
    cc.save(fig, out, 'laws.png')


if __name__ == '__main__':
    main()
