"""
exact_solution.py
-----------------
Semi-analytical solution of the impact chain (free masses, elastic impacts, no
damping). The motion is a formula; only the impact times are found numerically.

With N containers, w_j = 2 sqrt(k/m) sin(j pi / 2N) and mode shapes phi_j:

  G_ic(t) = t/N + sum_{j>=1} phi_j(i) phi_j(c) sin(w_j t) / w_j
  x_i(t)  = v0 G_i1(t) + sum_{t_q < t} (J_q / m) G_i,c_q(t - t_q)
  y_i(t)  = - sum_{t_q < t, c_q = i} (J_q / mu) (t - t_q)

  impact q: container c_q, time t_q = first root of |x_c - y_c| = D after t_{q-1},
  impulse J_q = -2 m mu/(m + mu) * (x_c' - y_c') just before the impact.

impact_nonlinearity.py, chain_length.py, analytical.py and impact_times.py use
solve(). Run this file to test the formula:
    python Case_Comparison/exact_solution.py
Output: Results_Case_Comparison/exact_solution/exact_solution.png
"""

import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import jv


def chain_modes(p):
    """Frequencies and orthonormal mode shapes [container, mode] of the free-free chain."""
    n = p['ndof']
    j = np.arange(n)
    w = 2 * np.sqrt(p['k'] / p['m']) * np.sin(j * np.pi / (2 * n))
    modes = np.sqrt(2 / n) * np.cos(np.outer(np.arange(n) + 0.5, j) * np.pi / n)
    modes[:, 0] = 1 / np.sqrt(n)
    return w, modes


def _advance(w, a, b, t):
    """Exact motion of the modal displacements a and velocities b over a time t."""
    c, s = np.cos(w * t), np.sin(w * t)
    return a * c + b * np.where(w > 0, s / np.where(w > 0, w, 1.0), t), b * c - a * w * s


def solve(v0, p, dt_out=0.02, start=None, search=0.1):
    """
    March from impact to impact. dt_out is the output interval. Impacts are searched in
    steps of at most `search` / w0, which must be short enough that a mass turns round
    at most once per step. Neither causes an integration error.
    p['D'] may be one clearance or one per container (np.inf: no walls).
    start: optional (x, x', y, y') at t = 0 for every container, instead of v0.
    Returns the same arrays as solve_cases.solve plus energy_error.
    """
    n, m, mu = p['ndof'], p['m'], p['mu']
    D = np.broadcast_to(p['D'], n)
    w, modes = chain_modes(p)
    if start is None:
        start = np.zeros(n), np.r_[v0, np.zeros(n - 1)], np.zeros(n), np.zeros(n)
    a, b = modes.T @ start[0], modes.T @ start[1]
    y, vy = np.array(start[2], float), np.array(start[3], float)
    n_out = int(round(p['t_end'] / dt_out)) + 1
    X, VX, Y, VY = (np.zeros((n_out, n)) for _ in range(4))
    X[0], VX[0], Y[0], VY[0] = modes @ a, modes @ b, y, vy
    t, impacts, worst = 0.0, [], 0.0
    longest = search * np.sqrt(m / p['k'])
    E0 = 0.5 * m * np.sum(b**2 + (w * a)**2) + 0.5 * mu * np.sum(vy**2)

    drift = 0.0                                      # kept apart: large positions lose digits
    for row in range(1, n_out):
        step = a[0] * modes[0, 0]
        a[0], y, drift = 0.0, y - step, drift + step
        while True:
            left = row * dt_out - t
            last = left <= longest * (1 + 1e-9)
            left = left if last else longest
            a1, b1 = _advance(w, a, b, left)
            z0, d0 = modes @ a - y, modes @ b - vy
            z1, d1 = modes @ a1 - y - vy * left, modes @ b1 - vy
            turns = d0 * d1 < 0                      # may touch the wall and return
            near = np.maximum(np.abs(z0), np.abs(z1)) > 0.8 * D
            end, hit = left, -1
            for i in np.flatnonzero((np.abs(z1) > D) | (turns & near)):
                def z(s):
                    return modes[i] @ _advance(w, a, b, s)[0] - y[i] - vy[i] * s

                def dz(s):
                    return modes[i] @ _advance(w, a, b, s)[1] - vy[i]

                points = ([0.0, brentq(dz, 0.0, left, xtol=1e-14, maxiter=500), left] if dz(0.0) * dz(left) < 0
                          else [0.0, left])
                for lo, hi in zip(points[:-1], points[1:]):
                    z_hi = z(hi)
                    if abs(z_hi) <= D[i]:
                        continue
                    wall = np.sign(z_hi)
                    if wall * z(lo) >= D[i]:          # at the wall at the start
                        if wall * dz(lo) <= 0:
                            continue
                        s = lo
                    else:
                        s = brentq(lambda q: wall * z(q) - D[i], lo, hi, xtol=1e-14, maxiter=500)
                    if s < end:
                        end, hit = s, i
                    break
            if hit < 0:
                a, b, y = a1, b1, y + vy * left
                t = row * dt_out if last else t + left
                if last:
                    break
                continue
            a, b = _advance(w, a, b, end)
            y, t = y + vy * end, t + end
            x, vx, vy_old = modes[hit] @ a, modes[hit] @ b, vy[hit]
            wall = np.sign(x - y[hit])
            J = -2 * (vx - vy_old) * m * mu / (m + mu)
            b = b + modes[hit] * J / m
            vy[hit] -= J / mu
            y[hit] = x - wall * D[hit]                  # remove the rounding error
            impacts.append([t, hit + 1, wall, vx, vy_old, vx + J / m, vy[hit], J])
            energy = 0.5 * m * np.sum(b**2 + (w * a)**2) + 0.5 * mu * np.sum(vy**2)
            worst = max(worst, abs(energy / E0 - 1))
        X[row], VX[row], Y[row], VY[row] = modes @ a + drift, modes @ b, y + drift, vy

    return {'t': np.arange(n_out) * dt_out, 'x': X, 'vx': VX, 'y': Y, 'vy': VY,
            'impacts': np.array(impacts, dtype=float).reshape(-1, 8), 'energy_error': worst}


def growth_rate(v0, hits, p):
    """
    Growth rate of a small disturbance per natural period 2 pi sqrt(m/k), for a run of
    solve() started with v0. Near zero: regular motion. The disturbance is carried
    exactly through every flight and impact, including the shift of the impact time.
    """
    n, m, mu = p['ndof'], p['m'], p['mu']
    mr = m * mu / (m + mu)
    w, modes = chain_modes(p)
    a, b, t, total = np.zeros(n), modes[0] * v0, 0.0, 0.0
    dx, dv, dy, dw = np.random.default_rng(1).normal(size=(4, n))
    for t_hit, c, _, vx, vy, _, _, J in hits:
        c, h, t = int(c) - 1, t_hit - t, t_hit
        a, b = _advance(w, a, b, h)
        da, db = _advance(w, modes.T @ dx, modes.T @ dv, h)
        dx, dv, dy = modes @ da, modes @ db, dy + h * dw
        shift = -(dx[c] - dy[c]) / (vx - vy)             # change of the impact time
        dJ = -2 * mr * (dv[c] - modes[c] @ (w**2 * a) * shift - dw[c])
        dx[c] -= J / m * shift
        dy[c] += J / mu * shift
        dv[c] += dJ / m
        dw[c] -= dJ / mu
        b = b + modes[c] * J / m
        size = np.sqrt(dx @ dx + dv @ dv + dy @ dy + dw @ dw)
        total += np.log(size)
        dx, dv, dy, dw = dx / size, dv / size, dy / size, dw / size
    return total * 2 * np.pi * np.sqrt(m / p['k']) / p['t_end']


def evaluate(t, v0, impacts, p):
    """x, y, x', y' of every container at one time t: the formula, from the impact list."""
    n, m, mu = p['ndof'], p['m'], p['mu']
    w, modes = chain_modes(p)
    past = impacts[impacts[:, 0] < t]
    cell, J = past[:, 1].astype(int) - 1, past[:, 7]
    tau = np.r_[t, t - past[:, 0]]
    source = np.vstack([v0 * modes[:1], (J / m)[:, None] * modes[cell]])   # [event, mode]
    phase = np.multiply.outer(tau, w)
    green = np.where(w > 0, np.sin(phase) / np.where(w > 0, w, 1.0), tau[:, None])
    y = -np.bincount(cell, J / mu * tau[1:], n)
    vy = -np.bincount(cell, J / mu, n)
    return (modes @ (source * green).sum(0), y,
            modes @ (source * np.cos(phase)).sum(0), vy)


def first_wave(i, t, v0, p):
    """
    Displacement of container i before any impact, in a chain so long that nothing
    has returned from the far end: v0 * integral of J_{2i-2}(2 w0 s) + J_{2i}(2 w0 s).
    """
    w0 = np.sqrt(p['k'] / p['m'])
    return v0 * quad(lambda s: jv(2 * i - 2, 2 * w0 * s) + jv(2 * i, 2 * w0 * s),
                     0, t, limit=200)[0]


def first_impact_time(v0, p):
    """First impact of container 1: smallest root of first_wave(1, t) = D."""
    w0 = np.sqrt(p['k'] / p['m'])
    peak = 3.8317 / (2 * w0)                         # velocity 2 J1(2 w0 t) / (2 w0 t) = 0
    if first_wave(1, peak, abs(v0), p) < p['D']:
        return np.nan
    return brentq(lambda t: first_wave(1, t, abs(v0), p) - p['D'], 0, peak, xtol=1e-13)


def check(p, v0):
    """Largest violation of every condition of the problem, using only evaluate()."""
    r = solve(v0, p)
    hits, D, m, mu = r['impacts'], p['D'], p['m'], p['mu']
    path = max(np.abs(evaluate(r['t'][q], v0, hits, p)[0] - r['x'][q]).max()
               for q in range(0, len(r['t']), max(1, len(r['t']) // 200)))
    contact = bounce = 0.0
    for q in range(0, len(hits), max(1, len(hits) // 300)):
        t, c = hits[q, 0], int(hits[q, 1]) - 1
        x, y, vx, vy = evaluate(t, v0, hits[:q], p)
        contact = max(contact, abs(abs(x[c] - y[c]) - D))
        before = vx[c] - vy[c]
        after = before + hits[q, 7] * (1 / m + 1 / mu)
        bounce = max(bounce, abs(after + before))
    return r, {'impacts': len(hits), 'formula - marching (m)': path,
               '| |z| - D | at impacts (m)': contact, 'v_rel after + before (m/s)': bounce,
               'largest |z| - D (m)': np.abs(r['x'] - r['y']).max() - D,
               'energy error': r['energy_error']}


def main():
    import compare_cases as cc
    import solve_cases as sc
    from compare_cases import INK, plt
    base = dict(m=1.0, mu=0.3, k=1.0, D=1.0, c=0.0, k_in=1.0, c_in=0.0, r=1.0)
    out = sc.result_dir('exact_solution')
    os.makedirs(out, exist_ok=True)

    print('Test of the formula over 100 s (largest violation):')
    for n, v0 in ((1, -10.0), (2, -2.0), (20, -1.0), (20, -2.0), (20, -10.0), (100, -10.0)):
        _, res = check(dict(base, ndof=n, t_end=100.0), v0)
        print(f'  N={n:3d} |v0|={-v0:g}: ' + ', '.join(
            f'{k} {v}' if k == 'impacts' else f'{k} {v:.0e}' for k, v in res.items()))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), layout='constrained')
    p, v0 = dict(base, ndof=20, t_end=12.0), -2.0
    r = solve(v0, p)
    nm = sc.solve('impact', v0, dict(p, dt=0.002, stride=100))
    hits, t, c = r['impacts'], np.linspace(0, 12, 700), 0
    f = np.array([[s[c] for s in evaluate(q, v0, hits, p)[:2]] for q in t])
    ax = axes[0]
    ax.fill_between(t, f[:, 0] - p['D'], f[:, 0] + p['D'], color='#eeeeee', label='Between the walls')
    ax.plot(t, f[:, 0], color='#257de0', label='Container x, formula')
    ax.plot(t, f[:, 1], color='#f47230', label='Internal mass y, formula')
    ax.plot(nm['t'], nm['x'][:, c], 'o', ms=3.2, mfc='none', mec=INK, mew=0.8, label='Newmark')
    ax.plot(nm['t'], nm['y'][:, c], 'o', ms=3.2, mfc='none', mec=INK, mew=0.8)
    ax.set(title='Container 1, |v0| = 2 m/s', xlabel='Time (s)', ylabel='Displacement (m)')
    ax.legend(loc='upper right', fontsize=8.5)

    ax, c = axes[1], 4
    total = np.array([evaluate(q, v0, hits, p)[0][c] for q in t])
    wave = np.array([evaluate(q, v0, hits[:0], p)[0][c] for q in t])
    ax.plot(t, wave, color=INK, ls='--', lw=1.4, label='First wave: v0 G')
    ax.plot(t, total - wave, color='#f47230', label='Sum over impacts: Σ (J/m) G')
    ax.plot(t, total, color='#257de0', lw=2, label='Total x')
    ax.set(title='Container 5: the two parts of the formula', xlabel='Time (s)',
           ylabel='Displacement (m)')
    ax.legend(loc='lower left', fontsize=8.5)

    ax = axes[2]
    v = np.geomspace(0.8, 20, 60)
    root = np.array([first_impact_time(s, base) for s in v])
    ax.loglog(v, root, color=INK, lw=2.2, label='Bessel formula')
    ax.loglog(v, 1 / v * (1 + 1 / (6 * v**2)), '--', color='#f47230',
              label='D/v0 · (1 + (D ω0/v0)²/6)')
    s = np.array([1, 1.4, 2, 4, 10, 20])
    sim = [solve(-q, dict(base, ndof=20, t_end=3.0))['impacts'][0, 0] for q in s]
    ax.loglog(s, sim, 'o', color='#257de0', label='Marching solution, N = 20')
    ax.set(title='First impact of container 1', xlabel='Initial speed |v0| (m/s)',
           ylabel='Time (s)')
    ax.legend(loc='upper right', fontsize=8.5)
    print('First impact of container 1, formula - marching (s): ' + ', '.join(
        f'{q:g} m/s: {first_impact_time(q, base):.6f} ({first_impact_time(q, base) - e:+.0e})'
        for q, e in zip(s, sim)))
    for ax in axes:
        ax.grid(True)
    cc.save(fig, out, 'exact_solution.png')


if __name__ == '__main__':
    main()
