"""
branches.py
-----------
How many dispersion branches does the chain with impacts have when the impacts are NOT periodic?

No periodic wave is assumed. Many random starts with the same mean energy are simulated and the
spectrum is averaged for every wavenumber: a branch is a peak of that averaged spectrum. The
starts are drawn from the distribution in which all parts share the energy equally. The motion
keeps this distribution unchanged, so no settling time is needed.

  1. one container: spectrum against speed        3. where one or two branches are visible
  2. chain: container and internal mass           4. 1 to 50 containers; polynomial springs

  s = rms relative speed / (D w0); units k = m = D = 1; no loss, no forcing.
  Equivalent spring of the impact: kc = 3 mr s^2 (exact mean, see section 15 of ANALYSIS.md).

Run from the repository root (needs numba):
    python Case_Comparison/branches.py
Output (Results_Case_Comparison/branches/): four figures, branches.csv, polynomial.csv
"""

import os
from concurrent.futures import ProcessPoolExecutor
from math import gamma

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np
from numba import njit
from scipy.signal import find_peaks

import compare_cases as cc
import impact_dispersion as gas
import solve_cases as sc
from compare_cases import INK, Line2D, plt

W, L = gas.W, gas.SEGMENT
N = 50
S_MAP = (0.1, 0.15, 0.2, 0.3, 0.4, 0.52, 0.7, 0.9, 1.2, 1.5)
EPS = (0.1, 0.3, 1.0, 3.0)
POWERS = (2, 4, 6, 10, 20)
CHAINS = (1, 2, 3, 5, 10, 50)
S_MID = 0.52
BLUE, ORANGE, DARK, GREEN = '#257de0', '#f47230', '#0c2f5e', '#00b894'


# =============================================================================
# Simulation
# =============================================================================

@njit(cache=False)
def next_hit(x, vx, y, vy, a, b, left):
    """First impact within `left` on the parabola of the step: time, container (-1: none)."""
    best, who = left, -1
    for i in range(len(x)):
        z, w, g = x[i] - y[i], vx[i] - vy[i], 0.5 * (a[i] - b[i])
        for wall in (-1.0, 1.0):                                    # g t^2 + v t = d
            d, v, c = max(1.0 - wall * z, 0.0), wall * w, wall * g
            if d > max(v, 0.0) * best + max(c, 0.0) * best * best:
                continue
            if d < 1e-13:
                t = 0.0 if v > 0 else (-v / c if c > 0 and v < 0 else best)
            else:
                q = v * v + 4 * c * d
                if q < 0 or v + np.sqrt(q) <= 0:
                    continue
                t = 2 * d / (v + np.sqrt(q))
            if t < best:
                best, who = t, i
    return best, who


@njit(cache=False)
def run(x, vx, y, vy, mu, p, A, ground, dt, every, rows, r=1.0):
    """
    p = 0: rigid walls at |x - y| = 1. Otherwise a spring with energy A |x - y|^p.
    Velocity Verlet; a step with an impact is split at the impact time, so the energy error
    stays of second order. r: restitution (1 below a relative speed of 1e-3, so that a mass
    coming to rest at a wall needs finitely many impacts).
    """
    n = len(x)
    out, a, b = np.zeros((rows, 2, n)), np.zeros(n), np.zeros(n)

    def forces():
        for i in range(n):
            f = -ground * x[i]
            if i > 0:
                f += x[i - 1] - x[i]
            if i < n - 1:
                f += x[i + 1] - x[i]
            q = 0.0
            if p > 0:
                z = x[i] - y[i]
                q = A * p * abs(z)**(p - 1) * (1.0 if z > 0 else -1.0)
            a[i], b[i] = f - q, q / mu

    forces()
    for row in range(rows):
        out[row, 0], out[row, 1] = vx, vx - vy
        for _ in range(every):
            left = dt
            while True:
                t, hit = (left, -1) if p > 0 else next_hit(x, vx, y, vy, a, b, left)
                for i in range(n):
                    vx[i] += 0.5 * t * a[i]
                    vy[i] += 0.5 * t * b[i]
                    x[i] += t * vx[i]
                    y[i] += t * vy[i]
                forces()
                for i in range(n):
                    vx[i] += 0.5 * t * a[i]
                    vy[i] += 0.5 * t * b[i]
                if hit < 0:
                    break
                w = vx[hit] - vy[hit]
                push = (1 + r if abs(w) > 1e-3 else 2.0) * w / (1 + mu)
                vx[hit] -= mu * push
                vy[hit] += push
                left -= t
    return out


def energy_scale(eps, s):
    """Energy unit T: every squared term of the energy has the mean T / 2."""
    return eps / (1 + eps) * s**2


def modes(n):
    """One container is held by a spring k; a chain has free ends."""
    K = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    if n == 1:
        K[0, 0] = 1
    else:
        K[0, 0] = K[-1, -1] = 1
    w2, Q = np.linalg.eigh(K)
    return np.sqrt(np.maximum(w2, 0)), Q


def spring_size(p, T):
    """A such that the rms of x - y equals that of a mass between walls, 1 / sqrt(3)."""
    return T * (3 * gamma(3 / p) / gamma(1 / p))**(p / 2)


def job(args):
    """Averaged spectra per wavenumber: container velocity and relative velocity."""
    n, eps, s, p, seed, starts = args
    (w, Q), T = modes(n), energy_scale(eps, s)
    rng = np.random.default_rng([seed, n, p, int(1000 * s), int(1000 * eps)])
    A = spring_size(p, T) if p else 0.0
    hann = np.hanning(L)[:, None]
    P, R, count = 0, 0, 0
    for _ in range(starts):
        q = rng.normal(size=n) * np.sqrt(T) * np.where(w > 1e-6, 1 / np.maximum(w, 1e-6), 0)
        x, vx, vy = Q @ q, rng.normal(size=n) * np.sqrt(T), rng.normal(size=n) * np.sqrt(T / eps)
        z = (rng.gamma(1 / p, T / A, n)**(1 / p) * rng.choice([-1, 1], n)) if p else rng.uniform(-1, 1, n)
        out = run(x, vx, x - z, vy, eps, p, A, float(n == 1), 0.01, 20, 3 * L)
        for i in range(0, 2 * L + 1, L // 2):
            P = P + np.abs(np.fft.rfft(out[i:i + L, 0] @ Q * hann, axis=0))**2
            R = R + np.abs(np.fft.rfft(out[i:i + L, 1] @ Q * hann, axis=0))**2
            count += 1
    return P / count / T, R / count / T


# =============================================================================
# Peaks and the equivalent spring
# =============================================================================

def smooth(S, width=7):
    return np.convolve(S, np.ones(width) / width, 'same')


def visible(S, dip=2.0, floor=-15.0):
    """Frequencies of the peaks of a spectrum: at most 15 dB below the top, separated by a 2 dB dip."""
    k = (W > 0.03) & (W < 5)
    q = 10 * np.log10(smooth(S)[k] / smooth(S)[k].max() + 1e-12)
    return W[k][find_peaks(q, prominence=dip, height=floor)[0]]


def spring_branches(bare, eps, s):
    """Two branches of the chain whose masses are held by the equivalent linear spring."""
    kc = 3 * energy_scale(eps, s)
    b, c = np.asarray(bare)**2 + kc + kc / eps, np.asarray(bare)**2 * kc / eps
    root = np.sqrt(b**2 - 4 * c)
    return np.sqrt((b - root) / 2), np.sqrt((b + root) / 2)


# =============================================================================
# Figures
# =============================================================================

def draw(ax, x, S, vmin=-25):
    Z = np.array([smooth(q, 5) for q in S]).T
    k = (W > 0.03) & (W < 4)
    return ax.pcolormesh(x, W[k], 10 * np.log10(Z[k] / Z[k].max(0) + 1e-9), vmin=vmin, vmax=0,
                         cmap=cc.SEQUENTIAL, shading='nearest', rasterized=True)


def fig_one(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    place = np.linspace(0, len(S_MAP) - 1, 300)
    s = np.interp(place, np.arange(len(S_MAP)), S_MAP)
    for ax, i, title in ((axes[0], 0, 'Container'), (axes[1], 1, 'Internal mass, relative to the container')):
        im = draw(ax, np.arange(len(S_MAP)), [data[1, 0.3, q, 0][i][:, 0] for q in S_MAP])
        for branch in spring_branches(1.0, 0.3, s):
            ax.plot(place, branch, color=ORANGE, lw=1.6)
        ax.set_xticks(range(len(S_MAP)), [f'{q:g}' for q in S_MAP])
        ax.set(title=title, xlabel='Speed s', ylabel='ω / ω0', ylim=(0, 4))
    fig.colorbar(im, ax=axes[:2], label='dB, per speed', shrink=0.8)
    axes[0].legend(handles=[Line2D([], [], color=ORANGE, label='Equivalent spring')], loc='upper left')
    ax = axes[2]
    k = (W > 0.03) & (W < 4)
    one = [job((1, 0.3, 0.9, 0, seed, 1))[1][:, 0] for seed in (3, 4)]
    for S, color, name in ((one[0], '#84b9f3', 'One start'), (one[1], '#f9b48f', 'Another start'),
                           (data[1, 0.3, 0.9, 0][1][:, 0], DARK, 'Mean of all starts')):
        ax.plot(W[k], 10 * np.log10(S[k] / S[k].sum() + 1e-9), color=color, lw=2 if color == DARK else 1, label=name)
    ax.set(title='Internal mass at s = 0.9', xlabel='ω / ω0', ylabel='dB', ylim=(-60, 0))
    ax.legend()
    ax.grid(True)
    fig.suptitle('One container (ε = 0.3): spectrum without assuming periodic motion')
    cc.save(fig, out, '1_one_container.png')


def fig_chain(data, out):
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 15), sharex=True, sharey=True, layout='constrained')
    kappa = np.arange(1, N) / N
    fine = np.linspace(0.01, 1, 200)
    for row, (eps, i, name) in enumerate(((0.3, 0, 'container'), (0.3, 1, 'internal mass'),
                                          (1.0, 0, 'container'), (1.0, 1, 'internal mass'))):
        for col, (s, speed) in enumerate(((0.15, 'Low'), (0.52, 'Medium'), (1.5, 'High'))):
            ax = axes[row, col]
            S = data[N, eps, s, 0][i]
            im = draw(ax, kappa, S[:, 1:].T)
            for branch in spring_branches(2 * np.sin(fine * np.pi / 2), eps, s):
                ax.plot(fine, branch, color=ORANGE, lw=1.5)
            ax.set_title(f'{speed} speed s = {s:g}, ε = {eps:g}: {name}', fontsize=11)
            ax.set_ylim(0, 4)
    for ax in axes[-1]:
        ax.set_xlabel('κ / π')
    for ax in axes[:, 0]:
        ax.set_ylabel('ω / ω0')
    fig.colorbar(im, ax=axes, label='dB, per wavenumber', shrink=0.4)
    fig.legend(handles=[Line2D([], [], color=ORANGE, label='Two branches of the equivalent spring')], loc='outside lower center')
    fig.suptitle(f'Dispersion with irregular impacts (N = {N}, no fitted value)')
    cc.save(fig, out, '2_dispersion_branches.png')


def fig_count(data, out):
    fig, axes = plt.subplots(1, len(EPS), figsize=(16, 4.6), sharey=True, layout='constrained')
    for ax, eps in zip(axes, EPS):
        for x, s in enumerate(S_MAP):
            for j in range(1, N):
                n = len(visible(data[N, eps, s, 0][0][:, j]))
                ax.plot(x, j / N, 's', ms=4, color='#84b9f3' if n < 2 else ORANGE if n == 2 else INK)
        ax.set_xticks(range(len(S_MAP)), [f'{q:g}' for q in S_MAP], fontsize=8)
        ax.set(title=f'ε = {eps:g}', xlabel='Speed s')
    axes[0].set_ylabel('κ / π')
    fig.legend(handles=[Line2D([], [], ls='', marker='s', color=c, label=t) for c, t in
                        (('#84b9f3', 'One branch'), (ORANGE, 'Two branches'), (INK, 'More'))],
               loc='outside lower center', ncols=3)
    fig.suptitle('Branches visible in the container motion (peaks within 15 dB of the highest)')
    cc.save(fig, out, '3_number_of_branches.png')


def fig_nonlinear(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    ax = axes[0]
    fine = np.linspace(0.05, 2, 200)
    for n, m in zip(CHAINS, 'o^svDx'):
        w = modes(n)[0]
        js = [0] if n == 1 else range(1, n, max(1, n // 12))
        top = [W[W < 2.6][smooth(data[n, 0.3, S_MID, 0][0][:, j])[W < 2.6].argmax()] for j in js]
        ax.plot(w[list(js)], top, ls='', marker=m, ms=6, label=f'N = {n}')
    ax.plot(fine, fine, color=INK, ls='--', lw=1, label='No internal mass')
    ax.plot(fine, fine / np.sqrt(1.3), color=INK, ls=':', lw=1.4, label='Locked mass')
    ax.set(title=f'Main branch, s = {S_MID}, ε = 0.3', xlabel='Ω without internal mass / ω0', ylabel='ω / ω0')
    ax.legend(fontsize=9)
    ax = axes[1]
    k = (W > 0.03) & (W < 4)
    for p, color in ((2, ORANGE), (4, GREEN), (20, BLUE), (0, INK)):
        S = smooth(data[N, 0.3, S_MID, p][1][:, N // 3])[k]
        ax.plot(W[k], S / S.sum() / W[1], color=color, lw=1.6, label=f'Force ~ z^{p - 1}' if p else 'Impact')
    ax.set(title=f'Internal mass, κ = {N // 3 / N:.2f}π, same energy', xlabel='ω / ω0', ylabel='Spectral density')
    ax.legend()
    ax = axes[2]
    E = np.logspace(-2, 2, 100)
    for p, color in ((2, ORANGE), (4, GREEN), (6, '#84b9f3'), (20, BLUE)):
        ax.loglog(E, E**(0.5 - 1 / p), color=color, label=f'Force ~ z^{p - 1}: E^{0.5 - 1 / p:.2f}')
    ax.loglog(E, E**0.5, color=INK, lw=2, label='Impact: E^0.50')
    ax.set(title='Bouncing frequency of one mass (exact)', xlabel='Energy / reference', ylabel='Frequency / reference')
    ax.legend(fontsize=9)
    for ax in axes:
        ax.grid(True)
    fig.suptitle('Effect of chain length; can a polynomial spring replace the impact?')
    cc.save(fig, out, '4_length_and_polynomial.png')


def main():
    out = sc.result_dir('branches')
    os.makedirs(out, exist_ok=True)
    cases = {(N, e, s, 0): 16 for e in EPS for s in S_MAP}
    cases.update({(1, 0.3, s, 0): 160 for s in S_MAP})
    cases.update({(n, 0.3, S_MID, 0): max(16, 160 // n) for n in CHAINS})
    cases.update({(N, 0.3, s, p): 16 for p in (0,) + POWERS for s in (0.2, S_MID, 1.2)})
    parts = 4
    jobs = [(*c, seed, n // parts) for c, n in cases.items() for seed in range(parts)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        results = list(pool.map(job, jobs, chunksize=2))
    data, halves = {}, {}
    for i, c in enumerate(cases):
        r = results[parts * i:parts * (i + 1)]
        data[c] = [np.mean([q[a] for q in r], axis=0) for a in (0, 1)]
        halves[c] = [[np.mean([q[a] for q in r[h:h + 2]], axis=0) for a in (0, 1)] for h in (0, 2)]

    rows = []
    bare = modes(N)[0]
    for e in EPS:
        for s in S_MAP:
            for j in range(1, N):
                low, high = spring_branches(bare[j], e, s)
                P, R = (data[N, e, s, 0][a][:, j] for a in (0, 1))
                a, b = visible(P), visible(R)
                rows.append({'eps': e, 's': s, 'kappa_over_pi': j / N, 'no_mass': bare[j], 'spring_low': low,
                             'spring_high': high, 'n_container': len(a), 'n_internal': len(b),
                             'container_peaks': ' '.join(f'{q:.2f}' for q in a),
                             'internal_peaks': ' '.join(f'{q:.2f}' for q in b)})
    cc.write_csv(os.path.join(out, 'branches.csv'), rows)
    print('Share of wavenumbers with two (or more) visible branches, %')
    for name in ('container', 'internal'):
        for e in EPS:
            q = [[r[f'n_{name}'] for r in rows if r['eps'] == e and r['s'] == s] for s in S_MAP]
            print(f'  {name:9s} eps={e:g}: ' + '  '.join(f'{s:g}:{100 * np.mean(np.array(v) == 2):.0f}'
                  + (f'(+{100 * np.mean(np.array(v) > 2):.0f} more)' if max(v) > 2 else '') for s, v in zip(S_MAP, q)))
    print('Equivalent spring against simulation, internal mass, wavenumbers with two peaks: median error %')
    for e in EPS:
        q = [r for r in rows if r['eps'] == e and r['n_internal'] == 2]
        peaks = np.array([[float(v) for v in r['internal_peaks'].split()] for r in q])
        print(f'  eps={e:g}: lower', ' '.join(f"{100 * np.median([r['spring_low'] / a - 1 for r, a in zip(q, peaks[:, 0]) if r['s'] == s] or [np.nan]):+.0f}" for s in S_MAP),
              '| upper', ' '.join(f"{100 * np.median([r['spring_high'] / a - 1 for r, a in zip(q, peaks[:, 1]) if r['s'] == s] or [np.nan]):+.0f}" for s in S_MAP))

    print('Exact relation z/x = [(1+eps) w^2 - W^2] / (eps w^2): median error of the measured |z/x|, %')
    for e in EPS:
        for s in (0.15, S_MID, 1.5):
            P, R = data[N, e, s, 0]
            k = (W > 0.3) & (W < 3)
            err = []
            for j in range(1, N):
                exact = np.abs((1 + e) * W[k]**2 - bare[j]**2) / (e * W[k]**2)
                far = exact > 0.3                                   # next to the zero the window smears the ratio
                err.append(np.abs(np.sqrt(R[k, j] / P[k, j]) / exact - 1)[far])
            print(f'  eps={e:g} s={s:g}: {100 * np.median(np.concatenate(err)):.1f}')

    share = lambda S: smooth(S, 15)[(W > 0.03) & (W < 5)] / S[(W > 0.03) & (W < 5)].sum()
    distance = []
    for s in (0.2, S_MID, 1.2):
        for p in POWERS + (0,):
            row = {'s': s, 'force_power': p - 1 if p else 'impact'}
            for a, name in ((0, 'container'), (1, 'internal')):
                if p:
                    pair = data[N, 0.3, s, p][a], data[N, 0.3, s, 0][a]
                else:                                               # two halves of the same case: noise
                    pair = halves[N, 0.3, s, 0][0][a], halves[N, 0.3, s, 0][1][a]
                row[f'difference_{name}_%'] = 50 * np.mean([np.abs(share(pair[0][:, j]) - share(pair[1][:, j])).sum() for j in range(1, N)])
            distance.append(row)
            print('  polynomial', row)
    cc.write_csv(os.path.join(out, 'polynomial.csv'), distance)
    fig_one(data, out)
    fig_chain(data, out)
    fig_count(data, out)
    fig_nonlinear(data, out)


if __name__ == '__main__':
    main()
