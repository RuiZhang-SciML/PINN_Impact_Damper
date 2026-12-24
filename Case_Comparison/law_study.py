"""
law_study.py
------------
The law of the irregular impact chain, proved in THEORY.md (part 3), against a parametric study. Nothing is fitted.

    w^4 - w^2 (W^2 + 3 s^2) + 3 s^2 W^2 / (1 + eps) = 0,     W = 2 sin(kappa/2)

  0. algebra of the proof (sympy)
  1. exact part: frequencies from the averages <velocity velocity> and <displacement displacement> of each wave
  2. peaks of the spectra, eps = 0.1 to 3, s = 0.1 to 3, all wavelengths: one curve, product rule, error map.
     The container shows one sharp line; the other branch is a broad hump of the relative motion on the other side of the
     exact line W / sqrt(1 + eps)
  3. other starts (energy only in the containers, or only in the masses), chain length, time step
  4. sensitivity of both branches to k, m, mu, D and the energy

Units k = m = D = 1.
Run from the repository root (needs numba, sympy):
    python Case_Comparison/law_study.py
Output (Results_Case_Comparison/law_study/): one figure, printed tables
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

import branches as br
import compare_cases as cc
import solve_cases as sc
from compare_cases import INK, plt

EPS = (0.1, 0.3, 1.0, 3.0)
SPEEDS = (0.1, 0.2, 0.4, 0.8, 1.5, 3.0)
SPAN, WINDOWS = 400, 2                                            # time per spectrum, spectra per start
DF = 2 * np.pi / SPAN
COLORS = ['#0e3d7e', '#257de0', '#6aabf1', '#00b894', '#f47230', '#b23a8f']


def law(W, eps, s):
    b, c = W**2 + 3 * s * s, 3 * s * s * W**2 / (1 + eps)
    root = np.sqrt(b * b - 4 * c)
    return np.sqrt(2 * c / (b + root)), np.sqrt((b + root) / 2)


def output_step(s):
    return 0.2 if s < 1 else 0.05                                 # fast masses need a finer output


def algebra():
    import sympy as sp
    W, s, e, w2 = sp.symbols('W s epsilon w2', positive=True)
    T = e / (1 + e) * s**2                                        # energy unit
    U = sp.diag(T / W**2, sp.Rational(1, 3))                      # <displacements>: container, relative
    V = sp.Matrix([[T, T], [T, s**2]])                            # <velocities>
    poly = sp.expand(sp.simplify((V * U.inv() - w2 * sp.eye(2)).det()))
    target = w2**2 - w2 * (W**2 + 3 * s**2) + 3 * s**2 * W**2 / (1 + e)
    print('0. determinant equals the law:', sp.simplify(poly - target) == 0,
          '; value on the locked line:', sp.factor(sp.simplify(target.subs(w2, W**2 / (1 + e)))))


# =============================================================================
# Simulation
# =============================================================================

def start(rng, n, eps, s, kind):
    (w, Q), T = br.modes(n), br.energy_scale(eps, s)
    x = Q @ (rng.normal(size=n) * np.sqrt(T) * np.where(w > 1e-6, 1 / np.maximum(w, 1e-6), 0))
    vx, z, vy = rng.normal(size=n) * np.sqrt(T), rng.uniform(-1, 1, n), rng.normal(size=n) * np.sqrt(T / eps)
    if kind == 'containers':                                      # same total energy, 3 n T / 2
        x, vx, vy = x * np.sqrt(1.5), vx * np.sqrt(1.5), np.zeros(n)
    elif kind == 'masses':
        x, vx, vy = np.zeros(n), np.zeros(n), rng.choice([-1, 1], n) * np.sqrt(3 * T / eps)
    return x, vx, x - z, vy


def job(args):
    """Averages and spectra of every wave; the time `wait` is dropped first."""
    n, eps, s, kind, wait, starts, dt, seed = args
    rng, Q = np.random.default_rng([seed, n, int(1000 * eps), int(1000 * s)]), br.modes(n)[1]
    every, length = int(round(output_step(s) / dt)), int(round(SPAN / output_step(s)))
    hann, block = np.hanning(length)[:, None], int(round(2 / output_step(s)))
    P, R, V, U, w2 = 0, 0, 0, 0, 0
    for _ in range(starts):
        state = start(rng, n, eps, s, kind)
        if wait:
            br.run(*state, eps, 0, 0.0, 0.0, dt, every, int(round(wait / output_step(s))))
        rows = []
        for _ in range(length * WINDOWS // block):
            rows.append(br.run(*state, eps, 0, 0.0, 0.0, dt, every, block))
            X, Z = state[0] @ Q, (state[0] - state[2]) @ Q
            A, B = state[1] @ Q, (state[1] - state[3]) @ Q
            U, V = U + np.array([X * X, X * Z, Z * Z]), V + np.array([A * A, A * B, B * B])
        out = np.concatenate(rows)
        for i in range(WINDOWS):
            part = out[i * length:(i + 1) * length]
            P = P + np.abs(np.fft.rfft(part[:, 0] @ Q * hann, axis=0))**2
            R = R + np.abs(np.fft.rfft(part[:, 1] @ Q * hann, axis=0))**2
        w2 += (out[:, 1]**2).mean() / starts
    m = starts * (length * WINDOWS // block)
    return P[:900], R[:900], V / m, U / m, w2


def collect(results):
    return [np.mean([r[i] for r in results], axis=0) for i in range(5)]


def moments(V, U):
    """Frequencies from the averages: eigenvalues of <vv> <uu>^-1, wave by wave."""
    out = []
    for v, u in zip(V.T[1:], U.T[1:]):
        w = np.linalg.eigvals(np.array([[v[0], v[1]], [v[1], v[2]]]) @ np.linalg.inv(np.array([[u[0], u[1]], [u[1], u[2]]])))
        out.append(np.sqrt(np.sort(np.maximum(w.real, 0))))
    return np.array(out).T


def hump(p, f, low, high):
    """Highest point between two frequencies after averaging over +-15 %; nan if it is only the edge of the range."""
    k = np.where((f > low) & (f < high))[0]
    if len(k) < 5:
        return np.nan
    p, f = p[k], f[k]
    c = np.r_[0, np.cumsum(p)]
    i, j = np.searchsorted(f, f / 1.15), np.searchsorted(f, f * 1.15, side='right')
    q = (c[j] - c[i]) / (j - i)
    m = int(q.argmax())
    return f[m] if 0 < m < len(q) - 1 else np.nan


def peaks(P, R, eps):
    """Sharp line from the container, the other branch from the relative motion on the other side of the locked line.

    Returns the container peak, lower branch, upper branch, and whether the sharp line is the lower one."""
    n, f, out = P.shape[1], np.arange(len(P)) * DF, []
    for j in range(1, n):
        W = br.modes(n)[0][j]
        lock = W / np.sqrt(1 + eps)
        q = np.convolve(P[:, j], np.ones(3) / 3, 'same')
        i = int(q[3:-3].argmax()) + 3
        a, b, c = np.log(q[i - 1:i + 2])
        sharp = f[i] + (DF * 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0)
        below = sharp < (lock + W) / 2                            # the law has no branch between lock and W
        other = hump(R[:, j], f, lock, 12) if below else hump(R[:, j], f, 0.02, lock)
        out.append((sharp, sharp if below else other, other if below else sharp, below))
    return np.array(out, float).T


def errors(v, lo, hi):
    """Median error of the sharp and of the broad branch."""
    below = v[3] > 0
    sharp, broad = np.where(below, v[1] / lo, v[2] / hi), np.where(below, v[2] / hi, v[1] / lo)
    return 100 * np.nanmedian(np.abs(sharp - 1)), 100 * np.nanmedian(np.abs(broad - 1)), np.nanmedian(broad)


def middle(a, b):
    return 100 * np.nanmedian(np.abs(a / b - 1))


def main():
    algebra()
    out = sc.result_dir('law_study')
    os.makedirs(out, exist_ok=True)
    grid = [(50, e, s, 'equal', 0, 3, 0.01 if s < 1 else 0.005) for e in EPS for s in SPEEDS]
    starts = [(50, e, 0.5, kind, 1000, 3, 0.01) for e in (0.3, 1.0) for kind in ('equal', 'containers', 'masses')]
    sizes = [(n, 0.3, 0.5, 'equal', 0, max(3, 150 // n), 0.01) for n in (2, 5, 10, 20, 100)] + [(50, 0.3, 0.5, 'equal', 0, 3, dt) for dt in (0.02, 0.01, 0.005)]
    base = (0.5, 0.5)
    shift = [(50, base[0] * a, base[1] * b, 'equal', 0, 8, 0.01) for a, b in ((1.3, 1), (1 / 1.3, 1), (1, 1.3), (1, 1 / 1.3))]
    cases, reps = grid + starts + sizes + shift, 8
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        r = list(pool.map(job, [(*c, k) for c in cases for k in range(reps)]))
    data = {c: collect(r[reps * i:reps * i + reps]) for i, c in enumerate(cases)}
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), layout='constrained')

    print('1, 2. Median error of the law in %: averages lower, upper | sharp, broad branch | broad / law, waves found')
    error = np.zeros((2, len(EPS), len(SPEEDS)))
    x = np.geomspace(0.05, 200, 400)
    for a, e in ((axes[0, 0], 0.3), (axes[0, 1], 1.0)):
        lo, hi = law(1.0, e, x / np.sqrt(3))
        a.loglog(x, lo, color=INK, lw=2, label='Law')
        a.loglog(x, hi, color=INK, lw=2)
        a.axhline(1 / np.sqrt(1 + e), color='#8a8a8a', ls=':', label='Exact separating line')
    ax = axes[0, 2]
    ax.loglog([1e-3, 20], [1e-3, 20], color=INK, lw=1.5, label='Law')
    for c in grid:
        (n, e, s, *_), (P, R, V, U, w2) = c, data[c]
        W = br.modes(n)[0][1:]
        lo, hi = law(W, e, s)
        m, v = moments(V, U), peaks(P, R, e)
        i, j = EPS.index(e), SPEEDS.index(s)
        *error[:, i, j], ratio = errors(v, lo, hi)
        print(f'   eps={e:g} s={s:g}: {middle(m[0], lo):5.1f} {middle(m[1], hi):5.1f} | {error[0, i, j]:5.1f} {error[1, i, j]:5.1f} | {ratio:.2f} {np.isfinite(v[1] * v[2]).sum()}')
        if e in (0.3, 1.0):
            a = axes[0, 0] if e == 0.3 else axes[0, 1]
            a.loglog(np.sqrt(3) * s / W, v[1] / W, '^', ms=4, mfc='none', color=COLORS[j], label=f's = {s:g}')
            a.loglog(np.sqrt(3) * s / W, v[2] / W, 's', ms=4, mfc='none', color=COLORS[j])
        ax.loglog(np.sqrt(3 / (1 + e)) * s * W, v[1] * v[2], 'o^sD'[i], ms=4, mfc='none', color=COLORS[i + (i > 1)], label=f'ε = {e:g}' if j == 0 else None)
    for a, e in ((axes[0, 0], 0.3), (axes[0, 1], 1.0)):
        a.set(title=f'{"AB"[e == 1]}. All speeds and wavelengths on one curve, ε = {e:g}', xlabel='√3 s / Ω  (bouncing against wave frequency)', ylabel='ω / Ω', xlim=(0.07, 60), ylim=(0.05, 60))
        a.legend(fontsize=8)
    ax.set(title='C. Product of the two branches (sum rule 1/2)', xlabel='√3 s Ω / √(1+ε)', ylabel='ω₊ ω₋', xlim=(5e-3, 12), ylim=(5e-3, 12))
    ax.legend()

    ax = axes[1, 0]
    im = ax.imshow(np.maximum(*error), cmap=cc.SEQUENTIAL, vmin=0, vmax=40, aspect='auto', origin='lower')
    for i in range(len(EPS)):
        for j in range(len(SPEEDS)):
            ax.text(j, i, f'{error[0, i, j]:.0f} / {error[1, i, j]:.0f}', ha='center', va='center', color='white' if max(error[:, i, j]) > 24 else INK)
    ax.set(title='D. Error of the law, sharp / broad branch, %', xlabel='Speed s', ylabel='Mass ratio ε', xticks=range(len(SPEEDS)), yticks=range(len(EPS)))
    ax.set_xticklabels([f'{s:g}' for s in SPEEDS])
    ax.set_yticklabels([f'{e:g}' for e in EPS])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label='Larger of the two errors, %')

    print('3. Starts, chain length, time step (law with the measured speed): speed | averages lower, upper | sharp, broad branch')
    ax, bars = axes[1, 1], []
    for c in starts + sizes:
        (n, e, s, kind, _, _, dt), (P, R, V, U, w2) = c, data[c]
        got = np.sqrt(w2)
        lo, hi = law(br.modes(n)[0][1:], e, got)
        m, v = moments(V, U), peaks(P, R, e)
        row = middle(m[0], lo), middle(m[1], hi), *errors(v, lo, hi)[:2]
        print(f'   eps={e:g} start={kind:10s} N={n:3d} dt={dt:g}: {got:.3f} |', ' '.join(f'{q:5.1f}' for q in row))
        if c in sizes[:5] or c == sizes[6]:
            bars.append((n, row[2], row[3]))
    bars.sort()
    k = np.arange(len(bars))
    ax.plot(k, [b[2] for b in bars], '^-', color=COLORS[4], label='Broad branch')
    ax.plot(k, [b[1] for b in bars], 's-', color=COLORS[1], label='Sharp branch')
    ax.set(title='E. Chain length, ε = 0.3, s = 0.5', xlabel='Number of containers', ylabel='Error of the law, %', ylim=(0, None), xticks=k)
    ax.set_xticklabels([b[0] for b in bars])
    ax.legend()

    print('4. Percent change of the frequency per percent change of a parameter, waves near 0.5 pi: law, simulation')
    W = br.modes(50)[0][1:]
    near = slice(18, 31)
    (e, s), step = base, 2 * np.log(1.3)
    names = ['k', 'm', 'μ', 'D', 'Energy']

    def sensitivity(source):
        # w = sqrt(k/m) g(eps, s), eps = mu/m, s^2 = E (m + mu) / (mu D^2 k): the energy E per degree of freedom is kept
        de, ds = (np.nanmedian(np.log(source[i] / source[i + 1]), axis=1) / step for i in (0, 2))
        up = 1 / (1 + e)
        return np.array([0.5 - ds / 2, -0.5 - de + ds / 2 * up, de - ds / 2 * up, -ds, ds / 2])

    raw = [r[reps * cases.index(c):reps * cases.index(c) + reps] for c in shift]
    part = [sensitivity([peaks(*collect([q for n, q in enumerate(x) if n % 4 != g])[:2], c[1])[1:3, near] for x, c in zip(raw, shift)]) for g in range(4)]
    table = {'law': sensitivity([np.array(law(W, c[1], c[2]))[:, near] for c in shift]),
             'simulation': sensitivity([peaks(*data[c][:2], c[1])[1:3, near] for c in shift])}
    spread = np.sqrt(3 / 4 * np.sum((np.array(part) - np.mean(part, axis=0))**2, axis=0))
    ax = axes[1, 2]
    for name, v in table.items():
        print(f'   {name:10s}', ' '.join(f'{a}: {b[0]:+.2f} {b[1]:+.2f};' for a, b in zip(names, v)))
    print('   +-        ', ' '.join(f'{a}: {b[0]:.2f} {b[1]:.2f};' for a, b in zip(names, spread)))
    for b, (color, label) in enumerate(((COLORS[4], 'lower'), (COLORS[1], 'upper'))):
        place = np.arange(5) + (b - 0.5) * 0.36
        ax.bar(place, table['law'][:, b], 0.32, color=color, alpha=0.45, label=f'Law, {label} branch')
        ax.errorbar(place, table['simulation'][:, b], 2 * spread[:, b], fmt='o', ms=7, mfc='white', mew=2, color=color, capsize=3, label=f'Simulation, {label}')
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(title='F. Sensitivity near κ = 0.5π, ε = 0.5, s = 0.5', ylabel='% change of ω per 1 % change', xticks=range(5))
    ax.set_xticklabels(names)
    ax.legend(fontsize=8)
    for ax in (*axes[0], axes[1, 1], axes[1, 2]):
        ax.grid(True)
    fig.suptitle('One law for the irregular impact chain: parametric study, nothing fitted')
    cc.save(fig, out, 'law.png')


if __name__ == '__main__':
    main()
