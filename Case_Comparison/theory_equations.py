"""
theory_equations.py
-------------------
Tests of the closed equations in THEORY.md, sections 9 to 13. Nothing is fitted.

  A. time between impacts          p(t) = 4 / (s^2 t^3) exp(-2 / (s t)^2)
  B. wave decay along the chain    4 sin^2(kappa/2) = (1+eps) w^2 / (1 - eps w^2 G(w)),  kappa complex
  C. rational response             G without special functions (memory of the impacts)
  D. energy loss                   s(t) = s0 / (1 + t/tau); a wave leaves its masses at t* = tau (sqrt(3) s0/W - 1)

Units k = m = D = 1, N = 50.
Run from the repository root (needs numba):
    python Case_Comparison/theory_equations.py
Output (Results_Case_Comparison/theory_equations/): one figure, printed tables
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
from compare_cases import INK, plt

N, EPS = 50, 0.3
SPEEDS = pc.SPEEDS
DT, KEEP = 0.2, 2000                      # output step; longest delay (time 400)
ETA = 0.02                                # exp(-ETA t): spectra at the complex frequency w + i ETA
GAMMA = np.sqrt(8 / np.pi)                # starting rate of the loss of order / s
ZERO = 0.26327                            # Im G = ZERO w / s^3 for w -> 0
LOSS = dict(eps=1.0, s0=1.2, r=0.98)
WINDOW, HOP, FRAMES = 400, 200, 24        # time 80 and 40
ORANGE, BLUE, GREEN = '#f47230', '#257de0', '#00b894'


# =============================================================================
# Equations
# =============================================================================

def memory_constants():
    """M(w)/s = GAMMA + m0/(a - iu) + m1/(a - iu)^2, u = w/s; three conditions fix m0, m1, a."""
    m0 = GAMMA**2 - 3                                        # no t^2 term in the correlation
    rest = 9 * ZERO - GAMMA                                  # exact slow limit of free flights
    a = (2 * m0 + np.sqrt(4 * m0**2 + 4 * rest * GAMMA**3)) / (2 * rest)
    return m0, GAMMA**3 + a * m0, a                          # no t^3 term


def rational(w, s):
    m0, m1, a = memory_constants()
    u = w / s
    M = GAMMA + m0 / (a - 1j * u) + m1 / (a - 1j * u)**2
    return 1 / (s * s * (3 - u * u - 1j * u * M))


def dashpot(w, s):
    return 1 / (3 * s * s - w * w - 1j * GAMMA * s * w)


def kinetic(w, s):
    return gas.response(w + 0j, s)


MODELS = {'dashpot': dashpot, 'rational': rational, 'kinetic': kinetic}


def wave(w, eps, G):
    """Complex wavenumber of a wave with real frequency w; the imaginary part is the decay per container."""
    k = 2 * np.arcsin(np.sqrt((1 + eps) * w**2 / (1 - eps * w**2 * G) + 0j) / 2)
    return np.where(k.real < 0, -k, k)


def wavenumber(w, eps, s, model):
    return wave(w, eps, MODELS[model](w, s))


def spectra(w, bare, eps, s, model):
    A = eps / (1 + eps) * MODELS[model](w, s) - 1 / ((1 + eps) * w**2)
    S = w * np.imag(A / (1 + bare**2 * A))
    return S, S * (((1 + eps) * w**2 - bare**2) / (eps * w**2))**2


# =============================================================================
# Simulation
# =============================================================================

def start(rng, eps, s):
    (w, Q), T = br.modes(N), br.energy_scale(eps, s)
    q = rng.normal(size=N) * np.sqrt(T) * np.where(w > 1e-6, 1 / np.maximum(w, 1e-6), 0)
    x = Q @ q
    return x, rng.normal(size=N) * np.sqrt(T), x - rng.uniform(-1, 1, N), rng.normal(size=N) * np.sqrt(T / eps)


def order(args):
    """Correlation in time of the container velocity for every wavenumber, divided by T."""
    eps, s, seed, starts = args
    rng = np.random.default_rng([seed, int(1000 * s), 77])
    Q, L = br.modes(N)[1], 10000
    C = 0
    for _ in range(starts):
        x, vx, y, vy = start(rng, eps, s)
        q = br.run(x, vx, y, vy, eps, 0, 0.0, 0.0, 0.01, 20, L)[:, 0] @ Q
        F = np.fft.rfft(q, 2 * L, axis=0)
        C = C + np.fft.irfft(np.abs(F)**2, axis=0)[:KEEP] / (L - np.arange(KEEP))[:, None]
    return C / starts / br.energy_scale(eps, s)


def flights(args):
    """Times between impacts, from the jumps of the relative velocity on a fine output grid."""
    eps, s, seed = args
    rng = np.random.default_rng([seed, int(1000 * s), 78])
    step, out = 0.01, []
    x, vx, y, vy = start(rng, eps, s)
    rows = int(120 / s / step)
    w = br.run(x, vx, y, vy, eps, 0, 0.0, 0.0, step, 1, rows)[:, 1]
    jump = np.abs(np.diff(w, axis=0))
    # an impact reverses w: jump = 2|w|; the smooth forces (rms acceleration below 1.5 s) change w far less
    hit = (w[1:] * w[:-1] < 0) & (jump > 8 * s * step)
    for i in range(N):
        out.append(np.diff(np.flatnonzero(hit[:, i])) * step)
    return np.concatenate(out), hit.sum() / (N * rows * step)


def lossy(args):
    """Spectra in moving time windows of a chain that loses energy, and the rms relative speed."""
    seed, starts = args
    eps, s0, r = LOSS.values()
    rng = np.random.default_rng([seed, 79])
    Q, hann = br.modes(N)[1], np.hanning(WINDOW)[:, None]
    P, R, S2 = 0, 0, 0
    for _ in range(starts):
        out = br.run(*start(rng, eps, s0), eps, 0, 0.0, 0.0, 0.01, 20, WINDOW + HOP * (FRAMES - 1), r)
        parts = [out[HOP * f:HOP * f + WINDOW] for f in range(FRAMES)]
        P = P + np.array([np.abs(np.fft.rfft(q[:, 0] @ Q * hann, 2000, axis=0))**2 for q in parts])
        R = R + np.array([np.abs(np.fft.rfft(q[:, 1] @ Q * hann, 2000, axis=0))**2 for q in parts])
        S2 = S2 + np.array([(q[:, 1]**2).mean() for q in parts])
    return P / starts, R / starts, S2 / starts


# =============================================================================
# Main
# =============================================================================

def measured_wavenumber(C, w):
    """
    Response of all containers to a small harmonic force on container 1. For equal sharing it follows
    from the undisturbed motion: Y_n(w) = integral of <v_n(t) v_1(0)> exp(iwt) dt / T.
    Each inner container then obeys Y_(n-1) + Y_(n+1) = 2 cos(kappa) Y_n. The finite record needs a
    factor exp(-ETA t), that is the frequency z = w + i ETA; G(z) follows from kappa(z), and since G is
    smooth over ETA it gives kappa at the real frequency w.
    """
    Q, t = br.modes(N)[1], np.arange(KEEP) * DT
    weight = DT * np.exp(-ETA * t)
    weight[0] /= 2
    Y = (np.exp(1j * np.outer(w, t)) * weight) @ C @ (Q * Q[0]).T
    size = np.abs(Y)
    k = np.zeros(len(w), complex)
    for i in range(len(w)):
        good = [n for n in range(1, N - 1) if size[i, n] > 0.05 * size[i, 0]]
        good = [n for j, n in enumerate(good) if n == j + 1] or [1]
        n = np.array(good)
        k[i] = np.arccos(np.sum(np.conj(Y[i, n]) * (Y[i, n - 1] + Y[i, n + 1])) / np.sum(size[i, n]**2) / 2)
    z = w + 1j * ETA
    G = (1 - (1 + EPS) * z**2 / (4 * np.sin(k / 2)**2)) / (EPS * z**2)
    return wave(w, EPS, G)


def main(form='rational'):
    """form: response drawn next to the kinetic one, 'rational' or 'dashpot' (used in the paper)."""
    out = sc.result_dir('theory_equations')
    os.makedirs(out, exist_ok=True)
    speeds = [s for s, _ in SPEEDS]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        a = pool.map(flights, [(EPS, s, seed) for s in speeds for seed in range(4)])
        b = pool.map(order, [(EPS, s, seed, 6) for s in speeds for seed in range(8)])
        c = pool.map(br.job, [(N, e, s, 0, seed + 50, 6) for e in (0.3, 1.0) for s in speeds for seed in range(8)])
        d = pool.map(lossy, [(seed, 12) for seed in range(8)])
        a, b, c, d = list(a), list(b), list(c), list(d)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5), layout='constrained')

    print('A. Time between impacts: rate / [s/sqrt(2 pi)], median * s (formula %.3f), largest gap between the distributions'
          % np.sqrt(2 / np.log(2)))
    ax = axes[0, 0]
    u = np.linspace(0.3, 8, 400)
    ax.plot(u, 4 / u**3 * np.exp(-2 / u**2), color=ORANGE, lw=2.5, label='Formula')
    for i, (s, color) in enumerate(zip(speeds, (GREEN, INK, BLUE))):
        t = np.sort(np.concatenate([q[0] for q in a[4 * i:4 * i + 4]])) * s
        rate = np.mean([q[1] for q in a[4 * i:4 * i + 4]]) / (s / np.sqrt(2 * np.pi))
        gap = np.abs(np.arange(len(t)) / len(t) - np.exp(-2 / t**2)).max()
        print(f'  s={s:g}: {rate:.3f}  {np.median(t):.3f}  {gap:.3f}  ({len(t)} flights)')
        h, e = np.histogram(t, np.linspace(0, 8, 60))
        ax.step(e[1:], h / len(t) / np.diff(e), where='pre', color=color, lw=1.3, label=f'Simulation s = {s:g}')
    ax.set(title='A. Time between impacts', xlabel='σ t / D', ylabel='Probability density', xlim=(0, 8))
    ax.legend()

    print('B. Decay per container Im(kappa) and Re(kappa), eps = 0.3: median error % (dashpot, rational, kinetic)')
    for i, (s, name) in enumerate(SPEEDS):
        w = np.linspace(0.3, 1.9, 65)
        C = np.mean(b[8 * i:8 * i + 8], axis=0)
        k = measured_wavenumber(C, w)
        halves = [measured_wavenumber(np.mean(b[8 * i + h:8 * i + h + 4], axis=0), w) for h in (0, 4)]
        spread = np.abs(halves[0].imag - halves[1].imag) / 2
        ok = (np.convolve(spread, np.ones(5) / 5, 'same') < 0.2 * k.imag) & (k.real < 0.95 * np.pi)
        noise = 100 * np.median((spread / k.imag)[ok])
        text = []
        for m in MODELS:
            q = wavenumber(w, EPS, s, m)
            text.append(f'{m} {100 * np.median(np.abs(q.imag / k.imag - 1)[ok]):.0f} / {100 * np.median(np.abs(q.real / k.real - 1)[ok]):.1f}')
        print(f'  s={s:g} ({ok.sum()} frequencies, noise {noise:.0f} %):', ', '.join(text))
        ax = axes[0, 1]
        color = (GREEN, INK, BLUE)[i]
        ax.semilogy(w[ok], k.imag[ok], 'o', ms=4, mfc='none', color=color, label=f'Simulation s = {s:g}')
        ax.semilogy(w, wavenumber(w, EPS, s, 'kinetic').imag, color=color, lw=1.8)
        ax.semilogy(w, wavenumber(w, EPS, s, form).imag, color=color, lw=1.2, ls='--')
        for lo, hi in ((0.3, 0.7), (0.7, 1.1), (1.1, 1.5), (1.5, 1.91)):
            part = ok & (w >= lo) & (w < hi)
            if part.any():
                print(f'     w {lo}-{hi}: theory/simulation of Im', *(f"{m} {np.median(wavenumber(w, EPS, s, m).imag[part] / k.imag[part]):.2f}" for m in MODELS))
    ax.set(title='B. Decay per container (solid: kinetic, dashed: ' + form + ')', xlabel='ω / ω0', ylabel='Im κ', ylim=(3e-4, 3))
    ax.legend()
    g = lambda s, w: wavenumber(np.array([w]), EPS, s, 'rational').imag[0]
    be = EPS / (1 + EPS)
    print('   limits / equation: slow', round(be * np.sqrt(2 / np.pi) * 0.01 / np.sqrt(1 - 0.25) / g(0.01, 1.0), 3),
          'fast', round(0.5 * ZERO * EPS * np.sqrt(1 + EPS) * 0.3**4 / 3.0**3 / g(3.0, 0.3), 3))

    print('C. Constants m0, m1, a:', np.round(memory_constants(), 4))
    u = np.linspace(0.01, 12, 3000)
    M = 1j * (1 / rational(u, 1.0) - 3 + u * u) / u
    print('   Re M > 0 everywhere:', bool((M.real > 0).all()), '| largest |G - kinetic| / max|kinetic|:',
          *(f'{m} {np.abs(MODELS[m](u, 1.0) - kinetic(u, 1.0)).max() / np.abs(kinetic(u, 1.0)).max():.3f}' for m in ('dashpot', 'rational')))
    ax = axes[0, 2]
    for m, color, style in (('dashpot', GREEN, '-'), ('kinetic', INK, '-'), ('rational', ORANGE, '--')):
        ax.plot(u, u * MODELS[m](u, 1.0).imag, color=color, ls=style, lw=2, label={'dashpot': 'Spring + dashpot', 'kinetic': 'Kinetic (special functions)', 'rational': 'Rational'}[m])
    ax.set(title='C. Spectrum of one bouncing mass', xlabel='ω D / σ', ylabel='ω Im G', xlim=(0, 8), ylim=(0, None))
    ax.legend()
    W, bare = br.W, br.modes(N)[0][1:]
    k = (W > 0.05) & (W < 5)
    share = lambda S: br.smooth(S, 15)[k] / S[k].sum()
    print('   Curves: median error % container, lower, upper; spectrum at wrong frequency % container, relative')
    w = np.maximum(W, 1e-3)
    for i, (e, s) in enumerate([(e, s) for e in (0.3, 1.0) for s in speeds]):
        P, R = (np.mean([q[j] for q in c[8 * i:8 * i + 8]], axis=0) for j in (0, 1))
        sim = np.array([pc.pick(P[:, j], R[:, j]) for j in range(1, N)]).T
        for m in MODELS:
            t = [spectra(w, q, e, s, m) for q in bare]
            for q in t:
                q[1][0] = 0
            th = np.array([pc.pick(*q) for q in t]).T
            err = [100 * np.nanmedian(np.abs(th[j] / sim[j] - 1)) for j in range(3)]
            wrong = [np.mean([50 * np.abs(share(t[j - 1][n]) - share(S[:, j])).sum() for j in range(5, N)]) for n, S in enumerate((P, R))]
            print(f'   eps={e:g} s={s:g} {m:8s}', ' '.join(f'{v:5.1f}' for v in err + wrong))

    eps, s0, r = LOSS.values()
    tau = 3 * np.sqrt(2 * np.pi) / ((1 - r * r) * s0)
    P, R, S2 = (np.mean([q[j] for q in d], axis=0) for j in range(3))
    t = (np.arange(FRAMES) * HOP + WINDOW / 2) * DT
    s_sim, s_th = np.sqrt(S2), s0 / (1 + t / tau)
    print(f'D. Loss r = {r}, eps = {eps}: tau = {tau:.0f}; s simulation / formula', np.round((s_sim / s_th)[::4], 3))
    ax = axes[1, 0]
    ax.plot(t, s_sim, 'o', ms=5, mfc='none', color=INK, label='Simulation')
    ax.plot(t, s_th, color=ORANGE, lw=2, label='Formula')
    ax.set(title='D. Speed of the masses with loss', xlabel='ω0 t', ylabel='s', ylim=(0, None))
    ax.legend()
    ax = axes[1, 1]
    band = (W > 0.1) & (W < 3)
    peak = lambda S: W[band][br.smooth(S, 9)[band].argmax()]
    for j, color in ((12, GREEN), (18, BLUE), (30, INK)):
        O = bare[j - 1]
        got = np.array([peak(P[f, :, j]) for f in range(FRAMES)])
        th = np.array([peak(spectra(w, O, eps, s, form)[0]) for s in s_th])
        star = tau * (np.sqrt(3) * s0 / O - 1)
        at = t[np.argmax(got > O * (1 + 1 / np.sqrt(1 + eps)) / 2)]
        print(f'   sqrt(3) s / W when the simulation switches (theory 1): {np.sqrt(3) * np.interp(at - HOP * DT / 2, t, s_sim) / O:.2f}; time at which sqrt(3) s_sim = W: {np.interp(-O, -np.sqrt(3) * s_sim, t):.0f}')
        middle = O * (1 + 1 / np.sqrt(1 + eps)) / 2
        print(f'   kappa={j / N:.2f}pi: container peak, median error {100 * np.median(np.abs(th / got - 1)):.1f} %, 90 % below '
              f'{100 * np.percentile(np.abs(th / got - 1), 90):.0f} %; t* = {star:.0f}, simulation passes the middle at '
              f'{t[np.argmax(got > middle)] if (got > middle).any() else np.nan:.0f}, theory peak at {t[np.argmax(th > middle)] if (th > middle).any() else np.nan:.0f}')
        ax.plot(t, got / O, 'o', ms=5, mfc='none', color=color, label=f'κ = {j / N:.2f}π')
        ax.plot(t, th / O, color=color, lw=1.6)
        ax.axvline(star, color=color, ls=':', lw=1.4)
    ax.axhline(1, color='#999', lw=0.8)
    ax.axhline(1 / np.sqrt(1 + eps), color='#999', lw=0.8)
    ax.set(title='D. Container frequency climbs to the bare chain\n(lines: theory, dotted: t*)', xlabel='ω0 t', ylabel='ω / Ω', ylim=(0.6, 1.7))
    ax.legend()
    ax = axes[1, 2]
    for f, color in ((0, BLUE), (6, GREEN), (20, INK)):
        v = np.array([pc.pick(P[f, :, j], R[f, :, j]) for j in range(1, N)]).T
        lo, hi = pc.spring(bare, eps, 3 * br.energy_scale(eps, s_th[f]))
        lo2, hi2 = pc.spring(bare, eps, 3 * br.energy_scale(eps, s_sim[f]))
        print(f'   t={t[f]:.0f}: with the simulated s, lower {100 * np.nanmedian(np.abs(lo2 / v[1] - 1)):.1f} %, upper {100 * np.nanmedian(np.abs(hi2 / v[2] - 1)):.1f} %')
        ax.plot(np.arange(1, N) / N, v[1], '^', ms=4, mfc='none', color=color)
        ax.plot(np.arange(1, N) / N, v[2], 's', ms=4, mfc='none', color=color)
        ax.plot(np.arange(1, N) / N, lo, color=color, lw=1.5, label=f'ω0 t = {t[f]:.0f}, s = {s_th[f]:.2f}')
        ax.plot(np.arange(1, N) / N, hi, color=color, lw=1.5)
        print(f'   t={t[f]:.0f}: formula with s(t) against picked branches, lower {100 * np.nanmedian(np.abs(lo / v[1] - 1)):.1f} %, upper {100 * np.nanmedian(np.abs(hi / v[2] - 1)):.1f} %')
    ax.set(title='D. Both branches at three times', xlabel='κ / π', ylabel='ω / ω0', ylim=(0, 4))
    ax.legend()
    for ax in axes.flat:
        ax.grid(True)
    fig.suptitle(f'Closed equations against simulation, nothing fitted (N = {N})')
    cc.save(fig, out, 'equations.png')


if __name__ == '__main__':
    main()
