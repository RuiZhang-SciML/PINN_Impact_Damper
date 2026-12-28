"""
free_flights.py
---------------
The main theory of the paper against 36 cases: internal masses that fly freely between the walls, with many different
speeds and no spring. For comparison the average spring, with and without its dashpot, and simulations in which linear
and nonlinear springs replace the impacts.

  A. averages   the theory contains the exact averages of equal energy sharing; peak of the free-flight spectrum
  B. cases      eps = 0.1 to 3, s = 0.1 to 3 (24 starts and 49 waves each): error of the sharp and of the broad branch,
                and common part of the spectra (1: identical) for the three forms of G
  C. springs    springs z, z^3 and z^19 in place of the impacts: common part with the spectrum of the impacts. The
                coefficient is matched at every speed, or once at s = 0.52. "Repeated" compares two sets of impact runs
  D. index      nonlinearity index of the peaks of the theory (Fig. 7), against the simulation of Case_Comparison/theory.py

Units k = m = D = 1, N = 50. Needs numba; part D needs simulate.py.

    python Paper/free_flights.py              # all parts, about 1 minute on 4 cores
    python Paper/free_flights.py cases        # one part: averages, cases, springs or index
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np
from scipy.special import wofz

import peak_counts as pk
from peak_counts import N, O, br
import law_study as ls
import power_spring as ps

EPS = (0.1, 0.3, 1.0, 3.0)
SPEEDS = (0.1, 0.2, 0.4, 0.5, 0.6, 0.8, 1.1, 1.5, 3.0)
SEEDS = 8
FINE = 8  # points of the theory per frequency step
ODD = np.arange(1, 80, 2)[:, None]


def flights(w, s):
    """Free flights between the walls, averaged over Gaussian speeds."""
    z = np.sqrt(2) * w / (ODD * np.pi * s)
    return (32 / np.pi**4 / ODD**4 * (1 + 1j * np.sqrt(np.pi) * z * wofz(z))).sum(0) / s**2


def dashpot(w, s):
    """Average spring with a dashpot."""
    return 1 / (3 * s**2 - w**2 - 1j * np.sqrt(8 / np.pi) * s * w)


def spring(w, s):
    """Average spring alone (a trace of damping keeps the lines finite)."""
    return 1 / (3 * s**2 - w**2 - 1e-3j * s * w)


FORMS = {'free flights': flights, 'spring and dashpot': dashpot, 'spring': spring}


def response(w, bare, eps, G):
    """Response of the container and of the relative motion of one wave to a force on themselves."""
    D = (1 + eps) * w**2 - bare**2
    den = D + eps * w**2 * bare**2 * G
    return -(1 - eps * w**2 * G) / den, G * D / den * (1 + eps) / eps


def spectra(eps, s, form, n):
    """Velocity spectra of the theory for all waves, averaged over each frequency step and seen through the Hann window."""
    w = (np.arange(n * FINE) - FINE // 2 + 0.5) * ls.DF / FINE
    c = np.maximum(abs(w), 1e-6) + 1j * ls.DF / FINE
    G = form(c, s)
    P, R = np.zeros((n, N)), np.zeros((n, N))
    for j in range(1, N):
        for S, chi in zip((P, R), response(c, O[j], eps, G)):
            S[:, j] = (chi.imag * abs(w)).reshape(n, FINE).mean(1)
    return tuple(np.apply_along_axis(np.convolve, 0, S, (1 / 6, 2 / 3, 1 / 6), 'same') for S in (P, R))


def common(a, b):
    """Common part of two spectra with equal energy: 1 if they are the same."""
    a, b = pk.smooth(a, 9), pk.smooth(b, 9)
    return np.minimum(a / a.sum(), b / b.sum()).sum()


# =============================================================================
# A. Averages
# =============================================================================


def averages(pool):
    print('A. Averages contained in the theory of free flights, divided by their exact values')
    w = np.linspace(1e-4, 40, 200001)
    for eps, s, bare in ((0.3, 0.52, 1.2), (1.0, 0.15, 0.8), (0.1, 1.5, 0.5), (3.0, 0.5, 1.9)):
        T = br.energy_scale(eps, s)
        x, z = response(w + 5e-4j, bare, eps, flights(w + 5e-4j, s))
        mean = lambda S: 2 / np.pi * T * np.trapezoid(S, w)
        print(
            f'   eps={eps:g} s={s:g} Omega={bare:g}: <x^2> {mean(x.imag / w) * bare**2 / T:.3f}, <z^2> {3 * mean(z.imag / w):.3f}, '
            f'<xdot^2> {mean(x.imag * w) / T:.3f}, <zdot^2> {mean(z.imag * w) / s**2:.3f}'
        )
    u = np.linspace(0.5, 5, 40001)
    top = u[(u * flights(u, 1.0).imag).argmax()]
    print(f'   free flights alone: top of the velocity spectrum at {top:.2f} s; one speed w bounces at pi w / 2; pi / sqrt(2) = {np.pi / np.sqrt(2):.2f}')
    for eps in EPS:
        x = np.geomspace(0.3, 6, 40001)
        z = (x * response(x, 0.2, eps, flights(x, 1.0))[1]).imag
        print(f'   eps={eps:g}: top of the broad branch for long waves (Omega = 0.2 s) at {x[np.where(x > 0.3, z, 0).argmax()]:.2f} s')


# =============================================================================
# B. 36 cases
# =============================================================================


def compare(job):
    """Errors of the two branches and common part of the spectra for the three theories."""
    eps, s, P, R = job
    v, out = ls.peaks(P, R, eps), []
    below = v[3] > 0
    for name, form in FORMS.items():
        p, r = spectra(eps, s, form, len(P))
        if name == 'spring':
            lo, hi = ls.law(O[1:], eps, s)
            same = np.full(N - 1, True)
        else:
            _, lo, hi, side = ls.peaks(p, r, eps)
            same = (side > 0) == below
        sharp = (np.where(below, v[1], v[2]) / np.where(below, lo, hi))[same]
        broad = (np.where(below, v[2], v[1]) / np.where(below, hi, lo))[same]
        part = [[common(a[:, j], b[:, j]) for j in range(1, N)] for a, b in ((R, r), (P, p))]
        out.append(
            [100 * np.nanmedian(abs(sharp - 1)), 100 * np.nanmedian(abs(broad - 1)), np.nanmedian(broad)]
            + [np.median(part[0]), min(part[0]), np.median(part[1]), same.sum()]
        )
    return np.array(out)


def cases(pool):
    grid = [(eps, s) for eps in EPS for s in SPEEDS]
    jobs = sorted(
        ((N, eps, s, 'equal', 0, 3, 0.01 if s < 1 else 0.005, seed) for eps, s in grid for seed in range(SEEDS)), key=lambda j: -j[2]
    )
    done = dict(zip(jobs, pool.map(ls.job, jobs)))
    mean = [ls.collect([q for j, q in done.items() if j[1:3] == c]) for c in grid]
    r = np.array(list(pool.map(compare, [(*c, m[0], m[1]) for c, m in zip(grid, mean)])))
    print('B. Error of the sharp / broad branch in %, (broad branch, simulation / theory), common part of the relative motion')
    for c, q in zip(grid, r):
        print(f'   eps={c[0]:g} s={c[1]:g}: ' + ' | '.join(f'{n} {x[0]:.1f} / {x[1]:.1f} ({x[2]:.2f}) {x[3]:.2f}' for n, x in zip(FORMS, q)))
    print('   Range over groups of cases: sharp, broad, common part of the relative motion (smallest single wave), of the container motion')
    e, s = np.array(grid).T
    groups = {
        'all 36': e > 0,
        'eps <= 0.3': e < 0.5,
        'eps >= 1': e > 0.5,
        'eps >= 1, s <= 0.6': (e > 0.5) & (s < 0.7),
        'eps >= 1, s >= 0.8': (e > 0.5) & (s > 0.7),
    }
    for name, k in groups.items():
        for i, form in enumerate(FORMS):
            x = r[k, i]
            print(
                f'   {name:19s} {form:19s}: {x[:, 0].min():.1f}-{x[:, 0].max():.1f}, {x[:, 1].min():.1f}-{x[:, 1].max():.1f} '
                f'(median {np.median(x[:, 1]):.1f}), {x[:, 3].min():.2f}-{x[:, 3].max():.2f} ({x[:, 4].min():.2f}), {x[:, 5].min():.2f}-{x[:, 5].max():.2f}'
            )
    pk.store('free_flights', eps=np.array(EPS), s=np.array(SPEEDS), result=r.reshape(len(EPS), len(SPEEDS), 3, -1), forms=np.array(list(FORMS)))


# =============================================================================
# C. Springs in place of the impacts
# =============================================================================


def springs(pool):
    print('C. Relative motion: common part with the spectrum of the real impacts, kappa >= 0.2 pi (median over the waves)')
    speeds, powers = (0.15, 0.52, 1.5), {'z': 2, 'z^3': 4, 'z^19': 20, 'impacts repeated': 0}
    first = [(N, eps, s, 0, 40 + k, 6) for eps in (0.3, 1.0) for s in speeds for k in range(SEEDS)]
    other = [(N, eps, s, p, 700 + k, 6) for eps in (0.3, 1.0) for s in speeds for p in powers.values() for k in range(SEEDS)]
    fixed = [(p, s, 300 + k) for p in (2, 4, 20) for s in speeds for k in range(12)]
    a = dict(zip(first + other, pool.map(br.job, first + other)))
    b = dict(zip(fixed, pool.map(ps.job, fixed)))
    waves = range(10, N)
    for eps in (0.3, 1.0):
        for s in speeds:
            real = sum(a[j][1] for j in first if j[1:3] == (eps, s))
            part = lambda S: np.median([common(real[:, j], S[:, j]) for j in waves])
            text = ', '.join(f'{n} {part(sum(a[j][1] for j in other if j[1:4] == (eps, s, p))):.2f}' for n, p in powers.items())
            print(f'   eps={eps:g} s={s:g}, matched at this speed: {text}')
            if eps == 0.3:
                text = ', '.join(f'{n} {part(sum(b[j][1] for j in fixed if j[:2] == (p, s))):.2f}' for n, p in list(powers.items())[:3])
                print(f'   eps={eps:g} s={s:g}, matched once at 0.52: {text}')


# =============================================================================
# D. Nonlinearity index
# =============================================================================


def tops(bare, eps, s):
    """Highest points of the relative motion below and above the locked-mass line."""
    lock, out = bare / np.sqrt(1 + eps), []
    for w in (lock * np.linspace(0.005, 0.999, 1500), np.geomspace(1.001 * lock, max(6 * s, 1.3 * bare), 4000)):
        S = (w * response(w, bare, eps, flights(w, s))[1]).imag
        out.append(w[S.argmax()])
    return out


def index_job(job):
    bare, s, step = job
    a, b = (np.log(tops(bare, 0.3, q)) for q in (s * step, s / step))
    return (a - b) / (4 * np.log(step))  # the energy is proportional to s^2


def index(pool):
    from style import load

    panels = load('2_nonlinearity_index').axes
    kappa = np.linspace(0.04, 1, 97)
    data = {'kappa': kappa}
    print('D. Nonlinearity index, eps = 0.3: mean difference between simulation and theory, lower / upper branch')
    for a, s in zip(panels, (0.15, 0.52, 1.5)):
        n = np.array(list(pool.map(index_job, [(2 * np.sin(k * np.pi / 2), s, 1.15) for k in kappa], chunksize=8)))
        data[f'n{s}'] = n
        text = []
        for i in (0, 1):
            formula, points = a.lines[i], a.lines[2 + i]
            x, y = (np.asarray(q, float) for q in points.get_data())
            text.append([np.nanmean(abs(y - np.interp(x, kappa, n[:, i]))), np.nanmean(abs(y - np.interp(x, *formula.get_data())))])
        print(f'   s={s:g}: free flights {text[0][0]:.3f} / {text[1][0]:.3f}, spring {text[0][1]:.3f} / {text[1][1]:.3f}; sum of both indices, free flights: {n.sum(1).min():.2f} to {n.sum(1).max():.2f}, median {np.median(n.sum(1)):.2f}')
    pk.store('free_flights_index', **data)


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as workers:
        for part in sys.argv[1:] or ('averages', 'cases', 'springs', 'index'):
            globals()[part](workers)
            sys.stdout.flush()
