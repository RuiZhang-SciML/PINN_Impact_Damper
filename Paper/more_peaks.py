"""
more_peaks.py
-------------
Can the relative motion have more than two peaks (Section 3.5, Appendix A)? (about 1 minute)
With lengths in D and times in D / sigma the spectrum of the relative motion depends on two numbers only: the mass
ratio and the position w_L of the locked-mass line. All wavelengths and impact speeds are therefore covered by w_L.

    python Paper/more_peaks.py
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import wofz

LOG_W = np.linspace(np.log(1e-3), np.log(3e3), 6001)


def response(w):
    """Kinetic form (8) for s = 1."""
    q = np.arange(1, 20001, 2)
    z = np.sqrt(2) * w[:, None] / (q * np.pi)
    return (32 / (np.pi * q) ** 4 * (1 + 1j * np.sqrt(np.pi) * z * wofz(z + 0j))).sum(-1)


TABLE = CubicSpline(LOG_W, np.concatenate([response(np.exp(a)) for a in np.array_split(LOG_W, 300)]) * (1 + np.exp(2 * LOG_W)))


def spectrum(eps, line):
    """Frequencies and logarithm of the velocity spectrum of the relative motion, fine near the line."""
    near = np.log(line) + np.outer([-1, 1], np.geomspace(1e-9, 3, 6000)).ravel()
    l = np.unique(np.concatenate([np.linspace(LOG_W[0], LOG_W[-1], 15000), near]))
    l = l[(l > LOG_W[0]) & (l < LOG_W[-1])]
    w = np.exp(l)
    G = TABLE(l) / (1 + w**2)
    mu = -np.expm1(2 * (l - np.log(line))) / (eps * w**2)
    return w, np.log(w * G.imag) - 2 * np.log(np.abs(1 - G / mu))


def peaks(eps, line):
    """Frequencies of the peaks, and relative height of the weakest peak above the dip beside it."""
    w, S = spectrum(eps, line)
    d = np.diff(S)
    keep = np.concatenate([[True], np.abs(d) > 1e-11])  # equal neighbours are rounding, not peaks
    w, S = w[keep], S[keep]
    up = np.diff(S) > 0
    top = np.flatnonzero(up[:-1] & ~up[1:]) + 1
    low = [S[i:j].min() for i, j in zip(top[:-1], top[1:])]
    rise = [min(S[i] - b for b in (low[max(k - 1, 0)], low[min(k, len(low) - 1)])) for k, i in enumerate(top)] if low else [0]
    return w[top], np.exp(min(rise)) - 1


def one_root(eps, B):
    """Limit of slow masses: real roots y > 0 and -1 < y < 0 of (y - eps)(y^2 + eps y + 2 eps) = 2 eps^2 B."""
    r = np.roots(np.polysub(np.polymul([1, -eps], [1, eps, 2 * eps]), [2 * eps**2 * B]))
    r = r.real[np.abs(r.imag) < 1e-9]
    return (r > 0).sum(), ((r > -1) & (r < 0)).sum()


if __name__ == '__main__':
    # the short formula used here against equations (4), (8) and (10)
    w, S = spectrum(0.3, 2.0)
    G, bare2 = TABLE(np.log(w)) / (1 + w**2), 1.3 * 4
    Sx = w * (1 / (bare2 - 1.3 * w**2 / (1 - 0.3 * w**2 * G))).imag
    Sz = np.log(Sx * ((1.3 * w**2 - bare2) / (0.3 * w**2)) ** 2) - S
    ok = (w > 0.01) & (w < 100) & (np.abs(w - 2) > 1e-3)
    print(f'ratio to equation (10) is constant within {np.ptp(Sz[ok]):.1e}')
    for name, masses, lines in (
        ('0.001 to 2.4', np.geomspace(1e-3, 2.4, 50), np.r_[np.geomspace(0.01, 500, 70), np.linspace(1.9, 2.4, 20)]),
        ('2.4 to 1000', np.geomspace(2.4, 1e3, 40), np.geomspace(0.01, 500, 90)),
    ):
        found, s_max, rise, where = {}, 0, 0, []
        for eps in masses:
            for line in lines:
                p, r = peaks(eps, line)
                found[len(p)] = found.get(len(p), 0) + 1
                if len(p) > 2:
                    s_max, rise = max(s_max, 2 / np.sqrt(1 + eps) / line), max(rise, r)
                    where.append(p[1])
        print(f'eps {name}: number of peaks: cases {found}')
        if where:
            print(f'   more than two only for s < {s_max:.4f}; extra peak at w = {min(where):.2f} to {max(where):.2f} s,'
                  f' at most {100 * rise:.1f} % above the dip')
    rng = np.random.default_rng(0)
    print('slow masses, peaks above / below the line:', {tuple(map(int, one_root(10 ** rng.uniform(-3, 3), 10 ** rng.uniform(-6, 2)))) for _ in range(20000)})
