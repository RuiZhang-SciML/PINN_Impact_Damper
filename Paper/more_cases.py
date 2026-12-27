"""
more_cases.py
-------------
Twelve further cases of the parametric study in law_study.py (s = 0.5, 0.6 and 1.1), for Table 6 of the paper.
Prints median errors in percent.
"""

from concurrent.futures import ProcessPoolExecutor

import style  # noqa: F401  (path to Case_Comparison)
import branches as br
from law_study import EPS, collect, errors, job, law, middle, moments, peaks

SPEEDS, N, SEEDS = (0.5, 0.6, 1.1), 50, 8


def main():
    cases = [(N, e, s, 'equal', 0, 3, 0.01 if s < 1 else 0.005) for e in EPS for s in SPEEDS]
    with ProcessPoolExecutor(4) as pool:
        r = list(pool.map(job, [(*c, k) for c in cases for k in range(SEEDS)]))
    W = br.modes(N)[0][1:]
    for i, (_, eps, s, *_) in enumerate(cases):
        P, R, V, U, _ = collect(r[SEEDS * i : SEEDS * (i + 1)])
        lo, hi = law(W, eps, s)
        m = moments(V, U)
        sharp, broad, ratio = errors(peaks(P, R, eps), lo, hi)
        print(
            f'eps={eps:g} s={s:g}: averages {middle(m[0], lo):.1f} {middle(m[1], hi):.1f} | '
            f'sharp {sharp:.1f} broad {broad:.1f} | broad, simulation / equation {ratio:.2f}'
        )


if __name__ == '__main__':
    main()
