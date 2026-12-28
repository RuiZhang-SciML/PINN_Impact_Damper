"""
scattering.py
-------------
At which impact speed do elastic impacts take a wave out of its ordered motion most strongly? (Sections 3.7 and 4.4,
Fig. 9(c).) The decay per container Im(kappa) at fixed frequency is computed from equation (13) with the kinetic form
and measured in simulations of 50 containers.

    python Paper/scattering.py      # about 1 minute on 4 cores
"""

import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import numpy as np

from style import DATA
import theory_equations as te

FREQUENCIES = np.array([0.6, 0.8, 1.0, 1.2])
SPEEDS = np.array([0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.9, 1.2])
SEEDS, STARTS = 8, 4


def decay(w, eps, s):
    """Im(kappa) from equation (13) with the kinetic form (12)."""
    return te.wave(np.atleast_1d(w), eps, te.kinetic(np.atleast_1d(w), s)).imag


def strongest(s, y, width=2.0):
    """Position and height of the maximum: parabola in log s through the points within the given factor of the top."""
    use = y > y.max() / width
    c = np.polyfit(np.log(s[use]), np.log(y[use]), 2)
    top = -c[1] / (2 * c[0])
    return np.exp(top), np.exp(np.polyval(c, top))


def theory():
    print('Theory: impact speed of the strongest decay, divided by the frequency')
    s = np.geomspace(0.02, 3, 1200)
    for eps in (0.05, 0.1, 0.3, 1.0, 3.0):
        best = []
        for w in np.append(FREQUENCIES, (0.1, 1.5, 1.8)):
            best.append(s[np.argmax([decay(w, eps, q)[0] for q in s])] / w)
        print(f'   eps={eps:g}, w=0.6, 0.8, 1, 1.2 | 0.1, 1.5, 1.8:', np.round(best, 2))
    u = np.linspace(0.5, 8, 4000)
    print(f'   loss of order alone, w^2 Im G: s/w = {1 / u[(u**2 * te.kinetic(u, 1.0).imag).argmax()]:.3f}')


def main():
    theory()
    data = {'w': FREQUENCIES, 's': SPEEDS}
    fine = np.geomspace(0.05, 3, 1000)
    with ProcessPoolExecutor(4) as pool:
        for eps in (0.3, 1.0):
            te.EPS = eps
            r = list(pool.map(te.order, [(eps, s, seed, STARTS) for s in SPEEDS for seed in range(SEEDS)]))
            half = [np.mean([r[SEEDS * i + k] for k in part], axis=0) for i in range(len(SPEEDS)) for part in (range(4), range(4, 8))]
            y = np.array([te.measured_wavenumber(C, FREQUENCIES).imag for C in half]).reshape(len(SPEEDS), 2, -1)
            full = np.array(
                [te.measured_wavenumber((half[2 * i] + half[2 * i + 1]) / 2, FREQUENCIES).imag for i in range(len(SPEEDS))]
            )
            data[f'sim{eps}'], data[f'noise{eps}'] = full, abs(y[:, 0] - y[:, 1]) / 2
            print(f'Simulation, eps = {eps}: s/w of the strongest decay and its height, simulation / theory (halves of the data)')
            for j, w in enumerate(FREQUENCIES):
                top, height = strongest(SPEEDS, full[:, j])
                th = np.array([decay(w, eps, q)[0] for q in fine])
                parts = [strongest(SPEEDS, y[:, h, j])[0] / w for h in (0, 1)]
                print(
                    f'   w={w:g}: {top / w:.3f} / {fine[th.argmax()] / w:.3f} ({parts[0]:.3f}, {parts[1]:.3f}), '
                    f'{height:.3f} / {th.max():.3f}; median error of the decay over all s '
                    f'{100 * np.median(abs(np.array([decay(w, eps, q)[0] for q in SPEEDS]) / full[:, j] - 1)):.0f} %',
                    flush=True,
                )
    np.savez(os.path.join(DATA, 'scattering.npz'), **data)


if __name__ == '__main__':
    main()
