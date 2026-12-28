"""
struck_chain.py
---------------
What happens after a strike on container 1? (Sections 2.2 and 4.1)

  A. speeds   impact speed of the first and of the other internal masses for many strikes, against equation (3)
  B. peaks    number of peaks of the relative motion after a strong strike, with and without the first internal mass

All internal masses start at rest at random positions. A first mass counts as trapped if its relative speed (rms over
the last 100 time units) is more than twice that of the others.

    python Paper/struck_chain.py      # about 40 s on 4 cores
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import peak_counts as pc
from peak_counts import EVERY, STEP, br
from scipy.signal.windows import hann

RUNS = 16


def strike(args):
    n, eps, v0, seed, times = args
    rng = np.random.default_rng([6, seed, n, int(10 * v0), int(100 * eps)])
    x, vx = np.zeros(n), np.zeros(n)
    vx[0] = v0
    out = br.run(x, vx, x - rng.uniform(-1, 1, n), np.zeros(n), eps, 0, 0.0, 0.0, STEP, EVERY, int(10 * times[-1]))[:, 1]
    r = []
    for t in times:
        square = (out[int(10 * t) - 1000 : int(10 * t)] ** 2).mean(0)
        r.append((square[0] ** 0.5, square[1:].mean() ** 0.5))
    return r


def speeds(pool):
    print('A. Strike v0 (in units of D omega_0): first mass trapped, speed of the others, equation (3)')
    times = (600, 5000)
    cases = [(50, 0.3, v) for v in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 5.0, 7.0)] + [(50, 1.0, v) for v in (2.0, 3.0, 3.5, 5.0, 7.0)]
    cases += [(50, 0.1, v) for v in (1.0, 2.0, 3.5)] + [(10, 0.3, 3.5), (200, 0.3, 2.0), (200, 0.3, 3.5)]
    r = np.array(list(pool.map(strike, [(*c, seed, times) for c in cases for seed in range(RUNS)])))
    for i, (n, eps, v0) in enumerate(cases):
        q = r[RUNS * i : RUNS * (i + 1)]
        text = f'   N={n} eps={eps:g} v0={v0:g} (v0/sqrt N = {v0 / n**0.5:.2f}):'
        for j, t in enumerate(times):
            first, others = q[:, j].T
            trapped = first > 2 * others
            s, equal = np.sqrt((others**2).mean()), v0 * np.sqrt((1 + eps) / (3 * eps * n))
            corrected = equal * np.sqrt(1 - eps * (first**2).mean() / v0**2)
            text += f' t={t}: {trapped.sum()} of {RUNS}'
            text += f' with {first[trapped].mean():.2f}' if trapped.any() else ''
            text += f', others {s:.3f}, (3) {equal:.3f}, without the energy of mass 1 {corrected:.3f} |'
        print(text, flush=True)


def spectra(args):
    v0, seed = args
    n, eps, window = pc.N, 0.3, hann(4096)[:, None]
    rng = np.random.default_rng([7, seed, int(10 * v0)])
    x, vx = np.zeros(n), np.zeros(n)
    vx[0] = v0
    out = br.run(x, vx, x - rng.uniform(-1, 1, n), np.zeros(n), eps, 0, 0.0, 0.0, STEP, EVERY, 6000 + 8192)[6000:, 1]
    rest = out.copy()
    rest[:, 0] = 0
    S = [sum(abs(np.fft.rfft(a[i : i + 4096] @ pc.Q * window, axis=0)) ** 2 for i in (0, 2048, 4096)) for a in (out, rest)]
    return *S, (out[:, 0] ** 2).mean() ** 0.5


def count_peaks(pool):
    print('B. eps=0.3, N=50, 48 strikes, t = 600 to 1420: waves with 1, 2, 3+ peaks in the relative motion')
    w = 2 * np.pi * np.fft.rfftfreq(4096, STEP * EVERY)
    for v0 in (1.5, 3.5):
        r = list(pool.map(spectra, [(v0, seed) for seed in range(48)]))
        found = [[pc.peaks(sum(q[a] for q in r)[:, j], w, 9, 0.05, 7, 30) for j in range(1, pc.N)] for a in (0, 1)]
        above = np.concatenate([p[p > 3.5] for p in found[0]])
        print(
            f'   v0={v0}: all masses {pc.table([len(p) for p in found[0]])}, without mass 1 {pc.table([len(p) for p in found[1]])}'
            + (f'; {len(above)} peaks above 3.5 at {np.median(above):.2f}' if len(above) else '')
            + f'; speed of mass 1 {np.mean([q[2] for q in r]):.2f}, pi w / 2 = {np.pi / 2 * np.mean([q[2] for q in r]):.2f}'
        )


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as workers:
        speeds(workers)
        count_peaks(workers)
