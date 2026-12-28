"""
bouncing_mass.py
----------------
Figure 12 and Table C2 of the paper: the impact as a spring, the response of a bouncing mass, one moving mass in a chain at
rest, and trapped masses. The equations and the simulation are in Case_Comparison/impact_laws.py.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from style import INK, cc, plt
import branches as br
import impact_dispersion as gas
import impact_laws as laws

ORANGE, BLUE, GREEN = laws.ORANGE, laws.BLUE, laws.GREEN
LOADS, SEEDS = (0.0, 0.5, 1, 2, 4, 8), 4
PRESSED = [(0.3, s, q) for s in (0.3, 0.8) for q in LOADS]
LONELY = [(0.05, w, 300) for w in (0.6, 1.0, 1.7, 1.8, 2.0, 2.5, 3.0)] + [(0.3, w, 300) for w in (2.4, 2.8, 3.2, 4.0)]


THRESHOLD = [(0.05, 1.75), (0.05, 1.8), (0.3, 2.2), (0.3, 2.3)]


def threshold(pool):
    """Table C2: least start speed that can trap a mass, from the energy minimum of (C7) and from simulation."""
    om = np.linspace(2.0001, 4, 20000)
    for eps in (0.05, 0.3):
        E = np.array([laws.trapped(q, eps)[1] for q in om])
        i = E.argmin()
        print(f'eps={eps}: least speed {np.sqrt(2 * E[i] / eps):.2f}, frequency at the minimum {om[i]:.2f}')
    for (eps, w), (*_, v, f) in zip(THRESHOLD, pool.map(laws.lonely, [(*c, 300) for c in THRESHOLD])):
        print(
            f'   eps={eps} start speed {w}: end speed {v:.2f}, frequency {f:.2f}, {"trapped" if f > 2 else "escapes"}'
        )


def main():
    with ProcessPoolExecutor(4) as pool:
        a = pool.map(laws.pressed, [(*c, k) for c in PRESSED for k in range(SEEDS)])
        b = list(pool.map(laws.lonely, LONELY))
        threshold(pool)
        a = np.array(list(a)).reshape(len(PRESSED), SEEDS, 4).mean(1)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), layout='constrained')
    ax = axes.ravel()

    u = np.linspace(0.01, 5, 300)
    ax[0].plot(u, 1 / np.tanh(u) - 1 / u, color=ORANGE, lw=2.2, label='Equation (24)')
    ax[0].plot(u, u / 3, color=INK, ls=':', label='Linear spring (11)')
    for s, color, marker in ((0.3, BLUE, 'o'), (0.8, GREEN, 's')):
        points = [(q * br.energy_scale(0.3, s) / r[1], r[0]) for (_, ss, q), r in zip(PRESSED, a) if ss == s]
        ax[0].plot(*zip(*points), marker, ms=7, mfc='none', color=color, label=f'Simulation, s = {s}')
    ax[0].set(ylim=(0, 1))

    om = np.linspace(0.02, 5, 6000)
    g = laws.one_speed(om, 1.0)
    g[np.abs(g) > 4] = np.nan
    ax[1].plot(om, g, color=BLUE, lw=1.7, label='All masses with one speed, w = 1')
    ax[1].plot(om, gas.response(om + 0j, 1.0).real, color=ORANGE, lw=2.2, label='Gaussian speeds, s = 1')
    ax[1].axhline(0, color=INK, lw=0.8)

    cm = plt.get_cmap('viridis')
    for (eps, w, _), (t, v, _, _) in zip(LONELY, b):
        if eps == 0.05:
            ax[2].plot(t, v, color=cm((w - 0.6) / 2.9), lw=1.7)
            ax[2].text(t[-1] + 3, v[-20:].mean(), f'{w:g}' if w > 1.7 else '', va='center', fontsize=9)
            if w <= 1:
                label = 'Equation (C6)' if w == 1 else None
                ax[2].plot(t, laws.radiation(w, eps, t), color=ORANGE, ls='--', lw=1.7, label=label)
    ax[2].plot([], [], color=cm(0.35), lw=1.7, label='Simulation; numbers: start speed')
    ax[2].set(ylim=(0, 3.6), xlim=(0, 215))

    x = 2 + np.logspace(-4, 1, 600)
    for eps, color in ((0.05, BLUE), (0.3, ORANGE)):
        v, E = np.array([laws.trapped(q, eps) for q in x]).T
        i = E.argmin()  # below the energy minimum the state is unstable
        ax[3].plot(x[i:], v[i:], color=color, lw=2.2, label=f'Equation (C7), ε = {eps}')
        ax[3].plot(x[: i + 1], v[: i + 1], color=color, lw=1.6, ls='--')
        points = [(f, q) for (e, _, _), (_, _, q, f) in zip(LONELY, b) if e == eps and f > 2]
        ax[3].plot(*zip(*points), 'o', ms=7, mfc='none', color=color)
    ax[3].axvline(2, color=INK, ls=':')
    ax[3].set(xlim=(1.8, 6.3), ylim=(0, 3.8))
    for q in ax:
        q.grid(True)
        q.legend()
    cc.save(fig, None, 'bouncing_mass.png')


if __name__ == '__main__':
    main()
