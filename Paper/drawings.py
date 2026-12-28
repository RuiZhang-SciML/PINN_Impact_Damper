"""
drawings.py
-----------
Figure 1 (the model) and figure 2 (overview of the approach). Figure 2 needs the results of simulate.py.

    python Paper/drawings.py
"""

import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

from style import *

# plain black axes for the small plots in figure 2
plt.rcParams.update(
    {k: v for k, v in plt.rcParamsDefault.items() if k.startswith(('axes.', 'xtick.', 'ytick.', 'lines.'))}
)

RED, BLUE = '#c00000', '#0070c0'


def canvas(w, h):
    f = plt.figure(figsize=(w, h))
    a = f.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, w), ylim=(0, h))
    a.axis('off')
    return f, a


def txt(a, x, y, s, c='black', fs=9, **k):
    return a.text(x, y, s, color=c, fontsize=fs, **{'ha': 'center', 'va': 'center', **k})


def arrow(a, p, q, c='black', lw=0.8, st='-|>', ms=6, **k):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle=st, mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, **k))


def spring(a, x0, x1, y, h=0.05, n=4, lw=0.7):
    e = 0.18 * (x1 - x0)
    xs = np.r_[x0, np.linspace(x0 + e, x1 - e, 2 * n + 1), x1]
    ys = np.r_[0, 0, [h * (-1) ** i for i in range(2 * n - 1)], 0, 0]
    a.plot(xs, y + ys, c='black', lw=lw, solid_joinstyle='miter')


def cart(a, x, y, w, h, label=None, c='black', fc='white', ls='-', fs=9, lw=1):
    r = 0.11 * w
    a.add_patch(Rectangle((x - w / 2, y + 2 * r), w, h - 2 * r, fc=fc, ec=c, lw=lw, ls=ls))
    for q in (-0.24, 0.24):
        a.add_patch(Circle((x + q * w, y + r), r, fc='white' if fc != 'none' else 'none', ec=c, lw=lw * 0.9, ls=ls))
    if label:
        txt(a, x, y + r + h / 2, label, c, fs)


def dim(a, x0, x1, y, s, up=0.1, fs=9, y1=None):
    for x in (x0, x1):
        a.plot([x, x], [y - 0.05, y1 if y1 else y + up], c='black', lw=0.6)
    arrow(a, (x0, y), (x1, y), st='<|-|>', ms=5, lw=0.6)
    txt(a, (x0 + x1) / 2, y + 0.075, s, fs=fs)


def two_containers():
    """Relative motion of one irregular run (N = 50, eps = 0.3, s = 0.52), used as an illustration."""
    rng = np.random.default_rng(3)
    N, eps, s, dt = 50, 0.3, 0.52, 0.002
    T = s**2 * eps / (1 + eps)
    shape = np.cos(np.outer(np.arange(N) + 0.5, np.arange(N)) * np.pi / N) * np.sqrt(2 / N)
    shape[:, 0] = 0
    a = np.zeros(N)
    a[1:] = rng.normal(size=N - 1) * np.sqrt(T) / (2 * np.sin(np.arange(N) * np.pi / 2 / N))[1:]
    x = shape @ a
    v = rng.normal(size=N) * np.sqrt(T)
    y = x - rng.uniform(-1, 1, N)
    u = rng.normal(size=N) * np.sqrt(T / eps)
    force = lambda x: np.r_[x[1] - x[0], x[2:] - 2 * x[1:-1] + x[:-2], x[-2] - x[-1]]
    Z = []
    for i in range(10000):
        v += dt / 2 * force(x)
        x += dt * v
        y += dt * u
        v += dt / 2 * force(x)
        z, r = x - y, v - u
        hit = (abs(z) >= 1) & (z * r > 0)
        p = 2 * eps / (1 + eps) * r * hit
        v -= p
        u += p / eps
        if i % 10 == 0:
            Z.append(z.copy())
    return {'t': np.arange(len(Z)) * 10 * dt, 'Z': np.array(Z)}


def fig1():
    """The model."""
    H = 3.55
    f, a = canvas(W, H)
    # A chain
    txt(a, 0.05, H - 0.1, r'(a)', ha='left', fs=9.5)
    y, w, h = 2.42, 0.72, 0.62
    X = [0.55, 1.65, 2.75, 4.62]
    for i, x in enumerate(X):
        hot = i == 3
        a.add_patch(Rectangle((x - w / 2, y), w, h, fc='white', ec='black', lw=1.2))
        cart(
            a,
            x + (-0.1, 0.08, 0, 0.05)[i],
            y + 0.01,
            0.4,
            0.44,
            r'$\mu$',
            RED if hot else 'black',
            lw=1.1 if hot else 0.9,
        )
        txt(a, x - 0.25, y + h + 0.09, '$m$')
        txt(a, x, y - 0.2, ('Container 1', 'Container 2', 'Container 3', 'Container $N$')[i], fs=8.5)
    for p, q in ((0, 1), (1, 2)):
        spring(a, X[p] + w / 2, X[q] - w / 2, y + h / 2)
        txt(a, (X[p] + X[q]) / 2, y + h / 2 + 0.14, '$k$')
    spring(a, X[2] + w / 2, X[2] + w / 2 + 0.36, y + h / 2)
    spring(a, X[3] - w / 2 - 0.36, X[3] - w / 2, y + h / 2)
    txt(a, (X[2] + X[3]) / 2, y + h / 2, r'$\cdot\;\cdot\;\cdot$', fs=12)
    a.add_patch(
        Rectangle((X[1] - w / 2 - 0.36, y - 0.07), w + 0.39, h + 0.28, fc='none', ec=BLUE, lw=1, ls=(0, (4, 2)))
    )
    txt(a, X[1] + 0.13, y + h + 0.31, 'Unit cell', BLUE)
    arrow(a, (4.0, y + h + 0.31), (X[3] - 0.03, y + 0.42), RED, 1.1, ms=8)
    txt(a, 3.97, y + h + 0.32, 'Internal mass', RED, ha='right')
    # B one container
    txt(a, 0.05, 1.93, r'(b)', ha='left', fs=9.5)
    x, y, w, h = 1.35, 0.42, 1.5, 0.82
    m = 0.6
    D = (w - m) / 2
    a.add_patch(Rectangle((x - w / 2, y), w, h, fc='white', ec='black', lw=1.3))
    cart(a, x, y + 0.01, m, 0.62, None, '#8a8a8a', ls=(0, (1.5, 1.2)), lw=0.8)
    cart(a, x + D, y + 0.01, m, 0.62, None, RED, fc='none', lw=1.3)
    txt(a, x + D + 0.08, y + 0.4, r'$\mu$', RED, 10)
    spring(a, x - w / 2 - 0.4, x - w / 2, y + h / 2)
    spring(a, x + w / 2, x + w / 2 + 0.4, y + h / 2)
    txt(a, x - w / 2 - 0.2, y + h / 2 + 0.15, '$k$')
    txt(a, x + w / 2 + 0.2, y + h / 2 + 0.15, '$k$')
    txt(a, x - w / 2 + 0.1, y + h + 0.1, '$m$')
    a.plot([x, x], [y + 0.72, y + h + 0.36], c='black', lw=0.7, ls='-.')
    arrow(a, (x, y + h + 0.33), (x + 0.26, y + h + 0.33))
    txt(a, x + 0.36, y + h + 0.34, '$x_n$')
    a.plot([x + D, x + D], [y + 0.72, y + h + 0.2], c=RED, lw=0.7, ls='-.')
    arrow(a, (x + D, y + h + 0.13), (x + D + 0.24, y + h + 0.13), RED)
    txt(a, x + D + 0.35, y + h + 0.14, '$y_n$', RED)
    dim(a, x - w / 2, x - m / 2, y - 0.22, '$D$', 0.18)
    dim(a, x + m / 2, x + w / 2, y - 0.22, '$D$', 0.18)
    # C velocities
    txt(a, 2.72, 1.93, r'(c)', ha='left', fs=9.5)
    t0, t1, t2 = 3.02, 3.55, 4.08
    vm = (0 * 1 + 1 * 0.3) / 1.3
    xp = (1 + 1) * vm
    yp = xp - 1
    Y = lambda v: 1.12 + 0.5 * v
    for (p, q), c, n in (((0, xp), 'black', 'x'), ((1, yp), RED, 'y')):
        a.plot([t0, t1], [Y(p)] * 2, c=c, lw=1.2)
        a.plot([t1 + (0.012 if c == RED else -0.0)] * 2, [Y(p), Y(q)], c=c, lw=1.2)
        a.plot([t1, t2], [Y(q)] * 2, c=c, lw=1.2)
        txt(a, t0 - 0.13, Y(p), rf'$\dot {n}_n^-$', c)
        txt(a, t2 + 0.15, Y(q), rf'$\dot {n}_n^+$', c)
    arrow(a, (t0, 0.66), (t2 + 0.08, 0.66), lw=0.7)
    txt(a, t1, 0.55, 'Impact', RED, 8.5)
    txt(a, t2 + 0.2, 0.66, '$t$')
    txt(a, 2.78, 0.32, r'$m\dot x_n^+ + \mu\dot y_n^+ = m\dot x_n^- + \mu\dot y_n^-$', ha='left')
    txt(a, 2.78, 0.12, r'$\dot z_n^+ = -r\,\dot z_n^-$,   $z_n = x_n - y_n$,   $|z_n|\leq D$', ha='left')
    write(f, 'Fig1')


def fig2():
    """Overview of the approach."""
    H = 5.0
    f, a = canvas(W, H)

    def box(x, y, w, h, head=None, fc='white', **k):
        a.add_patch(Rectangle((x, y), w, h, fc=fc, ec='black', lw=0.9, **k))
        if head:
            txt(a, x + w / 2, y + h - 0.11, head, fs=8.5)

    def mini(x, y, w, h):
        q = f.add_axes([x / W, y / H, w / W, h / H])
        q.tick_params(length=1.5, width=0.4, pad=1, labelsize=7)
        [s.set_linewidth(0.5) for s in q.spines.values()]
        return q

    PUR = '#7030a0'
    # chain on top
    y = 4.5
    X = [0.45, 1.02, 1.59, 2.5]
    for i, x in enumerate(X):
        a.add_patch(Rectangle((x - 0.17, y), 0.34, 0.32, fc='white', ec='black', lw=1))
        cart(a, x + (-0.04, 0.05, 0, -0.05)[i], y + 0.005, 0.19, 0.23, None, lw=0.7)
    for p in (0, 1):
        spring(a, X[p] + 0.17, X[p + 1] - 0.17, y + 0.16, 0.04, 3)
    spring(a, 1.76, 1.98, y + 0.16, 0.04, 3)
    spring(a, 2.11, 2.33, y + 0.16, 0.04, 3)
    txt(a, 2.045, y + 0.16, '···', fs=8)
    txt(a, 2.78, y + 0.23, 'Chain with irregular impacts', ha='left')
    txt(a, 2.78, y + 0.07, r'mass ratio $\varepsilon$, impact speed $s$', ha='left', c=BLUE)
    # split
    j = (1.45, 4.3)
    a.plot([1.45, 1.45], [4.43, 4.3], c=PUR, lw=1.2)
    a.add_patch(Circle(j, 0.03, color='black', zorder=5))
    # simulation cell
    a.add_patch(Rectangle((0.17, 2.62), 4.95, 1.55, fc='#fdf6f0', ec='black', lw=1.2))
    txt(a, 0.24, 2.74, r'Simulation', ha='left', fs=9.5)
    arrow(a, (1.45, 4.3), (1.45, 4.17), PUR, 1.2)
    P = [(0.24, 1.46), (1.93, 1.46), (3.62, 1.43)]
    heads = ('Real impacts, event by event', 'Averaged spectrum', 'Branches from the peaks')
    for (x, w), t in zip(P, heads):
        box(x, 2.87, w, 1.23, t)
    d = two_containers()
    q = mini(0.53, 3.17, 1.1, 0.72)
    k = d['t'] < 20
    for n, c in ((20, '#1f77b4'), (21, '#ff7f0e')):
        q.plot(d['t'][k], d['Z'][k][:, n], c=c, lw=0.8)
    for g in (-1, 1):
        q.axhline(g, c='black', lw=0.6, ls='--')
    q.set(xlim=(0, 20), ylim=(-1.3, 1.3))
    q.set_xticks([0, 10, 20])
    q.set_yticks([-1, 0, 1], ['$-D$', '0', '$D$'])
    q.set_xlabel(r'$\omega_0 t$', fontsize=8, labelpad=0)
    q.set_ylabel('$z_n$', fontsize=8, labelpad=-5)
    A = load('picked_eps0.3').axes
    m = A[4].collections[0]
    c = m.get_coordinates()
    q = mini(2.2, 3.17, 1.1, 0.72)
    q.pcolormesh(
        c[..., 0],
        c[..., 1],
        m.get_array().reshape(c.shape[0] - 1, -1),
        cmap='inferno',
        vmin=-25,
        vmax=0,
        rasterized=True,
    )

    def fmt(q, lab=True):
        q.set(xlim=(0, 1), ylim=(0, 3))
        q.set_xticks([0, 0.5, 1], ['0', '0.5', '1'])
        q.set_yticks([0, 1, 2, 3])
        q.set_xlabel(r'$\kappa/\pi$', fontsize=8, labelpad=0)
        q.set_ylabel(r'$\omega/\omega_0$', fontsize=8, labelpad=1)

    fmt(q)
    q = mini(3.89, 3.17, 1.08, 0.72)
    L = A[7].lines
    get = lambda l: (np.array(l.get_xdata()), np.array(l.get_ydata()))
    up = [l for l in L if l.get_marker() == 's'][0]
    lo = [l for l in L if l.get_marker() == '^'][0]
    q.plot(*get(up), 's', ms=2, mfc='none', mew=0.5, c='#ff7f0e')
    q.plot(*get(lo), '^', ms=2, mfc='none', mew=0.5, c='#1f77b4')
    fmt(q)
    q.text(0.06, 1.62, r'$\omega_+$', fontsize=8, c='black')
    q.text(0.8, 0.35, r'$\omega_-$', fontsize=8)
    for p, r in ((1.7, 1.93), (3.39, 3.62)):
        arrow(a, (p, 3.5), (r, 3.5), lw=1)
    # theory cell
    a.add_patch(Rectangle((0.17, 1.18), 3.34, 1.24, fc='#f3f7fc', ec='black', lw=1.2))
    txt(a, 0.24, 1.3, r'Theory', ha='left', fs=9.5)
    a.plot([1.45, 0.06, 0.06], [4.3, 4.3, 1.8], c=PUR, lw=1.2)
    arrow(a, (0.052, 1.8), (0.17, 1.8), PUR, 1.2)
    box(0.24, 1.95, 1.46, 0.4)
    txt(a, 0.97, 2.25, 'Exact motion', fs=8.5)
    txt(a, 0.97, 2.06, r'$z/x=[(1+\varepsilon)\omega^2-\Omega^2]/(\varepsilon\omega^2)$', fs=7.2)
    box(0.24, 1.43, 1.46, 0.42)
    txt(a, 0.97, 1.74, 'Free flights, many speeds', fs=8.5)
    txt(a, 0.97, 1.55, r'response $G(\omega, s)$, no spring', c=BLUE, fs=8)
    box(1.93, 1.93, 1.5, 0.42)
    txt(a, 2.68, 2.24, 'Spectrum, dispersion', fs=8.5)
    txt(a, 2.68, 2.05, r'$(1+\varepsilon)\omega^2[1+\beta\Omega^2G]=\Omega^2$', fs=7.6)
    box(1.93, 1.43, 1.5, 0.36, ls=(0, (3, 2)))
    txt(a, 2.68, 1.7, 'Shortcut: average spring', fs=8.5)
    txt(a, 2.68, 1.53, r'$k_c = 3m_r\sigma^2/D^2$', fs=8)
    arrow(a, (1.7, 2.15), (1.93, 2.15), lw=1)
    arrow(a, (1.7, 1.72), (1.93, 1.98), lw=1)
    arrow(a, (2.68, 1.93), (2.68, 1.79), lw=1)
    # compare
    E = (4.32, 1.98)
    a.add_patch(Ellipse(E, 1.02, 0.42, fc='#e2f0d0', ec='black', lw=1))
    txt(a, E[0], E[1] + 0.07, 'Compare', fs=9)
    txt(a, E[0], E[1] - 0.09, '(nothing fitted)', fs=7.5)
    arrow(a, (4.32, 2.87), (4.32, 2.19), lw=1, ls='-')
    arrow(a, (3.43, 2.1), (3.84, 2.05), lw=1)
    arrow(a, (3.43, 1.61), (3.93, 1.84), lw=1, ls='--')
    # output
    for x, w, t, e, c in (
        (0.17, 1.6, 'Two branches', r'$\omega_\pm(\kappa,\varepsilon,s)$', 'black'),
        (
            1.86,
            1.72,
            'Nonlinearity index',
            r'$n=\dfrac{\gamma}{2}\left[1-2\tan\dfrac{\kappa}{2}\,\dfrac{v_g}{\omega}\right]$',
            RED,
        ),
        (3.69, 1.26, 'Impact speed', r'$s$ read from the curve', BLUE),
    ):
        a.add_patch(
            FancyBboxPatch(
                (x + 0.04, 0.12),
                w - 0.08,
                0.6,
                boxstyle='round,pad=.04',
                fc='white',
                ec='#8a8a8a',
                lw=1,
                ls=(0, (4, 2)),
            )
        )
        txt(a, x + w / 2, 0.63, t, fs=9)
        txt(a, x + w / 2, 0.33, e, c, 8.5)
    a.plot([4.32, 4.32], [1.77, 0.97], c=PUR, lw=1.2)
    a.plot([0.97, 4.32], [0.97] * 2, c=PUR, lw=1.2)
    txt(a, 4.4, 1.1, 'Result', fs=8.5, ha='left')
    for x in (0.97, 2.72, 4.32):
        arrow(a, (x, 0.97), (x, 0.76), PUR, 1.2)
    a.add_patch(Circle((4.32, 0.97), 0.03, color='black', zorder=5))
    write(f, 'Fig2')


if __name__ == '__main__':
    fig1()
    fig2()
