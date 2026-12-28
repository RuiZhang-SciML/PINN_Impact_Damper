"""
figures.py
----------
Draws figures 3 to 14 and B1 of the paper from the results of simulate.py, peak_counts.py, scattering.py and
container_springs.py.
Figures 1 and 2 are in drawings.py.

    python Paper/figures.py          # all
    python Paper/figures.py 5 B1     # some
"""

import re
import sys

import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

import peak_counts as pk
import scattering
from style import *


def quad(f, a):
    """Arrange three panels in a square; the fourth place is for the legend."""
    gs = f.add_gridspec(2, 2)
    for x, g in zip(a, gs):
        x.set_subplotspec(g)
    q = f.add_subplot(gs[3])
    q.axis('off')
    return q


def panels(name, first):
    """Three neighbouring panels of a figure with six; the others are removed."""
    f = load(name)
    keep = f.axes[first : first + 3]
    for x in f.axes:
        if x not in keep:
            f.delaxes(x)
    return f, keep


def fig3():
    """Branches picked from the simulation, eps = 0.3."""
    f = load('picked_eps0.3')
    a = np.array(f.axes[:9]).reshape(3, 3)
    K = [re.search(r'k_c = ([\d.]+) k \(fitted to the points: ([\d.]+)', x.get_title()).groups() for x in a[2]]
    for x in a.flat:
        x.set_title('')
    strip(a[0])
    for x, (p, q) in zip(a[2], K):
        x.text(
            0.97,
            0.04,
            rf'$k_c = {p}\,k$' + '\n' + rf'(best fit ${q}\,k$)',
            transform=x.transAxes,
            ha='right',
            va='bottom',
            fontsize=9.5,
        ) if float(p) > 1 else x.text(
            0.03,
            0.96,
            rf'$k_c = {p}\,k$' + '\n' + rf'(best fit ${q}\,k$)',
            transform=x.transAxes,
            ha='left',
            va='top',
            fontsize=9.5,
        )
    for x in a[2]:
        lab(x, KX)
        for l in x.lines:
            m = l.get_marker()
            if m == 's':
                l.set_color(OR)
            elif m == '^':
                l.set_color(BL)
        recol(x, {O: TH})
    for x in a[:2].flat:
        x.collections[0].set_cmap('inferno')
        for l in x.lines:
            l.set_color({'o': 'cyan', 's': 'lime', '^': 'white'}[l.get_marker()])
    c = f.colorbar(a[0, 0].collections[0], ax=a, aspect=60, fraction=0.03, pad=0.01)
    c.set_label('Spectral power (dB), upper two rows')
    c.outline.set_linewidth(0.5)
    for x, t in zip(a[:, 0], ('Container motion', 'Relative motion', 'Picked points')):
        lab(x, None, t + '\n' + WY)
    figleg(
        f,
        [
            sym('o', 'darkcyan', 'Highest container peak (map)'),
            sym('s', 'limegreen', 'Upper peak (map)'),
            sym('^', '#888888', 'Lower peak (map, white)'),
            sym('o', G, 'Container', True, 2.8),
            sym('s', OR, 'Upper branch'),
            sym('^', BL, 'Lower branch'),
            lin(TH, 'Equation (10)'),
            lin(INK, 'No internal mass', '--', 0.9),
            lin(INK, 'Locked mass', ':', 1),
        ],
        3,
    )
    finish(f, 3, 6.1)


def fig4():
    """Number of branches: container motion, relative motion, very light internal masses."""
    d, light = pk.load('chain'), pk.load('light')
    w, eps, s, j = d['w'], 0.3, 0.15, 17
    Om = d['O'][j]
    locked = Om / np.sqrt(1 + eps)
    P, R = d[f'P{eps}_{s}'][:, j], d[f'R{eps}_{s}'][:, j]
    p, r = (pk.smooth(x, 3) for x in pk.blurred(w, Om, eps, s))
    H = pk.exact_ratio(w, Om, eps)
    smooth = lambda S: pk.smooth(S, 3)
    level = lambda S, top: 10 * np.log10(np.maximum(S / top, 1e-9))
    f, ax = plt.subplots(1, 3, layout='constrained')
    k = (w > 0.05) & (w < 1.75)
    a = ax[0]
    a.plot(
        w[k][::2],
        level(smooth(P[k]), smooth(P[k]).max())[::2],
        ls='',
        marker='o',
        ms=2.2,
        color=INK,
        mfc='none',
        mew=0.6,
    )
    a.plot(w, level(p, p.max()), color=TH, lw=1.2)
    a.axvline(locked, color='grey', ls=':', lw=0.8)
    a.set_yticks([0, -20, -40, -60])
    tag(a, 'A', 'Container motion')
    lab(a, WY, 'Spectrum (dB)')
    a.set_ylim(-75, 6)
    a.set_xlim(0, 1.75)
    a = ax[1]
    top = smooth(R[k]).max()
    a.plot(w[k][::2], level(smooth(R[k]), top)[::2], ls='', marker='o', ms=2.2, color=INK, mfc='none', mew=0.6)
    far = abs(w[k] - locked) > 0.03
    a.plot(
        np.where(far, w[k], np.nan)[1::3],
        level(smooth((P / H)[k]), top)[1::3],
        ls='',
        marker='x',
        ms=2.4,
        mew=0.7,
        color='#2ca02c',
    )
    a.plot(w, level(r, r.max()), color=TH, lw=1.2)
    a.axvline(locked, color='grey', ls=':', lw=0.8)
    tag(a, 'B', 'Relative motion')
    lab(a, WY)
    a.set_ylim(-42, 6)
    a.set_xlim(0, 1.75)
    a = ax[2]
    x = light['w']
    k = (x > 0.05) & (x < 6)
    for q in (1, 3, 5):
        a.axvline(q * np.pi * 0.3, color='grey', ls=':', lw=0.8)
    for i, c, l in ((1, BL, 'irregular'), (0, OR, 'common')):
        S = smooth(light[f'S{i}'][:, 30])
        a.plot(x[k], 10 * np.log10(S[k] / S[k].max()), color=c, lw=1.2, label=l)
    tag(a, 'C', 'Very light mass')
    lab(a, WY)
    a.set_ylim(-32, 12)
    a.set_xlim(0, 6)
    a.legend(
        title='Speeds',
        title_fontsize=7.5,
        fontsize=7.5,
        loc='upper right',
        ncols=1,
        handlelength=1.2,
        labelspacing=0.2,
        borderpad=0.25,
        handletextpad=0.4,
        frameon=True,
        framealpha=1,
        edgecolor='#cccccc',
        fancybox=True,
    ).set_zorder(9)
    figleg(
        f,
        [
            sym('o', INK, 'simulation'),
            sym('x', '#2ca02c', 'from container motion by (4)'),
            lin(TH, 'theory (12)'),
            lin('grey', 'locked-mass line (a, b); $q\\pi w/(2D)$ (c)', ':', 0.9),
        ],
        2,
    )
    finish(f, 4, 2.5, thinning=False)


def fig5():
    """Theory against simulation."""
    f = load('1_theory_and_simulation')
    a = np.array(f.axes[:6]).reshape(2, 3)
    strip(a[0])
    for x in a.flat:
        recol(x, {O: TH})
    for x in a[1]:
        x.set_title('')
        lab(x, r'Frequency $\omega/\omega_0$')
    for x in a[0]:
        lab(x, KX)
    lab(a[0, 0], None, WY)
    lab(a[1, 0], None, 'Spectral density')
    figleg(
        f,
        [
            sym('s', INK, 'Simulation, upper'),
            sym('^', INK, 'Simulation, lower'),
            Line2D([], [], color=INK, lw=2, alpha=0.5, label='Simulated spectrum'),
            lin(TH, 'Branch equation (10)'),
            lin(G, 'Spring and dashpot (11)'),
            lin(B, 'Kinetic form (12)'),
        ],
        3,
    )
    finish(f, 5, 4.1)


def fig6():
    """Parametric study of the branch equation."""
    f = load('law')
    a = f.axes
    keep = [a[0], a[2], a[3], a[5]]
    cb = [x for x in a if x not in a[:6]][0]
    im = a[3].images[0]
    cb.remove()
    f.delaxes(a[1])
    f.delaxes(a[4])
    gs = f.add_gridspec(2, 2)
    for x, g in zip(keep, gs):
        x.set_subplotspec(g)
    im.set_cmap('inferno_r')
    c = f.colorbar(im, ax=keep[2], fraction=0.07, pad=0.02)
    c.set_label('Larger error (%)')
    c.outline.set_linewidth(0.5)
    tag(keep[0], 'A', r'Both branches, $\varepsilon = 0.3$')
    tag(keep[1], 'B', 'Product of the two branches')
    tag(keep[2], 'C', 'Median error (%), sharp / broad')
    tag(keep[3], 'D', r'Sensitivity, $\varepsilon = s = 0.5$')
    lab(keep[0], r'$\sqrt{3}\,s/\Omega$', r'Frequency $\omega/\Omega$')
    lab(keep[1], r'$\sqrt{3}\,s\,\Omega/\sqrt{1+\varepsilon}$', r'$\omega_+\,\omega_-$')
    lab(keep[2], 'Speed $s$', r'Mass ratio $\varepsilon$')
    lab(keep[3], 'Parameter', r'% change of $\omega$ per 1 %')
    n = {
        'Law': 'Equation (10)',
        'Exact separating line': 'Locked mass',
        **{f's = {q}': f'$s = {q}$' for q in ('0.1', '0.2', '0.4', '0.8', '1.5', '3')},
        **{f'ε = {q}': rf'$\varepsilon = {q}$' for q in ('0.1', '0.3', '1', '3')},
    }
    keep[0].set_ylim(0.007, 60)
    leg(keep[0], n, loc='lower right', ncols=2, labelspacing=0.2, columnspacing=0.7, handlelength=1.2)
    leg(keep[1], n, loc='upper left')
    for t in keep[2].texts:
        t.set_fontsize(8)
        t.set_text(t.get_text().replace(' / ', '/'))
    keep[3].set_xticks(range(5), ['$k$', '$m$', r'$\mu$', '$D$', 'Energy'])
    keep[3].set_ylim(-2.05, 0.75)
    recol(keep[3], {O: BL, B: OR})
    for p in keep[3].patches:
        p.set_facecolor((*to_rgb({O: BL, B: OR}[to_hex(p.get_facecolor())]), 0.45))
    for e in keep[3].containers:
        for q in e.lines[2] if hasattr(e, 'lines') else ():
            q.set_color({O: BL, B: OR}.get(to_hex(q.get_color()[0]), q.get_color()[0]))
    C = [p.get_facecolor() for p in keep[3].patches]
    mk = [l.get_color() for l in keep[3].lines if l.get_marker() == 'o'][:2]
    leg(
        keep[3],
        h=[
            Rectangle((0, 0), 1, 1, fc=C[0], label='(10), lower'),
            Rectangle((0, 0), 1, 1, fc=C[5], label='(10), upper'),
            sym('o', mk[0], 'Simulation, lower'),
            sym('o', mk[1], 'Simulation, upper'),
        ],
        loc='lower center',
        ncols=2,
        columnspacing=0.8,
    )
    finish(f, 6, 4.9)


def fig7():
    """Nonlinearity index of the two branches."""
    f = load('2_nonlinearity_index')
    a = f.axes
    strip(a)
    for x in a:
        recol(x, {O: BL, B: OR})
    for x in a:
        lab(x, KX)
        x.get_legend() and x.get_legend().remove()
    lab(a[0], None, r'Nonlinearity index $n$')
    figleg(
        f,
        [
            lin(BL, 'Lower branch, (15)'),
            lin(OR, 'Upper branch, (15)'),
            sym('^', BL, 'Lower, simulation'),
            sym('s', OR, 'Upper, simulation'),
        ],
        4,
    )
    finish(f, 7, 2.35)


def fig8():
    """Impact, nonlinearity and dispersion curve."""
    f = load('three_links')
    a = f.axes
    tag(a[0], 'A', 'Index read in two ways')
    tag(a[1], 'B', r'Index along the curve, $\varepsilon = 0.3$')
    tag(a[2], 'C', 'Impact speed read from the curve')
    tag(a[3], 'D', r'Index on both branches')
    lab(a[0], '$n$ from the slope', '$n$ from a change of energy')
    lab(a[1], r'$\sqrt{3}\,s/\Omega$', 'Index $n$')
    lab(a[2], 'True speed $s$', 'Speed $s$ from the curve')
    lab(a[3], KX, WY)
    a[0].set_ylim(-0.06, 0.37)
    leg(
        a[0],
        {
            'Relation': 'Equation (18)',
            'Impact, ε = 0.3': r'Impact, $\varepsilon = 0.3$',
            'Impact, ε = 1': r'Impact, $\varepsilon = 1$',
            'Contact z³': 'Contact $z^3$',
            'Line jumps between branches': 'Peak changes branch',
        },
        loc='upper left',
        handlelength=1.2,
        labelspacing=0.2,
    )
    for l in a[1].lines:
        if l.get_linestyle() in ('-', '--'):
            l.set_zorder(1)
    leg(
        a[1],
        {
            'Law, lower branch': '(15), lower',
            'Law, upper branch': '(15), upper',
            **{
                t: re.sub(r'.*s = ([\d.]+)', r'$s = \1$', t)
                for t in a[1].get_legend_handles_labels()[1]
                if 'Energy' in t
            },
        },
        loc='center right',
        bbox_to_anchor=(1, 0.53),
    )
    leg(
        a[2],
        h=[
            lin(INK, 'Exact reading'),
            sym('o', INK, r'(10), $\varepsilon = 0.3$'),
            sym('s', INK, r'(10), $\varepsilon = 1$'),
            sym('o', INK, r'Kinetic form (12)', True),
        ],
        loc='lower right',
    )
    for x in (a[2].xaxis, a[2].yaxis):
        x.set_major_locator(FixedLocator([0.2, 0.5, 1, 2]))
        x.set_major_formatter(FixedFormatter(['0.2', '0.5', '1', '2']))
        x.set_minor_formatter(NullFormatter())
    for c in a[3].collections:
        c.set_sizes([7])
        c.set_cmap('inferno_r')
    leg(a[3], {'Separating line': 'Locked mass'}, loc='upper left')
    a[4].remove()
    c = f.colorbar(a[3].collections[0], ax=a[3], fraction=0.07, pad=0.03)
    c.set_label('Index $n$')
    c.outline.set_linewidth(0.5)
    finish(f, 8, 4.8)


def fig9():
    """Time between impacts, decay along the chain, decay against impact speed."""
    f, a = panels('equations', 0)
    a[2].remove()
    a[2] = f.add_subplot()
    d = np.load(os.path.join(DATA, 'scattering.npz'))
    cases = ((0.3, 0.6, '#a37fc9'), (0.3, 1.2, '#4b2a7b'), (1.0, 1.2, '#b8860b'))
    for eps, w, color in cases:
        j = int(np.argmin(abs(d['w'] - w)))
        s = np.geomspace(0.08, 2.6, 400)
        y = np.array([scattering.decay(w, eps, q)[0] for q in s])
        a[2].plot(s / w, y, color=color, lw=2.2)
        a[2].plot(d['s'] / w, d[f'sim{eps}'][:, j], 'o', color=color, mfc='none', ms=5.5, mew=1.2)
        a[2].plot(s[y.argmax()] / w, y.max(), 'v', color='black', ms=6)
    a[2].set(xscale='log', yscale='log', xlim=(0.13, 2.2), ylim=(0.006, 1.6))
    a[2].set_xticks([0.2, 0.5, 1, 2], ['0.2', '0.5', '1', '2'])
    a[2].xaxis.set_minor_formatter(NullFormatter())
    a[2].grid(True, color='#e4e4e4')
    a[2].set_axisbelow(True)
    recol(a[0], {O: TH})
    q = quad(f, a)
    tag(a[0], 'A', 'Time between impacts')
    tag(a[1], 'B', 'Decay per container')
    tag(a[2], 'C', 'Decay against impact speed')
    lab(a[0], r'Time $\sigma t/D$', 'Probability density')
    lab(a[1], WY, r'Decay $\mathrm{Im}\,\kappa$')
    lab(a[2], r'Impact speed $\sigma/(\omega D)$', r'Decay $\mathrm{Im}\,\kappa$')
    for x in a[:2]:
        x.get_legend().remove()
    hh = lambda t: Line2D([], [], ls='', label=t)
    leg(
        q,
        h=[
            hh(r'(a), (b)  Simulation'),
            lin(G, '$s = 0.15$'),
            lin(INK, '$s = 0.52$'),
            lin(B, '$s = 1.5$'),
            hh(r'(a)  Theory'),
            lin(TH, 'Equation (8)'),
            hh(r'(b)  Theory, colours as above'),
            lin('#666666', 'Kinetic form (12)'),
            lin('#666666', 'Dashpot form (11)', '--', 0.9),
            hh(r'(c)  Kinetic form (12), circles: simulation'),
            *(lin(color, rf'$\varepsilon = {eps:g}$, $\omega = {w}\,\omega_0$') for eps, w, color in cases[::-1]),
            sym('v', 'black', 'Maximum of the theory', True, ms=3.6),
        ],
        loc='center left',
        fontsize=8,
    )
    finish(f, 9, 4.3)


def fig10():
    """Internal springs against the rigid impact."""
    f = load('2_springs_against_impact')
    a = np.array(f.axes[:6]).reshape(2, 3)
    h, l = a[0, 0].get_legend_handles_labels()
    strip(a[0])
    for x in a[1]:
        x.set_title('')
        lab(x, KX)
    for x, t in zip(a[:, 0], ('Relative motion', 'Container motion')):
        lab(x, None, t + '\n' + WY)
    for x in a.flat:
        x.get_legend() and x.get_legend().remove()
    N = {'Linear spring': 'Linear spring', 'Impact': 'Rigid impact'}
    nm = lambda t: 'Cubic spring $z^3$' if 'ubic' in t else '$z^{19}$ spring' if '19' in t else N.get(t, t)
    figleg(f, [sym(i.get_marker(), i.get_color(), nm(t)) for i, t in zip(h, l)], 4)
    finish(f, 10, 3.9)


def fig11():
    """Chain with weak energy loss."""
    f, a = panels('equations', 3)
    recol(a[0], {O: TH})
    H = [x.get_legend_handles_labels()[1] for x in a]
    q = quad(f, a)
    tag(a[0], 'A', 'Impact speed')
    tag(a[1], 'B', 'Container peak')
    tag(a[2], 'C', 'Both branches at three times')
    lab(a[0], r'Time $\omega_0 t$', 'Impact speed $s$')
    lab(a[1], r'Time $\omega_0 t$', r'Frequency $\omega/\Omega$')
    lab(a[2], KX, WY)
    for x in a:
        x.get_legend().remove()
    hh = lambda t: Line2D([], [], ls='', label=t)
    c = (G, B, INK)
    d = (B, G, INK)
    kp = [re.search(r'([\d.]+)π', t)[1] for t in H[1]]
    tm = [re.search(r't = (\d+), s = ([\d.]+)', t).groups() for t in H[2]]
    leg(
        q,
        h=[
            hh(r'(a)'),
            sym('o', INK, 'Simulation'),
            lin(TH, 'Equation (20)'),
            hh(r'(b)  Symbols: simulation, dotted: (21)'),
        ]
        + [lin(x, rf'$\kappa = {k}\,\pi$') for x, k in zip(c, kp)]
        + [hh(r'(c)  Symbols: simulation, lines: (10)')]
        + [lin(x, rf'$\omega_0 t = {t}$, $s = {s}$') for x, (t, s) in zip(d, tm)],
        loc='center left',
        fontsize=8.5,
    )
    finish(f, 11, 4.3)


def fig12():
    """Impact as a spring; one moving mass; trapped masses."""
    f = load('bouncing_mass')
    a = f.axes
    recol(a[0], {O: TH})
    recol(a[2], {O: TH})
    tag(a[0], 'A', 'Restoring force of the impacts')
    tag(a[1], 'B', 'Response of a bouncing mass')
    tag(a[2], 'C', r'One mass in a chain at rest, $\varepsilon = 0.05$')
    tag(a[3], 'D', 'Trapped masses')
    lab(a[0], r'Load $u = fD/(m_r\sigma^2)$', r'Mean position $\langle z\rangle/D$')
    lab(a[1], WY, r'$\mathrm{Re}\,G$')
    lab(a[2], r'Time $\omega_0 t$', r'Speed $/\,(D\omega_0)$')
    lab(a[3], r'Bouncing frequency $\omega/\omega_0$', r'Speed $/\,(D\omega_0)$')
    leg(
        a[0],
        {
            'Simulation, s = 0.3': 'Simulation, $s = 0.3$',
            'Simulation, s = 0.8': 'Simulation, $s = 0.8$',
            'Linear spring (5)': 'Linear spring (5)',
        },
        loc='lower right',
    )
    a[1].set_ylim(-3, 2.1)
    leg(
        a[1],
        {
            'All masses with one speed, w = 1': 'One common speed, (24)',
            'Gaussian speeds, s = 1': 'Gaussian speeds, (12)',
        },
        loc='upper right',
    )
    a[2].set_ylim(0, 4.4)
    leg(a[2], {'Simulation; numbers: start speed': 'Simulation'}, loc='upper left', ncols=2, columnspacing=0.8)
    for t in a[2].texts:
        t.set_fontsize(8)
        t.set_x(t.get_position()[0] - 1)
    a[2].set_xlim(0, 228)
    leg(
        a[3],
        {
            'Equation (C7), ε = 0.05': r'(C7), $\varepsilon = 0.05$',
            'Equation (C7), ε = 0.3': r'(C7), $\varepsilon = 0.3$',
        },
        loc='lower right',
    )
    finish(f, 12, 4.8)


def fig13():
    """Where the nonlinearity comes from."""
    f = load('nonlinearity')
    a = f.axes
    tag(a[0], 'A', 'Mean force on a wall')
    tag(a[1], 'B', 'Average contact stiffness')
    tag(a[2], 'C', 'Impact as a nonlinear spring')
    tag(a[3], 'D', 'Separation of two motions')
    lab(a[0], 'Relative speed $s$', 'Mean force $/\\,m_r$')
    lab(a[1], 'Energy / reference energy', 'Average stiffness $/\\,k$')
    lab(a[2], r'Mean position $\rho = \langle z\rangle/D$', r'Force $fD/(m_r\sigma^2)$')
    lab(a[3], 'Relative speed $s$', r'Growth rate $/\,\omega_0$')
    e = {f'ε = {q}': rf'$\varepsilon = {q}$' for q in ('0.1', '0.3', '1', '3')}
    leg(a[0], {**e, 'Law: m_r ⟨ż²⟩ / (2D)': r'$m_r\sigma^2/(2D)$'}, loc='upper left')
    leg(
        a[1],
        {
            t: re.sub(r'z([³¹⁹]+)', lambda m: '$z^{' + m[1].translate(str.maketrans('³¹⁹', '319')) + '}$', t).replace(
                ': exponent', ','
            )
            for t in a[1].get_legend_handles_labels()[1]
        },
        loc='upper left',
        title='Contact, exponent',
        title_fontsize=9.5,
    )
    leg(
        a[2],
        {
            'Exact mean law': 'Equation (22)',
            'Linear term 3q': 'Linear term of (23)',
            'Up to q⁵': r'(23) up to $\rho^5$',
            'Simulation, s = 0.3': 'Simulation, $s = 0.3$',
            'Simulation, s = 0.8': 'Simulation, $s = 0.8$',
        },
        loc='upper left',
    )
    leg(
        a[3],
        {
            'Impact, ε = 0.3': r'Impact, $\varepsilon = 0.3$',
            'Impact, ε = 1': r'Impact, $\varepsilon = 1$',
            'z³, ε = 0.3': r'$z^3$, $\varepsilon = 0.3$',
        },
        loc='upper left',
    )
    finish(f, 13, 4.8)


def fig14():
    """The spring of a single container, and the spectrum with and without a spring."""
    d = pk.load('container_springs')
    f, ax = plt.subplots(2, 2, layout='constrained')
    a, n = ax[0, 0], np.arange(1, 51)
    a.axhline(1, color=TH, lw=1.2, zorder=1)
    a.plot(n, d['short0.52'], 'o', mfc='none', color='grey', ms=2.8, mew=0.7)
    a.plot(n, d['long0.52'], 'o', color='black', ms=2.4)
    a.set(yscale='log', ylim=(0.08, 90), xlim=(0, 51))
    h = [sym('o', 'grey', r'during $10/\omega_0$'), sym('o', 'black', r'during $10^4/\omega_0$', True), lin(TH, 'average spring (5)')]
    tag(a, 'A')
    lab(a, 'Container number $n$', 'Stiffness / average')
    leg(a, h=h, loc='upper right', fontsize=7.5)
    a = ax[0, 1]
    a.axhline(1, color=TH, lw=1.2, zorder=1)
    for s, c in ((0.15, G), (0.52, 'black'), (1.5, B)):
        for i in (0, 2):
            a.plot(d['windows'], d[f'band{s}'][:, i], '-', color=c, lw=1.2)
        a.plot([], [], color=c, lw=1.2, label=f'$s = {s}$')
    a.set(xscale='log', yscale='log', ylim=(0.2, 3), xlim=(10, 1e4))
    a.set_yticks([0.25, 0.5, 1, 2], ['0.25', '0.5', '1', '2'])
    a.yaxis.set_minor_formatter(NullFormatter())
    tag(a, 'B')
    lab(a, r'Averaging time $\omega_0 t$', 'Stiffness / average')
    leg(a, loc='lower right', fontsize=7.5)
    a = ax[1, 0]
    a.axhline(1, color=TH, lw=1.2, zorder=1)
    for v, ls in ((1.5, '--'), (3.5, '-')):
        for i, c, m in ((0, OR, 'o'), (1, BL, 's')):
            a.plot(d['time'], d[f'strike{v}'][i], ls=ls, marker=m, ms=2.2, color=c, lw=1.1)
    a.set(xscale='log', yscale='log', ylim=(0.07, 6e3), xlim=(12, 3000))
    a.set_yticks([0.1, 1, 10, 100])
    h = [
        lin(OR, 'container 1'),
        lin(BL, 'containers 11 to 50'),
        lin('#666666', r'strike $\alpha = 1.5$', '--', 1.1),
        lin('#666666', r'strike $\alpha = 3.5$', '-', 1.1),
    ]
    tag(a, 'C')
    lab(a, r'Time after the strike $\omega_0 t$', 'Stiffness / average')
    leg(a, h=h, loc='upper right', fontsize=7.5)
    a, w, j = ax[1, 1], d['w'], 30
    density = lambda S, k: pk.smooth(S[:, j], k) / S[:, j].sum() / w[1]
    a.plot(w, density(d['same'], 3), color=TH, lw=0.9)
    a.plot(w, density(d['own'], 9), color='#b8860b', lw=1.1)
    a.plot(w[::5], density(d['real'], 9)[::5], 'o', mfc='none', color='black', ms=2.4, mew=0.6)
    a.plot(w, density(d['flights'], 9), color='#7b4fb0', lw=1.3)
    a.set(yscale='log', ylim=(3e-3, 4e3), xlim=(0, 3))
    a.set_yticks([0.01, 0.1, 1, 10])
    h = [
        sym('o', 'black', 'real impacts'),
        lin('#7b4fb0', 'free flights (12), no spring'),
        lin(TH, 'one spring for all'),
        lin('#b8860b', 'own spring in each container'),
    ]
    tag(a, 'D')
    lab(a, WY, 'Spectrum of relative motion')
    leg(a, h=h, loc='upper right', fontsize=7.5)
    for a in ax.flat:
        a.grid(True, color='#e4e4e4')
        a.set_axisbelow(True)
    finish(f, 14, 4.6)


def figB1():
    """Strong energy loss."""
    f = load('strong_loss')
    a = f.axes
    tag(a[0], 'A', 'Impact speed')
    tag(a[1], 'B', 'Energy of the waves, $r = 0.7$')
    tag(a[2], 'C', 'Amplitude of one long wave')
    tag(a[3], 'D', 'Both branches, $r = 0.7$')
    T = r'Time $\omega_0 t$'
    lab(a[0], T, 'Impact speed $s$')
    lab(a[1], T, 'Energy / start value')
    lab(a[2], T, 'Amplitude / start value')
    lab(a[3], KX, WY)
    M = lambda t: re.sub(
        r'r = ([\d.]+)', r'$r = \1$', re.sub(r'ω0 t = (\d+), s = ([\d.]+)', r'$\\omega_0 t = \1$, $s = \2$', t)
    )
    for i, x in enumerate(a):
        h, l = x.get_legend_handles_labels()
        h = [lin(q.get_color(), M(t)) for q, t in zip(h, l)]
        if i == 0:
            h += [lin('#666666', '(B4)'), lin('#666666', '(20)', ':')]
        leg(
            x,
            h=h,
            loc=('lower left', 'lower left', 'upper right', 'center right')[i],
            handlelength=1 if i == 3 else 1.5,
        )
    a[3].get_legend().set_bbox_to_anchor((1, 0.43), a[3].transAxes)
    finish(f, 'B1', 4.7)


if __name__ == '__main__':
    for name in sys.argv[1:] or ['3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', 'B1']:
        globals()['fig' + name]()
