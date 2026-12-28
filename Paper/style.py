"""
style.py
--------
Style of the figures in the paper: text width 5.17 inches, 8-9.5 pt lettering, vector PDF.
Equation numbers in the figures are those of the paper.
"""

import os
import pickle
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Case_Comparison'))
import compare_cases as cc

OUT = os.path.join(HERE, '..', 'Results_Case_Comparison', 'paper')
RAW, DATA, FIGURES = (os.path.join(OUT, d) for d in ('raw', 'data', 'figures'))
for _d in (RAW, DATA, FIGURES):
    os.makedirs(_d, exist_ok=True)

W = 5.17
INK = cc.INK


def installed_serif():
    """Liberation Serif (as in the paper) or the closest font that is installed."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in ('Liberation Serif', 'Times New Roman', 'STIXGeneral') if f in names), 'DejaVu Serif')


SERIF = installed_serif()
plt.rcParams.update(
    {
        'svg.fonttype': 'none',
        'font.family': SERIF,
        'mathtext.fontset': 'custom',
        'mathtext.rm': SERIF,
        'mathtext.it': SERIF + ':italic',
        'mathtext.bf': SERIF + ':bold',
        'mathtext.fallback': 'stix',
        'mathtext.cal': SERIF + ':italic',
        'pdf.fonttype': 42,
        'savefig.bbox': None,
        'savefig.dpi': 450,
        'font.size': 9,
    }
)
KX, WY = r'Wavenumber $\kappa/\pi$', r'Frequency $\omega/\omega_0$'
O, B, G = '#f47230', '#257de0', '#00b894'
TH, BL, OR = '#dc143c', '#1f77b4', '#ff7f0e'  # average spring; lower branch; upper branch
FF = '#7b4fb0'  # free flights, no spring (kinetic form)
MAP = {O: OR, B: BL, G: '#2ca02c', '#191919': 'black', '#0e3d7e': '#9467bd', '#6aabf1': '#17becf', '#b23a8f': '#8c564b'}


def load(name):
    """A figure kept by simulate.py, without its headline and common legend."""
    with open(os.path.join(RAW, name + '.pkl'), 'rb') as file:
        f = pickle.load(file)
    if f._suptitle:
        f._suptitle.remove()
        f._suptitle = None
    for legend in list(f.legends):
        legend.remove()
    return f


def write(f, name):
    for ending in ('pdf', 'png'):
        f.savefig(os.path.join(FIGURES, f'{name}.{ending}'), dpi=450 if ending == 'pdf' else 200)
    print('Saved:', name)


def tag(ax, L, t='', size=9.5):
    """Letter of a panel; the description t is only drawn on panels without a letter."""
    t = '' if L else t
    L = f'({L.lower()})' if L else ''
    ax.set_title('', loc='center')
    ax.set_title(L + t, loc='left' if L else 'center', fontsize=size, color=INK, pad=4)


def lab(ax, x=None, y=None):
    if x is not None:
        ax.set_xlabel(x)
    if y is not None:
        ax.set_ylabel(y)


def thin(ax, ls=0.62, ms=0.62):
    for l in ax.lines + [q for c in ax.containers if hasattr(c, 'lines') for q in c.lines[1] if q is not None]:
        if getattr(l, '_t', 0):
            continue
        l._t = 1
        l.set_linewidth(max(0.7, l.get_linewidth() * ls))
        l.set_markersize(max(1.8, l.get_markersize() * ms))
        l.set_markeredgewidth(min(0.8, l.get_markeredgewidth() * 0.75))


def leg(ax, names=None, h=None, **k):
    thin(ax)
    if h is None:
        h, l = ax.get_legend_handles_labels()
    else:
        l = [q.get_label() for q in h]
    if ax.get_legend():
        ax.get_legend().remove()
    k = {
        'fontsize': 8,
        'handlelength': 1.5,
        'labelspacing': 0.3,
        'borderpad': 0.2,
        'handletextpad': 0.5,
        'borderaxespad': 0.4,
        'framealpha': 0.85,
        'frameon': True,
        'edgecolor': '#cccccc',
        'fancybox': True,
        **k,
    }
    L = ax.legend(h, [(names or {}).get(x, x) for x in l], **k)
    L.get_frame().set_linewidth(0.6)
    return L


def sym(marker, color, label, fill=False, ms=3.2):
    return Line2D([], [], ls='', marker=marker, color=color, mfc=color if fill else 'none', mew=0.8, ms=ms, label=label)


def lin(color, label, ls='-', lw=1.3):
    return Line2D([], [], color=color, ls=ls, lw=lw, label=label)


def figleg(f, h, n):
    f._fl = f.legend(
        handles=h,
        loc='outside lower center',
        ncols=n,
        fontsize=8,
        handlelength=1.6,
        columnspacing=1.2,
        handletextpad=0.5,
        frameon=True,
        edgecolor='#cccccc',
        fancybox=True,
        borderpad=0.35,
        borderaxespad=0.2,
    )
    f._fl.get_frame().set_linewidth(0.6)


def finish(f, k, h, thinning=True):
    recolour(f)
    f.set_size_inches(W, h)
    for ax in f.axes:
        if thinning:
            thin(ax)
        ax.tick_params(labelfontfamily=SERIF, labelsize=8, length=2, width=0.5, pad=2, colors='black', which='both')
        ax.tick_params(length=1.2, which='minor')
        if abs(ax.get_xlim()[1] - 1) < 0.06 and 'kappa/' in ax.get_xlabel():
            ax.set_xticks([0, 0.5, 1], ['0', '0.5', '1'])
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_size(9)
        ax.xaxis.labelpad = 2
        ax.yaxis.labelpad = 2
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.6)
            s.set_color('black')
        for g in ax.get_xgridlines() + ax.get_ygridlines():
            g.set_linewidth(0.4)
    f.canvas.draw()
    for t in f.findobj(Text):
        t.set_fontfamily(SERIF)
        t.set_math_fontfamily('custom')
    if f.get_layout_engine():
        f.get_layout_engine().set(w_pad=0.025, h_pad=0.03, wspace=0.03, hspace=0.04)
    f.canvas.draw()
    write(f, f'Fig{k}')


def recol(ax, m):
    for l in ax.lines:
        e = l.get_markeredgecolor()
        l.set_color(m.get(to_hex(l.get_color()), l.get_color()))
        l.set_markeredgecolor(m.get(to_hex(e), e))


def recolour(f):
    for l in f.findobj(Line2D):
        l.set_color(MAP.get(to_hex(l.get_color()), l.get_color()))
        for g, w in ((l.get_markerfacecolor, l.set_markerfacecolor), (l.get_markeredgecolor, l.set_markeredgecolor)):
            if not isinstance(g(), str) or g() != 'none':
                w(MAP.get(to_hex(g()), g()))
    for c in f.findobj(LineCollection):
        c.set_color([MAP.get(to_hex(q), q) for q in c.get_colors()])
    for p in f.findobj(Patch):
        a = p.get_facecolor()
        if to_hex(a) in MAP:
            p.set_facecolor((*to_rgb(MAP[to_hex(a)]), a[3]))


NAMES = (('Low', 0.15), ('Medium', 0.52), ('High', 1.5))


def strip(a, title=True):
    for x, (n, s) in zip(a, NAMES):
        tag(x, '', f'{n} speed, $s = {s}$')
