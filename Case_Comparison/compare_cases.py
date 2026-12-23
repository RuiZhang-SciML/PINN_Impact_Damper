"""
compare_cases.py
----------------
Compare the results written by solve_cases.py.

Run from the repository root:
    python Case_Comparison/compare_cases.py
    python Case_Comparison/compare_cases.py --tag baseline --cases linear impact

Figures and tables (Results_Case_Comparison/<tag>/Comparison/):
  1_displacement.png       first, middle and last container against time
  2_space_time.png         container velocity along the chain
  3_dispersion.png         measured dispersion maps with the linear theory
  4_internal_energy.png    share of the energy held by the internal masses
  5_output_spectrum.png    velocity spectrum of the last three containers
  6_summary.png            main metrics side by side
  summary.csv              all metrics
  dispersion_peaks.csv     measured peak frequency for every wavenumber

Wavenumbers use a cosine transform along the chain, because cos(kappa (i - 1/2))
with kappa = j pi / N are the exact mode shapes of a free-free chain (a plain FFT
assumes a periodic chain). Peaks are picked without using the theory.
For the impact cases the maps are spectral signatures: a nonlinear chain has no
single amplitude-independent dispersion relation.
"""

import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.fft import dct
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

CASES = ['linear', 'locked', 'resonator', 'impact', 'resonator_impact']
LABEL = {'linear': 'Linear (no internal mass)', 'locked': 'Locked internal mass',
         'resonator': 'Spring', 'impact': 'Impact', 'resonator_impact': 'Spring + impact'}
INK, MUTED, GRID = '#191919', '#8a8a8a', '#e4e4e4'
STYLE = {'linear': (INK, '-'), 'locked': (MUTED, '--'), 'resonator': ('#257de0', '-'),
         'impact': ('#f47230', '-'), 'resonator_impact': ('#00b894', '-')}
SPEED_BLUES = ['#84b9f3', '#257de0', '#0e3d7e']
SEQUENTIAL = LinearSegmentedColormap.from_list(
    'blues', ['#ffffff', '#cce3fd', '#6aabf1', '#257de0', '#0e3d7e'])
DIVERGING = LinearSegmentedColormap.from_list(
    'blue_red', ['#0e3d7e', '#338ced', '#f2f2f2', '#ec4647', '#8c1c1d'])

plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 10.5, 'axes.edgecolor': '#bdbdbd',
    'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': '#666666',
    'ytick.color': '#666666', 'axes.spines.top': False, 'axes.spines.right': False,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'legend.frameon': False, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
})


# =============================================================================
# Data
# =============================================================================

def load(tag, cases):
    """{(case, |v0|): result}; refuses to mix runs with different parameters."""
    folder = os.path.join('Results_Case_Comparison', tag)
    data = {}
    for path in sorted(glob.glob(os.path.join(folder, '*_v*.npz'))):
        with np.load(path) as f:
            r = {key: f[key] for key in f.files}
        r['case'], r['v0'] = str(r['case']), float(r['v0'])
        if r['case'] in cases:
            data[r['case'], abs(r['v0'])] = r
    if not data:
        raise SystemExit(f'No results in {folder}/. Run solve_cases.py first.')
    first = next(iter(data.values()))
    params = {k[2:]: float(v) for k, v in first.items() if k.startswith('p_')}
    for key, r in data.items():
        if any(float(r[f'p_{k}']) != v for k, v in params.items()):
            raise SystemExit(f'{key} was solved with different parameters. '
                             'Use a separate --tag for each parameter set.')
    params['ndof'] = int(params['ndof'])
    speeds = sorted({v for _, v in data})
    present = [c for c in CASES if any(c == k for k, _ in data)]
    return data, params, present, speeds, folder


# =============================================================================
# Linear theory
# =============================================================================

def theory(case, kappa, p):
    """Branch frequencies omega(kappa) of the linear problem."""
    k_chain = 2.0 * p['k'] * (1.0 - np.cos(kappa))
    bare = np.sqrt(k_chain / p['m'])
    locked = np.sqrt(k_chain / (p['m'] + p['mu']))
    if case == 'linear':
        return [bare]
    if case == 'locked':
        return [locked]
    if case == 'impact':
        return [bare, locked]             # limits: masses never / always carried
    # mass-in-mass: m mu w^4 - [mu (K + k_in) + m k_in] w^2 + K k_in = 0
    m, mu, k_in = p['m'], p['mu'], p['k_in']
    b = mu * (k_chain + k_in) + m * k_in
    root = np.sqrt(np.maximum(b * b - 4.0 * m * mu * k_chain * k_in, 0.0))
    optical = np.sqrt((b + root) / (2.0 * m * mu))
    acoustic = np.sqrt(k_chain * k_in / (m * mu)) / optical
    return [acoustic, optical]


def plot_limit(cases, p):
    """Upper frequency of the dispersion and spectrum figures [rad/s]."""
    return 1.35 * max(b.max() for c in cases for b in theory(c, np.array([np.pi]), p))


def band_gap(p):
    """(lower, upper) edge of the resonator band gap [rad/s]."""
    return (float(theory('resonator', np.array([np.pi]), p)[0][0]),
            float(theory('resonator', np.array([0.0]), p)[1][0]))


# =============================================================================
# Signal processing
# =============================================================================

def dispersion_map(r):
    """kappa_j, omega and power of container velocity, per spatial mode j >= 1."""
    q = dct(r['vx'], type=2, axis=1, norm='ortho')[:, 1:]    # j = 0: rigid body
    q = (q - q.mean(0)) * np.hanning(len(q))[:, None]
    omega = 2 * np.pi * np.fft.rfftfreq(len(q), r['t'][1] - r['t'][0])
    power = np.abs(np.fft.rfft(q, axis=0))**2
    n = r['vx'].shape[1]
    return np.pi * np.arange(1, n) / n, omega, power


def pick_peaks(case, omega, power, top, floor=1e-3):
    """
    Strongest local maxima below top per wavenumber: up to 2 with a spring,
    otherwise 1. The limit keeps out the fast rattling of single internal
    masses, about pi * speed / (2 D), which is not a wave along the chain.
    """
    power = power[omega <= top]
    n_max = 2 if case.startswith('resonator') else 1
    picked = []
    for j in range(power.shape[1]):
        col = power[:, j]
        idx, _ = find_peaks(col, height=floor * col.max())
        best = idx[np.argsort(col[idx])[::-1][:n_max]]
        picked.append(sorted(omega[best]))
    return picked


def output_spectrum(r, width=0.08):
    """Velocity power of the last three containers, smoothed over width rad/s."""
    v = r['vx'][:, -3:] - r['vx'].mean(1, keepdims=True)
    dt = r['t'][1] - r['t'][0]
    window = np.hanning(len(v))
    omega = 2 * np.pi * np.fft.rfftfreq(len(v), dt)
    power = np.sum(np.abs(np.fft.rfft(v * window[:, None], axis=0))**2, axis=1)
    power *= 2 * dt / (2 * np.pi * np.sum(window**2))        # (m/s)^2 per rad/s
    return omega, uniform_filter1d(power, max(1, int(round(width / omega[1]))))


def metrics(r, p):
    t, v0 = r['t'], abs(r['v0'])
    chain = r['E_chain_kin'] + r['E_chain_pot']
    internal = r['E_int_kin'] + r['E_int_pot']
    E0 = chain[0] + internal[0]
    late = t >= 0.5 * t[-1]
    # First pass: long-wave speed of the bare chain is sqrt(k/m) cells per second.
    first_pass = t <= 1.5 * p['ndof'] / np.sqrt(p['k'] / p['m'])
    omega, S = output_spectrum(r)
    lo, hi = band_gap(p)
    in_gap = (omega >= lo) & (omega <= hi)
    return {
        'case': r['case'], 'v0': r['v0'], 'n_impacts': len(r['impacts']),
        'peak_last_velocity_first_pass_over_v0': np.abs(r['vx'][first_pass, -1]).max() / v0,
        'rms_last_velocity_over_v0': np.sqrt(np.mean(r['vx'][:, -1]**2)) / v0,
        'chain_energy_share_second_half': np.mean(chain[late]) / E0,
        'internal_energy_share_second_half': np.mean(internal[late]) / E0,
        'output_power_share_in_resonator_gap': S[in_gap].sum() / S.sum(),
        'max_gap_travel_m': 0.0 if r['case'] in ('linear', 'locked')
        else np.abs(r['x'] - r['y']).max(),
        'energy_change_percent': 100 * ((chain[-1] + internal[-1]) / E0 - 1),
    }


# =============================================================================
# Figures
# =============================================================================

def panel_grid(rows, cols, w, h, **kw):
    return plt.subplots(rows, cols, figsize=(w * cols, h * rows), squeeze=False,
                        layout='constrained', **kw)


def line(ax, case, x, y, lw=1.6):
    color, dash = STYLE[case]
    ax.plot(x, y, color=color, ls=dash, lw=lw, label=LABEL[case],
            zorder=2 if case in ('linear', 'locked') else 3)


def speed_title(data, s):
    title = f'|v0| = {s:g} m/s'
    r = data.get(('resonator_impact', s))
    if r is not None and len(r['impacts']) == 0 and ('resonator', s) in data:
        title += '\n(wall never reached: Spring + impact = Spring)'
    return title


def shared_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(labels))


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print('Saved:', path)


def fig_displacement(data, p, cases, speeds, out):
    n = p['ndof']
    dofs = list(dict.fromkeys([0, n // 2 - 1, n - 1]))
    fig, axes = panel_grid(len(dofs), len(speeds), 4.6, 2.2, sharex=True, sharey='row')
    for col, s in enumerate(speeds):
        for row, i in enumerate(dofs):
            ax = axes[row, col]
            for c in cases:
                if (c, s) in data:
                    r = data[c, s]
                    line(ax, c, r['t'], r['x'][:, i] / s, 1.2)
            ax.grid(True)
            if col == 0:
                ax.set_ylabel(f'Container {i + 1}\nx / |v0|  (s)')
        axes[0, col].set_title(speed_title(data, s))
        axes[-1, col].set_xlabel('Time (s)')
    shared_legend(fig, axes[0, 0])
    fig.suptitle('Container displacement, divided by the initial speed')
    save(fig, out, '1_displacement.png')


def fig_maps(data, cases, speeds, draw, title, bar_label, out, name, xlabel, ylabel):
    fig, axes = panel_grid(len(speeds), len(cases), 3.1, 2.7, sharex=True, sharey=True)
    image = None
    for row, s in enumerate(speeds):
        for col, c in enumerate(cases):
            ax = axes[row, col]
            if (c, s) in data:
                image = draw(ax, data[c, s])
            else:
                ax.text(0.5, 0.5, 'not solved', ha='center', transform=ax.transAxes)
            if row == 0:
                ax.set_title(LABEL[c])
            if row == len(speeds) - 1:
                ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel(f'|v0| = {s:g} m/s\n{ylabel}')
    fig.colorbar(image, ax=axes, label=bar_label, shrink=0.6, pad=0.01)
    fig.suptitle(title)
    save(fig, out, name)


def fig_space_time(data, p, cases, speeds, out):
    def draw(ax, r):
        return ax.imshow(r['vx'] / abs(r['v0']), aspect='auto', origin='lower',
                         cmap=DIVERGING, vmin=-0.4, vmax=0.4, interpolation='nearest',
                         extent=[0.5, p['ndof'] + 0.5, 0, r['t'][-1]])
    fig_maps(data, cases, speeds, draw, 'Container velocity along the chain',
             'velocity / |v0|  (colours saturate at ±0.4)', out, '2_space_time.png',
             'Container', 'Time (s)')


def fig_dispersion(data, p, cases, speeds, peaks, out):
    top = plot_limit(cases, p)
    fine = np.linspace(0, np.pi, 300)

    def draw(ax, r):
        kappa, omega, power = dispersion_map(r)
        view = omega <= top
        db = 10 * np.log10(power[view] / power.max(0) + 1e-12)
        im = ax.pcolormesh(kappa / np.pi, omega[view], db, cmap=SEQUENTIAL,
                           vmin=-30, vmax=0, shading='nearest')
        for q, w in enumerate(theory(r['case'], fine, p)):
            reference = r['case'] == 'impact'
            ax.plot(fine / np.pi, w, color='#f47230', lw=1.4,
                    ls=['--', ':'][q] if reference else '-')
        pts = [(k / np.pi, w) for k, ws in zip(kappa, peaks[r['case'], abs(r['v0'])])
               for w in ws]
        ax.plot(*np.array(pts).T, 'o', ms=4.2, mfc='white', mec=INK, mew=0.9)
        ax.set_ylim(0, top)
        ax.set_xlim(0, 1)
        return im

    fig, axes = panel_grid(len(speeds), len(cases), 3.1, 2.9, sharex=True, sharey=True)
    im = None
    for row, s in enumerate(speeds):
        for col, c in enumerate(cases):
            ax = axes[row, col]
            if (c, s) in data:
                im = draw(ax, data[c, s])
            if row == 0:
                ax.set_title(LABEL[c])
        axes[row, 0].set_ylabel(f'|v0| = {s:g} m/s\nω (rad/s)')
    for ax in axes[-1]:
        ax.set_xlabel('κ / π')
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01,
                 label='Velocity power (dB, each κ scaled to its own maximum)')
    fig.legend(handles=[
        Line2D([], [], marker='o', ls='', ms=5, mfc='white', mec=INK, label='Measured peak'),
        Line2D([], [], color='#f47230', label='Linear theory of that case'),
        Line2D([], [], color='#f47230', ls='--', label='Impact: chain without internal mass'),
        Line2D([], [], color='#f47230', ls=':', label='Impact: chain with locked internal mass'),
    ], loc='outside lower center', ncols=4)
    fig.suptitle('Dispersion: measured maps and linear theory')
    save(fig, out, '3_dispersion.png')


def fig_internal_energy(data, cases, speeds, out, smooth=5.0):
    shown = [c for c in cases if c != 'linear']
    if not shown:
        return
    fig, axes = panel_grid(1, len(speeds), 4.6, 3.2, sharey=True)
    for ax, s in zip(axes[0], speeds):
        for c in shown:
            if (c, s) not in data:
                continue
            r = data[c, s]
            internal = r['E_int_kin'] + r['E_int_pot']
            total = internal + r['E_chain_kin'] + r['E_chain_pot']
            n_avg = max(1, int(smooth / (r['t'][1] - r['t'][0])))
            line(ax, c, r['t'], 100 * uniform_filter1d(internal / total, n_avg), 1.8)
        ax.set_title(speed_title(data, s))
        ax.set_xlabel('Time (s)')
        ax.set_ylim(0, None)
        ax.grid(True, axis='y')
    axes[0, 0].set_ylabel('Energy in internal masses (%)')
    shared_legend(fig, axes[0, 0])
    fig.suptitle(f'Share of the current energy held by the internal masses ({smooth:g} s average)')
    save(fig, out, '4_internal_energy.png')


def fig_output_spectrum(data, p, cases, speeds, out):
    lo, hi = band_gap(p)
    top = plot_limit(cases, p)
    fig, axes = panel_grid(1, len(speeds), 4.6, 3.4, sharey=True)
    for ax, s in zip(axes[0], speeds):
        ax.axvspan(lo, hi, color='#efefef', lw=0, label='Band gap of the spring case')
        for c in cases:
            if (c, s) in data:
                omega, S = output_spectrum(data[c, s])
                view = omega <= top
                line(ax, c, omega[view], S[view] / s**2)
        ax.set_yscale('log')
        ax.set_xlim(0, top)
        ax.set_title(speed_title(data, s))
        ax.set_xlabel('ω (rad/s)')
        ax.grid(True, axis='y')
    axes[0, 0].set_ylabel('Velocity power / v0²  (s)')
    shared_legend(fig, axes[0, 0])
    fig.suptitle('Velocity spectrum at the far end (last three containers)')
    save(fig, out, '5_output_spectrum.png')


def fig_summary(rows, cases, speeds, out):
    panels = [('peak_last_velocity_first_pass_over_v0', 'Peak velocity of last container,\nfirst pass, / |v0|', 1),
              ('rms_last_velocity_over_v0', 'RMS velocity of last container,\nwhole run, / |v0|', 1),
              ('chain_energy_share_second_half', 'Energy left in the chain,\nsecond half of the run (% of E0)', 100)]
    fig, axes = panel_grid(1, len(panels), 4.2, 0.55 * len(cases) + 1.2, sharey=True)
    ramp = LinearSegmentedColormap.from_list('v', SPEED_BLUES)
    offsets = np.linspace(-0.2, 0.2, len(speeds)) if len(speeds) > 1 else [0.0]
    for ax, (key, title, scale) in zip(axes[0], panels):
        for q, s in enumerate(speeds):
            pts = [(scale * r[key], cases.index(r['case']) + offsets[q])
                   for r in rows if abs(r['v0']) == s]
            ax.plot(*np.array(pts).T, 'o', ms=8, mec='white', mew=1,
                    color=ramp(q / max(len(speeds) - 1, 1)), label=f'|v0| = {s:g} m/s')
        ax.set_title(title)
        ax.set_yticks(range(len(cases)), [LABEL[c] for c in cases])
        ax.set_xlim(0, None)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(True, axis='x')
    axes[0, 0].set_ylim(len(cases) - 0.5, -0.5)
    shared_legend(fig, axes[0, 0])
    save(fig, out, '6_summary.png')


# =============================================================================
# Main
# =============================================================================

def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', path)


def main():
    ap = argparse.ArgumentParser(description='Compare the cases from solve_cases.py.')
    ap.add_argument('--tag', default='baseline', help='Results subfolder to read')
    ap.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    a = ap.parse_args()

    data, p, cases, speeds, folder = load(a.tag, a.cases)
    out = os.path.join(folder, 'Comparison')
    os.makedirs(out, exist_ok=True)
    lo, hi = band_gap(p)
    print(f'Resonator band gap (linear theory): {lo:.3f} to {hi:.3f} rad/s')

    rows, peak_rows, peaks = [], [], {}
    for s in speeds:
        for c in cases:
            if (c, s) not in data:
                continue
            r = data[c, s]
            rows.append(metrics(r, p))
            kappa, omega, power = dispersion_map(r)
            peaks[c, s] = pick_peaks(c, omega, power, plot_limit(cases, p))
            branches = theory(c, kappa, p)
            errors = []
            for j, found in enumerate(peaks[c, s]):
                for w in found:
                    nearest = min((b[j] for b in branches), key=lambda b: abs(b - w))
                    errors.append(abs(w - nearest))
                    peak_rows.append({'case': c, 'v0': r['v0'], 'kappa_over_pi': kappa[j] / np.pi,
                                      'omega_measured': w, 'omega_nearest_linear_theory': nearest})
            print(f'{c:17s} |v0|={s:<5g} impacts={len(r["impacts"]):5d}  '
                  f'peak distance from linear theory: median {np.median(errors):.3f}, '
                  f'max {np.max(errors):.3f} rad/s (resolution {omega[1]:.3f})')
    write_csv(os.path.join(out, 'summary.csv'), rows)
    write_csv(os.path.join(out, 'dispersion_peaks.csv'), peak_rows)

    fig_displacement(data, p, cases, speeds, out)
    fig_space_time(data, p, cases, speeds, out)
    fig_dispersion(data, p, cases, speeds, peaks, out)
    fig_internal_energy(data, cases, speeds, out)
    fig_output_spectrum(data, p, cases, speeds, out)
    fig_summary(rows, cases, speeds, out)


if __name__ == '__main__':
    main()
