"""
dispersion_pinn_impact_fields_transmission.py
---------------------------------
Post-processing for the PINN impact-damper chain.

This version follows the same field-based idea as dispersion_2mass_chain.py:
  - x(t,i): main-chain / external displacement field
  - y(t,i): internal impactor displacement field
  - z(t,i)=x(t,i)-y(t,i): relative gap field used for impact detection

It loads saved PINN impact results from Results_free_free_100s/ and creates:
  1. 2-D FFT dispersion-like maps for x, y, z, or all fields.
  2. A three-field summary figure with x/y/z side by side.
  3. Optional ridge/peak extraction from each selected field.
  4. Per-DOF FFT and space-time fields for the selected field(s).
  5. Energy component plot from the raw physical variables.
  6. Energy transmission (input-side vs output-side DOFs) and T(omega).

Important:
  The PINN driver stores ~100 samples per segment whatever the segment length,
  so the saved time grid is NOT uniform. Every FFT and space-time plot here uses
  data resampled to a uniform step (--dt-resample). Time integrals and energy
  plots use the raw samples.

  For the nonlinear impact system, the maps should be interpreted as
  spatiotemporal spectral signatures, not a strict linear dispersion relation.

Run examples:
  python dispersion_pinn_impact_fields_transmission.py
  python dispersion_pinn_impact_fields_transmission.py --case high --field all --prefer npz
  python dispersion_pinn_impact_fields_transmission.py --case high --field z --extract-method ridge
  python dispersion_pinn_impact_fields_transmission.py --case high --field all --rigid-mode remove
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from scipy.signal import find_peaks
    HAS_FIND_PEAKS = True
except Exception:
    HAS_FIND_PEAKS = False

try:
    from scipy.io import loadmat
    HAS_LOADMAT = True
except Exception:
    HAS_LOADMAT = False


# =============================================================================
# Defaults matching the current impact simulation scripts
# =============================================================================

N_DOF = 20
M_X = 1.0
M_Y = 0.3
K_X = 1.0
D = 1.0
INPUT_VELOCITY_CASES = ['low', 'medium', 'high']
BASE_DIR = 'Results_free_free_100s'
DISP_DIR = os.path.join(BASE_DIR, 'Dispersion_PINN_Impact_Fields')
SOURCE_LABEL = 'PINN impact'
# Larger default y-axis range to inspect possible high-frequency modes.
# The analytical monoatomic reference has max omega=2*sqrt(k/m); using
# a factor >1 leaves visible room above the linear reference branch.
DEFAULT_OMEGA_FACTOR = 2.5
# Uniform time step [s] used to resample the saved (non-uniform) PINN output.
DEFAULT_DT_RESAMPLE = 0.01

# np.trapz was removed in NumPy 2; np.trapezoid does not exist in NumPy 1.
_trapezoid = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


# =============================================================================
# Data loader
# =============================================================================

def _first_key(keys, candidates):
    for key in candidates:
        if key in keys:
            return key
    return None


def _standardize_matrix(a, nt, name):
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a.reshape(nt, -1)
    if a.shape[0] != nt and a.shape[1] == nt:
        a = a.T
    if a.shape[0] != nt:
        raise ValueError(f'{name} must be Nt x n_dof. Got {a.shape}, Nt={nt}')
    return a


def _load_npz(path):
    raw = np.load(path, allow_pickle=True)
    keys = set(raw.files)

    t_key = _first_key(keys, ['t', 't_total', 'time'])
    x_key = _first_key(keys, ['x', 'x_total', 'x_PINN_total', 'u'])
    xt_key = _first_key(keys, ['xt', 'xt_total', 'xt_PINN_total', 'v', 'vel'])
    if t_key is None or x_key is None or xt_key is None:
        raise KeyError(f'{path} must contain t/x/xt-like keys. Available: {raw.files}')

    t = np.asarray(raw[t_key], dtype=float).reshape(-1)
    x = _standardize_matrix(raw[x_key], len(t), x_key)
    xt = _standardize_matrix(raw[xt_key], len(t), xt_key)

    y_key = _first_key(keys, ['y', 'y_total', 'y_PINN_total'])
    yt_key = _first_key(keys, ['yt', 'yt_total', 'yt_PINN_total'])
    e_key = _first_key(keys, ['energy_total', 'E', 'E_total'])
    v_key = _first_key(keys, ['v_input', 'v_in', 'v0'])

    y = _standardize_matrix(raw[y_key], len(t), y_key) if y_key else None
    yt = _standardize_matrix(raw[yt_key], len(t), yt_key) if yt_key else None
    energy_total = np.asarray(raw[e_key], dtype=float).reshape(-1) if e_key else None
    v_in = float(np.asarray(raw[v_key]).reshape(-1)[0]) if v_key else float(xt[0, 0])

    return {'t': t, 'x': x, 'xt': xt, 'y': y, 'yt': yt,
            'energy_total': energy_total, 'v_in': v_in, 'file': path}


def _load_mat(path):
    if not HAS_LOADMAT:
        raise ImportError('scipy.io.loadmat is required to read .mat files.')
    raw = loadmat(path)
    keys = set(raw.keys())

    t_key = _first_key(keys, ['t', 't_total', 'time'])
    x_key = _first_key(keys, ['x', 'x_total', 'x_PINN_total', 'u'])
    xt_key = _first_key(keys, ['xt', 'xt_total', 'xt_PINN_total', 'v', 'vel'])
    if t_key is None or x_key is None or xt_key is None:
        raise KeyError(f'{path} must contain t/x/xt-like keys. Available: {sorted(keys)}')

    t = np.asarray(raw[t_key], dtype=float).reshape(-1)
    x = _standardize_matrix(raw[x_key], len(t), x_key)
    xt = _standardize_matrix(raw[xt_key], len(t), xt_key)

    y_key = _first_key(keys, ['y', 'y_total', 'y_PINN_total'])
    yt_key = _first_key(keys, ['yt', 'yt_total', 'yt_PINN_total'])
    e_key = _first_key(keys, ['energy_total', 'E', 'E_total'])
    v_key = _first_key(keys, ['v_input', 'v_in', 'v0'])

    y = _standardize_matrix(raw[y_key], len(t), y_key) if y_key else None
    yt = _standardize_matrix(raw[yt_key], len(t), yt_key) if yt_key else None
    energy_total = np.asarray(raw[e_key], dtype=float).reshape(-1) if e_key else None
    v_in = float(np.asarray(raw[v_key]).reshape(-1)[0]) if v_key else float(xt[0, 0])

    return {'t': t, 'x': x, 'xt': xt, 'y': y, 'yt': yt,
            'energy_total': energy_total, 'v_in': v_in, 'file': path}


def load_case(case, n_dof=N_DOF, prefer='mat'):
    stem = f'pinn_free_free_{n_dof}dof_{case}'
    mat_path = os.path.join(BASE_DIR, stem + '.mat')
    npz_path = os.path.join(BASE_DIR, stem + '.npz')
    order = [mat_path, npz_path] if prefer == 'mat' else [npz_path, mat_path]

    for path in order:
        if os.path.exists(path):
            data = _load_mat(path) if path.lower().endswith('.mat') else _load_npz(path)
            print(f'  Loaded: {path}  ({len(data["t"])} steps, n_dof={data["x"].shape[1]})')
            return data, path
    return None, order[0]


def resample_uniform(data, dt=DEFAULT_DT_RESAMPLE):
    """
    Return a copy of data linearly interpolated onto a uniform time grid.

    An FFT assumes a constant time step. The saved segments have different
    lengths but the same number of samples, so using the raw samples with one
    estimated dt distorts the frequency axis.
    """
    t = np.asarray(data['t'], dtype=float)
    if dt <= 0:
        raise ValueError('dt must be positive.')
    if np.any(np.diff(t) <= 0):
        raise ValueError('Saved time vector must be strictly increasing.')

    n_steps = int(np.floor((t[-1] - t[0]) / dt + 1e-9))
    if n_steps < 3:
        raise ValueError(f'dt={dt:g} s is too large for a {t[-1] - t[0]:g} s record.')
    t_new = t[0] + dt * np.arange(n_steps + 1)

    out = dict(data)
    out['t'] = t_new
    for key in ('x', 'xt', 'y', 'yt'):
        if data.get(key, None) is not None:
            out[key] = np.column_stack([
                np.interp(t_new, t, data[key][:, i]) for i in range(data[key].shape[1])
            ])
    if data.get('energy_total', None) is not None:
        out['energy_total'] = np.interp(t_new, t, data['energy_total'])
    return out


def uniform_dt(t):
    """Time step of a uniform grid; raises if the grid is not uniform."""
    steps = np.diff(t)
    dt = float(np.mean(steps))
    if np.max(np.abs(steps - dt)) > 1e-6 * dt:
        raise ValueError('FFT needs a uniform time grid. Call resample_uniform() first.')
    return dt


# =============================================================================
# Field helpers
# =============================================================================

def available_fields(data):
    fields = ['x']
    if data.get('y', None) is not None:
        fields += ['y', 'z']
    return fields


def get_field(data, field_name):
    field_name = field_name.lower()
    if field_name == 'r':
        field_name = 'z'
    if field_name == 'x':
        return data['x'], 'main-chain field x(t,i)', 'x'
    if field_name == 'y':
        if data.get('y', None) is None:
            raise ValueError('The loaded data does not contain y.')
        return data['y'], 'internal impactor field y(t,i)', 'y'
    if field_name == 'z':
        if data.get('y', None) is None:
            raise ValueError('The loaded data does not contain y, so z=x-y cannot be computed.')
        return data['x'] - data['y'], 'relative gap field z(t,i)=x-y', 'z=x-y'
    raise ValueError("field_name must be one of: x, y, z, r")


def remove_center_of_mass(field):
    return field - np.mean(field, axis=1, keepdims=True)


def maybe_remove_rigid(field, remove_rigid):
    return remove_center_of_mass(field) if remove_rigid else field


# =============================================================================
# Analytical reference for the underlying main chain
# =============================================================================

def analytical_monoatomic(kappa, d=D, m=M_X, k=K_X):
    return 2.0 * np.sqrt(k / m) * np.abs(np.sin(kappa * d / 2.0))


def chain_eigenfreqs_omega(n, m=M_X, k=K_X):
    j = np.arange(n)
    return 2.0 * np.sqrt(k / m) * np.abs(np.sin(j * np.pi / (2.0 * n)))


# =============================================================================
# FFT helpers
# =============================================================================

def compute_2dfft(field_tn, dt, d=D, remove_rigid=True, window=True, pad_space=8):
    """
    2-D FFT over time and chain index.
    Returns two-sided kappa in [-pi/d, pi/d], omega>=0, power dB, linear power.
    """
    u = np.asarray(field_tn, dtype=float).copy()
    n_t, n_x = u.shape

    if remove_rigid:
        u = remove_center_of_mass(u)

    # Remove residual DC components.
    u = u - np.mean(u, axis=0, keepdims=True)
    u = u - np.mean(u, axis=1, keepdims=True)

    if window:
        wt = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_t)[:, None] / max(n_t - 1, 1))
        wx = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_x)[None, :] / max(n_x - 1, 1))
        u = u * (wt @ wx)

    nx_fft = 2 ** int(np.ceil(np.log2(max(n_x * int(pad_space), n_x))))
    nt_fft = 2 ** int(np.ceil(np.log2(n_t)))

    U = np.fft.fft2(u, s=(nt_fft, nx_fft))
    U = np.fft.fftshift(U, axes=1)

    k_vec = (np.arange(-nx_fft // 2, nx_fft // 2)) * (2.0 * np.pi / (nx_fft * d))
    omega = 2.0 * np.pi * np.arange(0, nt_fft // 2 + 1) / (nt_fft * dt)

    bz = np.pi / d
    k_mask = np.abs(k_vec) <= 1.05 * bz
    om_idx = np.arange(0, nt_fft // 2 + 1)

    k = k_vec[k_mask]
    P = np.abs(U[np.ix_(om_idx, k_mask)]) ** 2
    P_db = 10.0 * np.log10(P / max(float(np.max(P)), 1e-16) + 1e-12)
    S_lin = 10.0 ** (P_db / 10.0)
    return k, omega, P_db, S_lin


# =============================================================================
# Ridge / peak extraction
# =============================================================================

def _extract_branch(k, omega, S, d=D, method='ridge', band_width=0.25,
                    omega_floor=0.03, threshold=0.03, smooth_penalty=0.20):
    """
    Extract one dominant branch from a field map.

    method:
      simple   : strongest point in each k column above omega_floor
      guided   : strongest point near the underlying monoatomic acoustic branch
      localmax : strongest local maximum in each k column
      ridge    : dynamic-programming continuous ridge

    For nonlinear impact data, ridge or localmax is usually safer than guided.
    """
    method = method.lower()
    S = np.asarray(S, dtype=float)
    S = np.maximum(S, 0.0)
    global_max = max(float(np.max(S)), 1e-16)
    omega_mask_base = omega >= omega_floor

    if method == 'simple':
        k_out, w_out = [], []
        for j, kj in enumerate(k):
            col = S[:, j]
            mask = omega_mask_base & (col >= threshold * global_max)
            if not np.any(mask):
                continue
            idxs = np.where(mask)[0]
            ii = idxs[np.argmax(col[idxs])]
            k_out.append(kj); w_out.append(omega[ii])
        return np.asarray(k_out), np.asarray(w_out)

    if method == 'guided':
        k_out, w_out = [], []
        w_ref_all = analytical_monoatomic(k, d=d)
        for j, kj in enumerate(k):
            col = S[:, j]
            if col.max() < threshold * global_max:
                continue
            w_ref = w_ref_all[j]
            w_min = max(float(omega_floor), float(w_ref - band_width))
            w_max = float(w_ref + band_width)
            mask = (omega >= w_min) & (omega <= w_max)
            if not np.any(mask):
                continue
            idxs = np.where(mask)[0]
            ii = idxs[np.argmax(col[idxs])]
            k_out.append(kj); w_out.append(omega[ii])
        return np.asarray(k_out), np.asarray(w_out)

    if method == 'localmax':
        k_out, w_out = [], []
        for j, kj in enumerate(k):
            col = S[:, j]
            if col.max() < threshold * global_max:
                continue
            if HAS_FIND_PEAKS:
                peaks, _ = find_peaks(col, height=threshold * global_max, distance=3)
                peaks = peaks[omega[peaks] >= omega_floor]
            else:
                peaks = []
                for i in range(1, len(col) - 1):
                    if (omega[i] >= omega_floor
                            and col[i] >= threshold * global_max
                            and col[i] >= col[i-1]
                            and col[i] >= col[i+1]):
                        peaks.append(i)
                peaks = np.asarray(peaks, dtype=int)
            if len(peaks) == 0:
                continue
            ii = peaks[np.argmax(col[peaks])]
            k_out.append(kj); w_out.append(omega[ii])
        return np.asarray(k_out), np.asarray(w_out)

    if method == 'ridge':
        valid_rows = np.where(omega_mask_base)[0]
        if len(valid_rows) < 2:
            return np.array([]), np.array([])

        W = S[valid_rows, :].copy()
        W = W / max(float(np.max(W)), 1e-16)
        n_w, n_k = W.shape
        omega_valid = omega[valid_rows]
        domega = float(np.median(np.diff(omega_valid))) if len(omega_valid) > 1 else 1.0
        domega = max(abs(domega), 1e-12)

        score = np.full((n_w, n_k), -np.inf)
        back = np.zeros((n_w, n_k), dtype=int)
        score[:, 0] = np.log(W[:, 0] + 1e-12)

        for j in range(1, n_k):
            for i in range(n_w):
                jump_cost = smooth_penalty * ((omega_valid[i] - omega_valid) / domega) ** 2
                vals = score[:, j-1] - jump_cost
                best = int(np.argmax(vals))
                score[i, j] = vals[best] + np.log(W[i, j] + 1e-12)
                back[i, j] = best

        path = np.zeros(n_k, dtype=int)
        path[-1] = int(np.argmax(score[:, -1]))
        for j in range(n_k - 2, -1, -1):
            path[j] = back[path[j + 1], j + 1]

        w_path = omega_valid[path]
        power_path = W[path, np.arange(n_k)]
        keep = power_path >= threshold
        return k[keep], w_path[keep]

    raise ValueError("Unknown extraction method. Choose simple, guided, localmax, ridge.")


# =============================================================================
# Plotting
# =============================================================================

def _safe_name(s):
    return str(s).replace(' ', '_').replace('=', '').replace('/', '_')


def _redblue_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        'redblue_custom',
        [(0.05, 0.05, 0.55), (1.0, 1.0, 1.0), (0.70, 0.05, 0.05)],
        N=256,
    )


def plot_dispersion_for_field(data, case, field_name, out_dir, n_dof=N_DOF,
                              m_x=M_X, k_x=K_X, d=D, remove_rigid=True,
                              window=True, extract_method='none', band_width=0.25,
                              omega_floor=0.03, threshold=0.03,
                              smooth_penalty=0.20, omega_max=None):
    t = data['t']
    dt = uniform_dt(t)
    v_in = float(data['v_in'])
    field, field_label, field_symbol = get_field(data, field_name)

    k, omega, P_db, S = compute_2dfft(field, dt, d=d, remove_rigid=remove_rigid, window=window)
    kpi = k / (np.pi / d)

    k_ana = np.linspace(-np.pi / d, np.pi / d, 900)
    w_ana = analytical_monoatomic(k_ana, d=d, m=m_x, k=k_x)
    kpi_ana = k_ana / (np.pi / d)
    if omega_max is None:
        omega_max = DEFAULT_OMEGA_FACTOR * max(float(np.max(w_ana)), 1e-6)

    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    pcm = ax.pcolormesh(kpi, omega, P_db, shading='auto', cmap='hot', vmin=-45.0, vmax=0.0)
    ax.plot(kpi_ana, w_ana, 'c--', lw=1.8, label='Underlying linear-chain reference')

    if extract_method != 'none':
        # Search only the plotted range; ridge cost grows with (number of omega bins)^2.
        in_view = omega <= omega_max
        kp, wp = _extract_branch(
            k, omega[in_view], S[in_view, :], d=d, method=extract_method,
            band_width=band_width, omega_floor=omega_floor,
            threshold=threshold, smooth_penalty=smooth_penalty,
        )
        if len(kp):
            ax.plot(kp / (np.pi / d), wp, 'o-', color='C0', ms=3.5, lw=1.0,
                    label=f'Extracted ridge ({extract_method})')
            csv = os.path.join(out_dir, f'impact_curve_points_{field_symbol}_{extract_method}_{n_dof}dof_{case}.csv')
            np.savetxt(csv, np.column_stack([kp, kp/(np.pi/d), wp]), delimiter=',',
                       header='kappa_rad_per_m,kappa_normalized,omega_rad_per_s', comments='')
            print(f'  Saved: {csv}')

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(0.0, omega_max)
    ax.set_xlabel(r'$\kappa/(\pi/d)$')
    ax.set_ylabel(r'$\omega$ [rad/s]')
    ax.set_title(f'Impact-chain spectral map | field={field_symbol} | {case} | v0={v_in:g}\n'
                 f'{field_label}; {"rigid removed" if remove_rigid else "rigid kept"}')
    ax.grid(alpha=0.18, color='white', lw=0.5)
    ax.legend(fontsize=8, loc='upper left')
    fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04, label='PSD [dB]')
    plt.tight_layout()

    path = os.path.join(out_dir, f'impact_dispersion_{field_symbol}_{n_dof}dof_{case}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


def plot_three_field_summary(data, case, out_dir, n_dof=N_DOF, m_x=M_X, k_x=K_X,
                             d=D, remove_rigid=True, window=True, omega_max=None):
    if data.get('y', None) is None:
        print('  Skip three-field summary: y is not available in this result file.')
        return

    t = data['t']
    dt = uniform_dt(t)
    v_in = float(data['v_in'])
    fields = [
        ('x', data['x'], 'main chain x'),
        ('y', data['y'], 'internal impactor y'),
        ('z', data['x'] - data['y'], 'relative gap z=x-y'),
    ]

    k_ana = np.linspace(-np.pi / d, np.pi / d, 900)
    w_ana = analytical_monoatomic(k_ana, d=d, m=m_x, k=k_x)
    kpi_ana = k_ana / (np.pi / d)
    if omega_max is None:
        omega_max = DEFAULT_OMEGA_FACTOR * max(float(np.max(w_ana)), 1e-6)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    for ax, (fname, field, label) in zip(axes, fields):
        k, omega, P_db, _ = compute_2dfft(field, dt, d=d, remove_rigid=remove_rigid, window=window)
        kpi = k / (np.pi / d)
        pcm = ax.pcolormesh(kpi, omega, P_db, shading='auto', cmap='hot', vmin=-45.0, vmax=0.0)
        ax.plot(kpi_ana, w_ana, 'c--', lw=1.6, label='Linear-chain ref.')
        ax.set_title(label)
        ax.set_xlabel(r'$\kappa/(\pi/d)$')
        ax.set_xlim(-1.05, 1.05)
        ax.grid(alpha=0.18, color='white', lw=0.5)
        ax.legend(fontsize=8, loc='upper left')
        fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04, label='PSD [dB]')
    axes[0].set_ylabel(r'$\omega$ [rad/s]')
    axes[0].set_ylim(0.0, omega_max)
    fig.suptitle(f'PINN impact-chain spectral fields | {case} | v0={v_in:g} | {n_dof} DOFs | '
                 f'{"rigid removed" if remove_rigid else "rigid kept"}', y=1.02)
    plt.tight_layout()

    suffix = 'rigid_removed' if remove_rigid else 'rigid_kept'
    path = os.path.join(out_dir, f'impact_dispersion_summary_{n_dof}dof_{case}_{suffix}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


def plot_fft_per_dof_for_field(data, case, field_name, out_dir, n_dof=N_DOF,
                               remove_rigid=True, window=True):
    t = data['t']
    dt = uniform_dt(t)
    field, field_label, field_symbol = get_field(data, field_name)
    u = maybe_remove_rigid(field, remove_rigid)
    n_t, n_x = u.shape
    selected = list(dict.fromkeys(np.linspace(0, n_x - 1, min(5, n_x), dtype=int).tolist()))
    omega_eig = chain_eigenfreqs_omega(n_x)
    omega_max = DEFAULT_OMEGA_FACTOR * 2.0 * np.sqrt(K_X / M_X)

    fig, axes = plt.subplots(len(selected), 1, figsize=(11, 3 * len(selected)), sharex=True)
    if len(selected) == 1:
        axes = [axes]
    for ax, di in zip(axes, selected):
        sig = u[:, di] - np.mean(u[:, di])
        if window:
            sig = sig * np.hanning(n_t)
        omega = 2.0 * np.pi * np.fft.rfftfreq(n_t, d=dt)
        energy = np.abs(np.fft.rfft(sig)) ** 2
        ax.plot(omega, energy, 'k-', lw=1.2, label=field_symbol)
        if field_name.lower() == 'x':
            for we in omega_eig[1:]:
                ax.axvline(we, color='C2', lw=0.8, ls=':', alpha=0.65)
        ax.set_yscale('log')
        ax.set_ylabel(f'DOF {di+1}\n|FFT|²')
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
    axes[-1].set_xlabel(r'Angular frequency $\omega$ [rad/s]')
    axes[-1].set_xlim(0.0, omega_max)
    fig.suptitle(f'Per-DOF FFT | field={field_symbol} | {case}\n{field_label}; '
                 f'{"rigid removed" if remove_rigid else "rigid kept"}', y=1.01)
    plt.tight_layout()
    path = os.path.join(out_dir, f'impact_fft_per_dof_{field_symbol}_{n_dof}dof_{case}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


def plot_spacetime_for_field(data, case, field_name, out_dir, n_dof=N_DOF,
                             remove_rigid=True):
    t = data['t']
    field, field_label, field_symbol = get_field(data, field_name)
    u = maybe_remove_rigid(field, remove_rigid)
    x_pos = np.arange(u.shape[1]) * D

    fig, ax = plt.subplots(figsize=(9, 5))
    vmax = np.max(np.abs(u))
    if vmax <= 0:
        vmax = 1.0
    im = ax.imshow(u, extent=[x_pos[0], x_pos[-1], t[-1], t[0]], aspect='auto',
                   cmap=_redblue_cmap(), vmin=-0.8 * vmax, vmax=0.8 * vmax)
    ax.invert_yaxis()
    ax.set_title(f'Space-time field | {field_symbol} | {case}\n{field_label}')
    ax.set_xlabel('Position index / cell coordinate')
    ax.set_ylabel('Time t [s]')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=field_symbol)
    plt.tight_layout()
    path = os.path.join(out_dir, f'impact_spacetime_{field_symbol}_{n_dof}dof_{case}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


def compute_energy_components(data, m_x=M_X, m_y=M_Y, k_x=K_X):
    x = data['x']
    xt = data['xt']
    yt = data.get('yt', None)
    e_kin_x = 0.5 * m_x * np.sum(xt ** 2, axis=1)
    e_spring = 0.5 * k_x * np.sum(np.diff(x, axis=1) ** 2, axis=1)
    e_external = e_kin_x + e_spring
    e_internal = 0.5 * m_y * np.sum(yt ** 2, axis=1) if yt is not None else np.zeros_like(e_external)
    e_total = e_external + e_internal
    return e_external, e_internal, e_total, e_kin_x, e_spring


def plot_energy_components(data, case, out_dir, n_dof=N_DOF, m_x=M_X, m_y=M_Y, k_x=K_X):
    t = data['t']
    e_ext, e_int, e_tot, e_kx, e_s = compute_energy_components(data, m_x=m_x, m_y=m_y, k_x=k_x)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.plot(t, e_ext, lw=1.4, label='External/main-chain energy')
    ax.plot(t, e_int, lw=1.4, label='Internal/impactor kinetic energy')
    ax.plot(t, e_tot, lw=1.6, ls='--', label='Computed total')
    if data.get('energy_total', None) is not None and len(data['energy_total']) == len(t):
        ax.plot(t, data['energy_total'], 'k:', lw=1.2, label='Saved total')
    ax.set_xlabel('Time t [s]')
    ax.set_ylabel('Energy [J]')
    ax.set_title(f'Energy components | {case} | {n_dof} DOFs')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, f'impact_energy_components_{n_dof}dof_{case}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')



# =============================================================================
# Transmission / attenuation metrics from the main-chain velocity field xdot(t,i)
# =============================================================================

def _parse_dof_list(text, n_dof):
    """
    Parse DOF list from CLI. User-facing DOF numbers are 1-based.

    Examples:
      "1,2,3"    -> [0, 1, 2]
      "1:3"      -> [0, 1, 2]
      "18:20"    -> [17, 18, 19]
      "auto_left3" / "auto_right3"
    """
    s = str(text).strip().lower().replace(' ', '')
    if s in ('auto_left3', 'left3', 'input'):
        return np.arange(min(3, n_dof), dtype=int)
    if s in ('auto_right3', 'right3', 'output'):
        return np.arange(max(n_dof - 3, 0), n_dof, dtype=int)
    if ':' in s:
        a, b = s.split(':', 1)
        start = int(a)
        stop = int(b)
        vals = np.arange(start, stop + 1, dtype=int)
    else:
        vals = np.asarray([int(v) for v in s.split(',') if v], dtype=int)
    vals0 = vals - 1
    vals0 = vals0[(vals0 >= 0) & (vals0 < n_dof)]
    if vals0.size == 0:
        raise ValueError(f'No valid DOFs parsed from "{text}" for n_dof={n_dof}.')
    return np.unique(vals0)


def _window_signal_by_time(t, arr, t_min=None, t_max=None):
    """Return t and arr restricted to a time window."""
    t = np.asarray(t, dtype=float).reshape(-1)
    mask = np.ones_like(t, dtype=bool)
    if t_min is not None and float(t_min) >= 0:
        mask &= t >= float(t_min)
    if t_max is not None and float(t_max) > 0:
        mask &= t <= float(t_max)
    if np.count_nonzero(mask) < 4:
        raise ValueError('Transmission time window has fewer than 4 samples. Check --transmission-t-min/max.')
    return t[mask], np.asarray(arr)[mask]


def energy_transmission_metrics(t, xt, input_dofs, output_dofs, m_x=M_X,
                                t_min=None, t_max=None):
    """
    Integrated velocity-energy transmission coefficient using main-chain velocity.

    E_in  = ∫ 1/2 m sum_{input DOFs}  xdot_i(t)^2 dt
    E_out = ∫ 1/2 m sum_{output DOFs} xdot_i(t)^2 dt
    T_E   = E_out / E_in
    A_dB  = 10 log10(E_in/E_out)
    """
    t_win, xt_win = _window_signal_by_time(t, xt, t_min=t_min, t_max=t_max)
    input_dofs = np.asarray(input_dofs, dtype=int)
    output_dofs = np.asarray(output_dofs, dtype=int)

    e_in_t = 0.5 * float(m_x) * np.sum(xt_win[:, input_dofs] ** 2, axis=1)
    e_out_t = 0.5 * float(m_x) * np.sum(xt_win[:, output_dofs] ** 2, axis=1)

    E_in = float(_trapezoid(e_in_t, t_win))
    E_out = float(_trapezoid(e_out_t, t_win))
    T_E = E_out / max(E_in, 1e-16)
    A_E = 1.0 - T_E
    A_dB = 10.0 * np.log10(max(E_in, 1e-16) / max(E_out, 1e-16))

    return {
        'E_in': E_in,
        'E_out': E_out,
        'T_E': T_E,
        'A_E': A_E,
        'A_dB': A_dB,
        't_min': float(t_win[0]),
        't_max': float(t_win[-1]),
        'n_samples': int(len(t_win)),
    }


def spectral_transmission(t, xt, input_dofs, output_dofs, t_min=None, t_max=None,
                          window=True):
    """
    Frequency-dependent transmission from main-chain velocity spectra.

    T(omega) = sum_output |FFT(xdot_i)|^2 / sum_input |FFT(xdot_i)|^2
    """
    t_win, xt_win = _window_signal_by_time(t, xt, t_min=t_min, t_max=t_max)
    dt = uniform_dt(t_win)
    nt = len(t_win)

    vin = xt_win[:, np.asarray(input_dofs, dtype=int)].astype(float)
    vout = xt_win[:, np.asarray(output_dofs, dtype=int)].astype(float)

    vin = vin - np.mean(vin, axis=0, keepdims=True)
    vout = vout - np.mean(vout, axis=0, keepdims=True)

    if window:
        win = np.hanning(nt)[:, None]
        vin = vin * win
        vout = vout * win

    Vin = np.fft.rfft(vin, axis=0)
    Vout = np.fft.rfft(vout, axis=0)
    omega = 2.0 * np.pi * np.fft.rfftfreq(nt, d=dt)

    Pin = np.sum(np.abs(Vin) ** 2, axis=1)
    Pout = np.sum(np.abs(Vout) ** 2, axis=1)
    T = Pout / np.maximum(Pin, 1e-16)
    T_dB = 10.0 * np.log10(np.maximum(T, 1e-16))
    return omega, T, T_dB, Pin, Pout


def plot_transmission_for_case(data, data_uniform, case, out_dir, n_dof=N_DOF,
                               input_dofs=None, output_dofs=None, m_x=M_X,
                               t_min=None, t_max=None, window=True,
                               omega_max=None):
    """
    Create the two added transmission/attenuation outputs for one velocity case:
      1) scalar integrated energy transmission CSV row + bar plot
      2) frequency-dependent transmission curve T(omega)

    data must hold the raw saved samples, which the time integrals use directly.
    data_uniform is the resampled version required by the FFT.
    """
    t = data['t']
    xt = data['xt']
    v_in = float(data['v_in'])
    if input_dofs is None:
        input_dofs = np.arange(min(3, n_dof), dtype=int)
    if output_dofs is None:
        output_dofs = np.arange(max(n_dof - 3, 0), n_dof, dtype=int)

    metrics = energy_transmission_metrics(
        t, xt, input_dofs, output_dofs, m_x=m_x, t_min=t_min, t_max=t_max
    )
    omega, T, T_dB, Pin, Pout = spectral_transmission(
        data_uniform['t'], data_uniform['xt'], input_dofs, output_dofs, t_min=t_min, t_max=t_max, window=window
    )

    # Save spectral data.
    csv_spectral = os.path.join(out_dir, f'transmission_spectrum_{n_dof}dof_{case}.csv')
    np.savetxt(
        csv_spectral,
        np.column_stack([omega, T, T_dB, Pin, Pout]),
        delimiter=',',
        header='omega_rad_per_s,T_linear,T_dB,input_power,output_power',
        comments='',
    )
    print(f'  Saved: {csv_spectral}')

    # Plot frequency-dependent transmission.
    if omega_max is None or omega_max <= 0:
        omega_plot_max = min(float(np.max(omega)), DEFAULT_OMEGA_FACTOR * 2.0 * np.sqrt(K_X / M_X))
    else:
        omega_plot_max = float(omega_max)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(omega, T_dB, lw=1.5, label=r'$T(\omega)$')
    ax.axhline(0.0, color='k', ls='--', lw=0.8, label='0 dB')
    ax.set_xlim(0.0, omega_plot_max)
    # Axis limits from the plotted frequency range only.
    visible = T_dB[omega <= omega_plot_max]
    ymin = max(-80.0, float(np.min(visible)) - 2.0)
    ymax = max(float(np.max(visible)), 0.0) + 2.0
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(r'Angular frequency $\omega$ [rad/s]')
    ax.set_ylabel(r'Transmission $T(\omega)$ [dB]')
    ax.set_title(
        f'Frequency-dependent transmission | {case} | v0={v_in:g}\n'
        f'input DOFs={[int(i)+1 for i in input_dofs]}, output DOFs={[int(i)+1 for i in output_dofs]}, '
        f't=[{metrics["t_min"]:.3g},{metrics["t_max"]:.3g}] s'
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, f'transmission_spectrum_{n_dof}dof_{case}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')

    # Plot scalar energy transmission / attenuation.
    fig, ax1 = plt.subplots(figsize=(6.2, 4.2))
    vals = [metrics['E_in'], metrics['E_out']]
    ax1.bar(['Input-side\nvelocity energy', 'Output-side\nvelocity energy'], vals)
    ax1.set_ylabel('Integrated velocity energy [J s]')
    ax1.set_title(
        f'Integrated energy transmission | {case}\n'
        f'$T_E$={metrics["T_E"]:.3e}, attenuation={metrics["A_dB"]:.2f} dB'
    )
    ax1.grid(alpha=0.25, axis='y')
    plt.tight_layout()
    path = os.path.join(out_dir, f'transmission_energy_{n_dof}dof_{case}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')

    return metrics


def save_transmission_summary(rows, out_dir, n_dof=N_DOF):
    """Save CSV and a compact summary plot for all processed velocity cases."""
    if not rows:
        return
    csv_path = os.path.join(out_dir, f'transmission_energy_summary_{n_dof}dof.csv')
    header = [
        'case', 'v_in', 'input_dofs_1based', 'output_dofs_1based',
        't_min', 't_max', 'n_samples', 'E_in', 'E_out', 'T_E', 'A_E', 'A_dB'
    ]
    with open(csv_path, 'w') as f:
        f.write(','.join(header) + '\n')
        for row in rows:
            f.write(','.join(str(row.get(h, '')) for h in header) + '\n')
    print(f'  Saved: {csv_path}')

    cases = [r['case'] for r in rows]
    T_vals = [float(r['T_E']) for r in rows]
    A_vals = [float(r['A_dB']) for r in rows]

    fig, ax1 = plt.subplots(figsize=(7.2, 4.5))
    x = np.arange(len(cases))
    ax1.bar(x - 0.18, T_vals, width=0.36, label=r'$T_E=E_{out}/E_{in}$')
    ax1.set_ylabel(r'Energy transmission $T_E$')
    ax1.set_yscale('log')
    ax1.set_xticks(x)
    ax1.set_xticklabels(cases)
    ax1.grid(alpha=0.25, axis='y', which='both')

    ax2 = ax1.twinx()
    ax2.plot(x + 0.18, A_vals, 'o-', label='Attenuation [dB]')
    ax2.set_ylabel('Attenuation [dB]')

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, fontsize=8, loc='best')
    ax1.set_title('Transmission / attenuation summary across velocity cases')
    plt.tight_layout()
    path = os.path.join(out_dir, f'transmission_energy_summary_{n_dof}dof.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')

# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Field-based dispersion post-processing for PINN impact-damper chain.')
    parser.add_argument('--ndof', type=int, default=N_DOF)
    parser.add_argument('--case', choices=['low', 'medium', 'high', 'all'], default='all')
    parser.add_argument('--prefer', choices=['mat', 'npz'], default='mat')
    parser.add_argument('--field', choices=['x', 'y', 'z', 'r', 'all'], default='all',
                        help='Field to process. z and r both mean x-y. Use all for x/y/z.')
    parser.add_argument('--dt-resample', type=float, default=DEFAULT_DT_RESAMPLE,
                        help='Uniform time step [s] for resampling before any FFT (default: %(default)s).')
    parser.add_argument('--no-window', action='store_true', help='Disable 2-D Hann/cosine window.')
    parser.add_argument('--rigid-mode', choices=['keep', 'remove', 'both'], default='remove',
                        help='Rigid-body handling for x/y/z fields.')
    parser.add_argument('--extract-method', choices=['none', 'simple', 'guided', 'localmax', 'ridge'], default='none',
                        help='Curve/ridge extraction method. For nonlinear impact maps, ridge/localmax are recommended.')
    parser.add_argument('--band-width', type=float, default=0.25)
    parser.add_argument('--omega-floor', type=float, default=0.03)
    parser.add_argument('--threshold', type=float, default=0.03)
    parser.add_argument('--smooth-penalty', type=float, default=0.20)
    parser.add_argument('--omega-max', type=float, default=0.0,
                        help='Y-axis max [rad/s]. Use 0 for automatic high-frequency view: DEFAULT_OMEGA_FACTOR times the linear-chain reference maximum.')
    parser.add_argument('--m-x', type=float, default=M_X)
    parser.add_argument('--m-y', type=float, default=M_Y)
    parser.add_argument('--k-x', type=float, default=K_X)
    parser.add_argument('--skip-transmission', action='store_true',
                        help='Skip attenuation/transmission calculations. By default they are computed from xdot.')
    parser.add_argument('--input-dofs', type=str, default='1:3',
                        help='Input-side DOFs for transmission, 1-based, e.g. 1:3 or 1,2,3.')
    parser.add_argument('--output-dofs', type=str, default='18:20',
                        help='Output-side DOFs for transmission, 1-based, e.g. 18:20 or 18,19,20.')
    parser.add_argument('--transmission-t-min', type=float, default=-1.0,
                        help='Start time for transmission window. Negative means start of record.')
    parser.add_argument('--transmission-t-max', type=float, default=-1.0,
                        help='End time for transmission window. Negative means end of record.')
    parser.add_argument('--omega-trans-max', type=float, default=0.0,
                        help='Frequency-axis max for transmission spectrum plots [rad/s]. Use 0 for automatic.')
    args = parser.parse_args()

    os.makedirs(DISP_DIR, exist_ok=True)
    cases = INPUT_VELOCITY_CASES if args.case == 'all' else [args.case]
    window = not args.no_window
    omega_max = None if args.omega_max <= 0 else args.omega_max

    print(f'Output directory: {DISP_DIR}')
    print(f'field={args.field}, window={window}, rigid_mode={args.rigid_mode}, extract={args.extract_method}')

    transmission_rows = []

    for case in cases:
        print('\n' + '=' * 70)
        print(f'Case: {case}')
        print('=' * 70)

        data, path = load_case(case, n_dof=args.ndof, prefer=args.prefer)
        if data is None:
            print(f'  Not found: {path}')
            continue

        uniform = resample_uniform(data, args.dt_resample)
        steps = np.diff(data['t'])
        print(f'  Saved time step: {steps.min():.2e} to {steps.max():.2e} s; '
              f'resampled to {args.dt_resample:g} s for FFTs ({len(uniform["t"])} steps)')

        if args.field == 'all':
            fields = available_fields(data)
        else:
            fields = ['z' if args.field == 'r' else args.field]

        if args.rigid_mode == 'both':
            rigid_options = [False, True]
        elif args.rigid_mode == 'keep':
            rigid_options = [False]
        else:
            rigid_options = [True]

        for remove_rigid in rigid_options:
            suffix_dir = 'rigid_removed' if remove_rigid else 'rigid_kept'
            out_dir = os.path.join(DISP_DIR, suffix_dir)
            os.makedirs(out_dir, exist_ok=True)

            if set(['x', 'y', 'z']).issubset(set(available_fields(data))):
                print(f'  [summary] x/y/z fields ({suffix_dir})')
                plot_three_field_summary(
                    uniform, case, out_dir, n_dof=args.ndof, m_x=args.m_x, k_x=args.k_x,
                    remove_rigid=remove_rigid, window=window, omega_max=omega_max,
                )

            for field_name in fields:
                print(f'  [field={field_name}] FFT, space-time, dispersion ({suffix_dir})')
                plot_fft_per_dof_for_field(
                    uniform, case, field_name, out_dir, n_dof=args.ndof,
                    remove_rigid=remove_rigid, window=window,
                )
                plot_spacetime_for_field(
                    uniform, case, field_name, out_dir, n_dof=args.ndof,
                    remove_rigid=remove_rigid,
                )
                plot_dispersion_for_field(
                    uniform, case, field_name, out_dir, n_dof=args.ndof,
                    m_x=args.m_x, k_x=args.k_x, remove_rigid=remove_rigid,
                    window=window, extract_method=args.extract_method,
                    band_width=args.band_width, omega_floor=args.omega_floor,
                    threshold=args.threshold, smooth_penalty=args.smooth_penalty,
                    omega_max=omega_max,
                )

        print('  [energy] raw physical energy components')
        plot_energy_components(data, case, DISP_DIR, n_dof=args.ndof,
                               m_x=args.m_x, m_y=args.m_y, k_x=args.k_x)

        if not args.skip_transmission:
            print('  [transmission] input-side vs output-side velocity energy')
            in_dofs = _parse_dof_list(args.input_dofs, args.ndof)
            out_dofs = _parse_dof_list(args.output_dofs, args.ndof)
            metrics = plot_transmission_for_case(
                data, uniform, case, DISP_DIR, n_dof=args.ndof,
                input_dofs=in_dofs, output_dofs=out_dofs, m_x=args.m_x,
                t_min=args.transmission_t_min, t_max=args.transmission_t_max,
                window=window, omega_max=args.omega_trans_max,
            )
            transmission_rows.append({
                'case': case, 'v_in': data['v_in'],
                'input_dofs_1based': ' '.join(str(i + 1) for i in in_dofs),
                'output_dofs_1based': ' '.join(str(i + 1) for i in out_dofs),
                **metrics,
            })

    save_transmission_summary(transmission_rows, DISP_DIR, n_dof=args.ndof)

    print(f'\nDone. Figures saved in {DISP_DIR}/')


if __name__ == '__main__':
    main()
