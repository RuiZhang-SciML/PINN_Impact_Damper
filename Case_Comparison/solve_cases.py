"""
solve_cases.py
--------------
Newmark-beta solution of five free-free chains that differ only in what sits
inside each container (no PINN).

  linear            container only (no internal mass)
  locked            internal mass fixed to its container (mass m + mu)
  resonator         internal mass on a spring k_in (mass-in-mass), no walls
  impact            free internal mass, impacts at |x - y| = D
  resonator_impact  internal mass on a spring k_in AND impacts at |x - y| = D

Container i:      m x_i'' + k (2 x_i - x_{i-1} - x_{i+1}) + k_in (x_i - y_i) = 0
Internal mass i:  mu y_i''                                - k_in (x_i - y_i) = 0
Impact at |x_i - y_i| = D: momentum is conserved and the relative velocity is
reversed and multiplied by the restitution coefficient r.

"locked" is a reference: it is what a chain looks like if the internal masses
simply add weight.

Every case starts from rest with the same energy E0 = m v0^2 / 2, given to the
first container. ("locked" therefore uses v = v0 sqrt(m / (m + mu)).)

Impacts are located inside a time step by root finding on the Newmark step
itself, so they do not have to fall on the time grid. Output is saved on a
uniform grid, ready for an FFT.

Run from the repository root:
    python Case_Comparison/solve_cases.py                       # all cases, all v0
    python Case_Comparison/solve_cases.py --cases linear impact --v0 -10
    python Case_Comparison/solve_cases.py --ndof 100 --k-in 0.6 --restitution 0.8

Results: Results_Case_Comparison/<tag>/<case>_v<speed>.npz
"""

import os
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')      # small matrices: one thread is fastest

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq

CASES = ['linear', 'locked', 'resonator', 'impact', 'resonator_impact']
HAS_SPRING = {'resonator', 'resonator_impact'}
HAS_IMPACT = {'impact', 'resonator_impact'}
HAS_INTERNAL_DOF = HAS_SPRING | HAS_IMPACT

BETA, GAMMA = 0.25, 0.5        # average acceleration: no numerical damping
IMPACT_COLUMNS = ['t', 'dof', 'wall', 'vx_before', 'vy_before',
                  'vx_after', 'vy_after', 'impulse']


# =============================================================================
# System
# =============================================================================

def chain_stiffness(n, k):
    """Free-free nearest-neighbour chain."""
    K = np.zeros((n, n))
    for i in range(n - 1):
        K[i:i + 2, i:i + 2] += k * np.array([[1.0, -1.0], [-1.0, 1.0]])
    return K


def build_system(case, p):
    """M, C, K. DOFs are the n containers, then the n internal masses if present."""
    n, m, mu = p['ndof'], p['m'], p['mu']
    K_chain, C_chain = chain_stiffness(n, p['k']), chain_stiffness(n, p['c'])
    if case not in HAS_INTERNAL_DOF:
        mass = m + mu if case == 'locked' else m
        return mass * np.eye(n), C_chain, K_chain

    eye, zero = np.eye(n), np.zeros((n, n))
    k_in = p['k_in'] if case in HAS_SPRING else 0.0
    c_in = p['c_in'] if case in HAS_SPRING else 0.0
    coupling = np.block([[eye, -eye], [-eye, eye]])
    M = np.diag(np.r_[np.full(n, m), np.full(n, mu)])
    K = np.block([[K_chain, zero], [zero, zero]]) + k_in * coupling
    C = np.block([[C_chain, zero], [zero, zero]]) + c_in * coupling
    return M, C, K


# =============================================================================
# Newmark-beta with event location
# =============================================================================

class Newmark:
    """Newmark-beta step of any length h for free vibration."""

    def __init__(self, M, C, K, dt):
        self.M, self.C, self.K, self.dt = M, C, K, dt
        self.M_inv = np.linalg.inv(M)
        self.S_inv = np.linalg.inv(self._matrix(dt))

    def _matrix(self, h):
        return self.M + GAMMA * h * self.C + BETA * h * h * self.K

    def acceleration(self, u, v):
        return -self.M_inv @ (self.C @ v + self.K @ u)

    def step(self, u, v, a, h):
        u_pred = u + h * v + h * h * (0.5 - BETA) * a
        v_pred = v + h * (1.0 - GAMMA) * a
        rhs = -(self.C @ v_pred + self.K @ u_pred)
        a_new = self.S_inv @ rhs if h == self.dt else np.linalg.solve(self._matrix(h), rhs)
        return u_pred + BETA * h * h * a_new, v_pred + GAMMA * h * a_new, a_new


def collide(vx, vy, m, mu, r):
    """Post-impact velocities: momentum conservation + restitution."""
    v_cm = (m * vx + mu * vy) / (m + mu)
    rel = vx - vy
    return v_cm - r * rel * mu / (m + mu), v_cm + r * rel * m / (m + mu)


def first_impact(nm, u, v, a, h, u_end, n, D):
    """
    Earliest impact inside a step of length h that ends at u_end.

    Returns (time, dofs) or (None, None). A mass that is resting against a wall
    and pressed into it returns time 0.
    """
    rel_end = u_end[:n] - u_end[n:]
    outside = np.flatnonzero(np.abs(rel_end) > D)
    if outside.size == 0:
        return None, None

    times = np.empty(outside.size)
    for q, i in enumerate(outside):
        s = np.sign(rel_end[i])

        def gap(tau):
            if tau == 0.0:
                return s * (u[i] - u[n + i]) - D
            w = nm.step(u, v, a, tau)[0]
            return s * (w[i] - w[n + i]) - D

        lower = 0.0
        if gap(0.0) > -1e-9 * D:
            # Starts at this wall: step past the moment it is deepest inside.
            v_rel, a_rel = s * (v[i] - v[n + i]), s * (a[i] - a[n + i])
            lower = -v_rel / a_rel if (v_rel < 0.0 and a_rel > 0.0) else 0.0
            if lower <= 0.0 or lower >= h or gap(lower) >= 0.0:
                times[q] = 0.0
                continue
        times[q] = brentq(gap, lower, h, xtol=1e-13, rtol=1e-14)

    t_first = times.min()
    return t_first, outside[times <= t_first + 1e-12]


def solve(case, v0, p):
    """Integrate one case. Returns a dict of arrays on a uniform output grid."""
    n, m, mu, D, r = p['ndof'], p['m'], p['mu'], p['D'], p['r']
    dt, stride = p['dt'], p['stride']
    n_steps = int(round(p['t_end'] / dt))
    M, C, K = build_system(case, p)
    nm = Newmark(M, C, K, dt)

    u, v = np.zeros(len(M)), np.zeros(len(M))
    v[0] = v0 * np.sqrt(m / (m + mu)) if case == 'locked' else v0
    a = nm.acceleration(u, v)

    n_out = n_steps // stride + 1
    U, V = np.zeros((n_out, len(M))), np.zeros((n_out, len(M)))
    U[0], V[0] = u, v
    impacts, n_resting = [], 0

    for step in range(1, n_steps + 1):
        t0, left = (step - 1) * dt, dt
        resting = {}                      # dof -> wall side, for this step only
        n_events = 0
        while True:
            u1, v1, a1 = nm.step(u, v, a, left)
            if case not in HAS_IMPACT:
                break
            u_check = u1
            if resting:                   # ignore masses already held at a wall
                u_check = u1.copy()
                for i in resting:
                    u_check[n + i] = u_check[i]
            t_hit, dofs = first_impact(nm, u, v, a, left, u_check, n, D)
            if t_hit is None:
                break

            if t_hit > 0.0:
                u, v, a = nm.step(u, v, a, t_hit)
                left -= t_hit
            n_events += 1
            for i in dofs:
                side = np.sign(u[i] - u[n + i])
                vx, vy = v[i], v[n + i]
                approaching = side * (vx - vy) > 0.0
                if t_hit == 0.0 and not approaching or n_events > 200:
                    # Pressed against the wall (or endless tiny bounces):
                    # treat as resting contact until the end of this step.
                    resting[i] = side
                    v[i] = v[n + i] = (m * vx + mu * vy) / (m + mu)
                    n_resting += 1
                elif approaching:
                    v[i], v[n + i] = collide(vx, vy, m, mu, r)
                    impacts.append([t0 + dt - left, i + 1, side, vx, vy,
                                    v[i], v[n + i], m * (v[i] - vx)])
            a = nm.acceleration(u, v)
            if left <= 1e-14:
                u1, v1, a1 = u, v, a
                break

        u, v, a = u1, v1, a1
        if resting:
            for i, side in resting.items():
                u[n + i] = u[i] - side * D
                v[i] = v[n + i] = (m * v[i] + mu * v[n + i]) / (m + mu)
            a = nm.acceleration(u, v)
        if step % stride == 0:
            U[step // stride], V[step // stride] = u, v

    x, vx = U[:, :n], V[:, :n]
    if case in HAS_INTERNAL_DOF:
        y, vy = U[:, n:], V[:, n:]
    elif case == 'locked':
        y, vy = x.copy(), vx.copy()
    else:
        y, vy = np.full_like(x, np.nan), np.full_like(x, np.nan)

    k_in = p['k_in'] if case in HAS_SPRING else 0.0
    has_mass = case != 'linear'
    return {
        't': np.arange(n_out) * dt * stride, 'x': x, 'vx': vx, 'y': y, 'vy': vy,
        'E_chain_kin': 0.5 * m * np.sum(vx**2, axis=1),
        'E_chain_pot': 0.5 * p['k'] * np.sum(np.diff(x, axis=1)**2, axis=1),
        'E_int_kin': 0.5 * mu * np.sum(vy**2, axis=1) if has_mass else np.zeros(n_out),
        'E_int_pot': 0.5 * k_in * np.sum((x - y)**2, axis=1) if has_mass else np.zeros(n_out),
        'impacts': np.array(impacts, dtype=float).reshape(-1, len(IMPACT_COLUMNS)),
        'impact_columns': np.array(IMPACT_COLUMNS),
        'n_resting': n_resting, 'case': case, 'v0': v0,
        **{f'p_{key}': value for key, value in p.items()},
    }


# =============================================================================
# Batch run
# =============================================================================

def run_one(job):
    case, v0, p, out_dir, save_mat = job
    start = time.perf_counter()
    res = solve(case, v0, p)
    stem = os.path.join(out_dir, f'{case}_v{abs(v0):g}')
    np.savez_compressed(stem + '.npz', **res)
    if save_mat:
        from scipy.io import savemat
        savemat(stem + '.mat', res, do_compression=True)

    E = res['E_chain_kin'] + res['E_chain_pot'] + res['E_int_kin'] + res['E_int_pot']
    momentum = p['m'] * res['vx'].sum(1)
    if case != 'linear':
        momentum = momentum + p['mu'] * res['vy'].sum(1)
    return (f'{case:17s} v0={v0:6g}  impacts={len(res["impacts"]):5d}  '
            f'energy change={100 * (E[-1] / E[0] - 1):+.1e}%  '
            f'momentum change={100 * (momentum[-1] / momentum[0] - 1):+.1e}%  '
            f'({time.perf_counter() - start:.1f} s)'
            + (f'  resting contacts={res["n_resting"]}' if res['n_resting'] else ''))


def result_dir(tag):
    return os.path.join('Results_Case_Comparison', tag)


def main():
    ap = argparse.ArgumentParser(
        description='Newmark-beta solution of chains with different internal masses.')
    ap.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    ap.add_argument('--v0', nargs='+', type=float, default=[-1.0, -2.0, -10.0],
                    help='Initial velocity of container 1 [m/s]')
    ap.add_argument('--ndof', type=int, default=20, help='Number of containers')
    ap.add_argument('--m', type=float, default=1.0, help='Container mass [kg]')
    ap.add_argument('--mu', type=float, default=0.3, help='Internal mass [kg]')
    ap.add_argument('--k', type=float, default=1.0, help='Chain spring [N/m]')
    ap.add_argument('--c', type=float, default=0.0, help='Chain damper [N s/m]')
    ap.add_argument('--k-in', type=float, default=0.3, help='Internal spring [N/m]')
    ap.add_argument('--c-in', type=float, default=0.0, help='Internal damper [N s/m]')
    ap.add_argument('--gap', type=float, default=1.0, help='Clearance D on each side [m]')
    ap.add_argument('--restitution', type=float, default=1.0, help='r in [0, 1]')
    ap.add_argument('--t-end', type=float, default=100.0, help='Simulated time [s]')
    ap.add_argument('--dt', type=float, default=0.002, help='Newmark time step [s]')
    ap.add_argument('--dt-out', type=float, default=0.01, help='Saved time step [s]')
    ap.add_argument('--tag', default='baseline', help='Name of the results subfolder')
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1),
                    help='Runs solved in parallel')
    ap.add_argument('--mat', action='store_true', help='Also save MATLAB files')
    a = ap.parse_args()

    stride = int(round(a.dt_out / a.dt))
    if stride < 1 or abs(stride * a.dt - a.dt_out) > 1e-9:
        ap.error('--dt-out must be a multiple of --dt')
    if a.ndof < 2 or min(a.m, a.mu, a.k, a.k_in, a.gap, a.dt, a.t_end) <= 0:
        ap.error('--ndof must be >= 2; masses, springs, gap and times must be positive')
    if not 0.0 <= a.restitution <= 1.0 or min(a.c, a.c_in) < 0:
        ap.error('--restitution must be in [0, 1] and dampers cannot be negative')
    if 0.0 in a.v0 or len({abs(v) for v in a.v0}) != len(a.v0):
        ap.error('--v0 values must be nonzero and differ in magnitude')

    p = dict(ndof=a.ndof, m=a.m, mu=a.mu, k=a.k, c=a.c, k_in=a.k_in, c_in=a.c_in,
             D=a.gap, r=a.restitution, t_end=a.t_end, dt=a.dt, stride=stride)
    out_dir = result_dir(a.tag)
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(case, v0, p, out_dir, a.mat) for v0 in a.v0 for case in a.cases]
    print(f'{len(jobs)} runs -> {out_dir}/   internal resonance '
          f'{np.sqrt(a.k_in / a.mu):.3f} rad/s, chain cut-off {2 * np.sqrt(a.k / a.m):.3f} rad/s')
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as pool:
            for line in pool.map(run_one, jobs):
                print(line, flush=True)
    else:
        for job in jobs:
            print(run_one(job), flush=True)


if __name__ == '__main__':
    main()
