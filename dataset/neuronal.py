"""Neuronal trajectories, with the same solver and terminal conditions as in the experiments."""
import copy
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

PARAMETERS = {'parameters': {'d': 1.5, 'mu': 3.0},
 'sampling': {'perturbation': {'saved_points': 20, 'time_points': 200}},
 'simulation': {'T': 200.0,
                'atol': 1e-09,
                'change_tol': 1e-06,
                'max_T': 12800.0,
                'random_trajectories': 14,
                'residual_tol': 1e-07,
                'rtol': 1e-06}}

def settings():
    return copy.deepcopy(PARAMETERS)


def neuronal_rhs(t, x, A, mu, d):
    return -x + A @ expit(d * x - mu)

def initial_conditions(n, rng, random_trajectories=14):
    values = np.r_[0., 10. ** rng.uniform(-2, 1, random_trajectories), 5.]
    return np.repeat(values[:, None], n, axis=1)

def sampling_grid(cfg, mode):
    points = cfg["sampling"][mode]
    return np.linspace(0., cfg["simulation"]["T"], points["time_points"])[:points["saved_points"]]

def simulate(A, params, cfg, mode, seed, *, initials=None):
    """保持原采样网格；每条轨迹独立检查收敛，不混淆终态和观测末点。"""
    s = cfg["simulation"]
    times = sampling_grid(cfg, mode)
    if initials is None:
        starts = initial_conditions(A.shape[0], np.random.default_rng(seed), s["random_trajectories"])
    else:
        starts = np.asarray(initials).copy()
        if (starts.shape != (s["random_trajectories"]+2,A.shape[0]) or starts.dtype.kind != 'f'
                or not np.isfinite(starts).all() or np.any(starts < 0)):
            raise ValueError('Explicit neuronal initials must be finite nonnegative [trajectories,nodes]')
    trajectories, ends, records = [], [], []
    terminal = mode != "train"
    degree_max = float(np.asarray(A.sum(axis=1)).max())
    for x0 in starts:
        upper_bound = max(float(x0.max()), degree_max)
        def integrate(state, start, stop, evaluation, precision=False):
            # 检查前的精化积分收紧误差，避免容差平台掩盖残差收敛条件。
            rtol = min(s["rtol"], s["residual_tol"] * .01 / max(1., upper_bound)) if precision else s["rtol"]
            atol = min(s["atol"], s["residual_tol"] * .01) if precision else s["atol"]
            sol = solve_ivp(neuronal_rhs, (start, stop), state, args=(A, params["mu"], params["d"]),
                            method="RK45", rtol=rtol, atol=atol, t_eval=evaluation)
            if not sol.success or sol.y.shape != (A.shape[0], len(evaluation)) or not np.isfinite(sol.y).all():
                raise RuntimeError(f"RK45 failed: {sol.message}")
            if sol.y.min() < -1e-7 or sol.y.max() > upper_bound + 1e-6:
                raise RuntimeError("Neuronal trajectory outside invariant nonnegative activity bounds")
            return sol.y

        if not terminal:
            trajectories.append(integrate(x0, 0., times[-1], times).T)
            continue
        stop, previous = float(s["T"]), 0.
        state = x0
        trajectory = np.empty((len(times), A.shape[0]), dtype=np.float64)
        first = True
        while True:
            check = stop - 1.
            if check <= previous:
                raise ValueError("max_T leaves insufficient time for the final one-unit convergence check")
            refine = max(previous, stop - 30.)
            requested = times[times <= check] if first else np.array([])
            early = requested[requested <= refine]
            early_times = np.unique(np.r_[early, refine])
            if refine > previous:
                coarse = integrate(state, previous, refine, early_times)
                refined_state = coarse[:, -1]
            else:
                coarse = state[:, None]
                refined_state = state
            late = requested[requested > refine]
            late_times = np.unique(np.r_[late, check])
            before = integrate(refined_state, refine, check, late_times, precision=True)
            if first:
                trajectory[:len(early)] = coarse[:, np.searchsorted(early_times, early)].T
                trajectory[len(early):len(requested)] = before[:, np.searchsorted(late_times, late)].T
            check_state = before[:, -1]
            remaining = times[times > check] if first else np.array([])
            tail_times = np.unique(np.r_[remaining, stop])
            tail = integrate(check_state, check, stop, tail_times, precision=True)
            if first and len(remaining):
                trajectory[len(requested):] = tail[:, np.searchsorted(tail_times, remaining)].T
            state = tail[:, -1]
            change = float(np.max(np.abs(state - check_state)))
            residual = float(np.max(np.abs(neuronal_rhs(stop, state, A, **params))))
            if change <= s["change_tol"] and residual <= s["residual_tol"]:
                break
            if stop >= s["max_T"]:
                raise RuntimeError(f"No convergence: N={A.shape[0]}, params={params}, T={stop}, change={change}, residual={residual}")
            previous, stop, first = stop, min(2 * stop, s["max_T"]), False
        trajectories.append(trajectory)
        ends.append(state)
        records.append(dict(time=stop, change=change, residual=residual))
    return np.asarray(trajectories, dtype=np.float64), (np.asarray(ends) if terminal else None), records, starts[:, 0].tolist()
