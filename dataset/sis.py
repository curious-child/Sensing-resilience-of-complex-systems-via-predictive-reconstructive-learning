"""SIS trajectory generation used for fixed-topology observations."""
from pathlib import Path
import platform
import time

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp

SIMULATION = {'T': 20,
 'atol': 1e-09,
 'change_tol': 1e-06,
 'explicit_solver_threshold': 2000,
 'infection_rate': 1.0,
 'large_network_approximation': False,
 'max_T': 10240,
 'method': 'auto',
 'observation_protocol': 'legacy_lsoda_v1',
 'residual_tol': 1e-07,
 'rtol': 1e-06,
 'saved_points': 20,
 'time_points': 200,
 'trajectories': 16,
 'trajectory_timeout_seconds': 1800}

def resource_guard(estimated_bytes=0, *, max_working_mb=2048):
    # psutil is optional: replacing this script must not require requirements edits.
    try:
        import psutil
        available = psutil.virtual_memory().available
    except ImportError:
        if platform.system() == "Linux":
            fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            available = int(fields["MemAvailable"].split()[0]) * 1024
        elif platform.system() == "Windows":
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ("total_physical", "available_physical", "total_page", "available_page",
                     "total_virtual", "available_virtual", "available_extended")]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                raise OSError("Cannot query available memory; generation stopped safely")
            available = status.available_physical
        else:
            raise RuntimeError("Memory checks require psutil on platforms other than Windows/Linux")
    limit = min(max_working_mb * 2**20, available * .6)
    if estimated_bytes > limit:
        raise MemoryError(f"Operation needs about {estimated_bytes / 2**20:.1f} MiB; safe allowance {limit / 2**20:.1f} MiB")

def sis_rhs(t, x, A, delta, infection_rate=1.):
    return -delta * x + infection_rate * (1 - x) * (A @ x)

def observation_settings(simulation, n_nodes=None):
    """Resolve the actual *new* short-trajectory integration protocol.

    ``method``, ``rtol`` and ``atol`` in the simulation configuration continue
    to configure the independent strict terminal solver. They cannot silently
    override the historical observation protocol.
    """
    protocol = simulation.get("observation_protocol", "legacy_lsoda_v1")
    if protocol != "legacy_lsoda_v1":
        raise ValueError(f"Observation protocol {protocol!r} is historical/read-only; use legacy_lsoda_v1 for new trajectories")
    approximate = simulation.get("large_network_approximation", False)
    if type(approximate) is not bool:
        raise ValueError("large_network_approximation must be Boolean")
    if (simulation.get("T", 20) != 20 or simulation.get("time_points", 200) != 200
            or simulation.get("saved_points", 20) != 20):
        raise ValueError("legacy_lsoda_v1 requires T=20, time_points=200 and saved_points=20")
    if approximate and n_nodes is not None and n_nodes >= 2000:
        return dict(protocol="large_sparse_rk45_v1", method="RK45",
                    rtol=float(simulation["rtol"]), atol=float(simulation["atol"]),
                    T=20., time_points=200, saved_points=20, matrix_format="csr",
                    integrate_full_horizon=False, time_dtype="float64",
                    random_initial_dtype="float32", explicit_initial_policy="preserve_values")
    return dict(protocol="legacy_lsoda_v1", method="LSODA", rtol=1e-2, atol=1e-3,
                T=20., time_points=200, saved_points=20, matrix_format="dense",
                integrate_full_horizon=True, time_dtype="float32",
                random_initial_dtype="float32", explicit_initial_policy="preserve_values")

def observation_times(simulation, n_nodes=None, *, full=False, stored=False):
    """Return the actual observation grid, retaining unmarked historical data.

    ``stored=True`` is for reading saved metadata, never a generation shortcut.
    Unmarked saved configurations and the old strict protocol used NumPy's
    float64 grid; new default observations use the old script's CPU Torch grid.
    """
    historical = stored and simulation.get("observation_protocol") in (None, "short_strict_v1")
    if historical:
        times = np.linspace(0, simulation["T"], simulation["time_points"])
        return times if full else times[:simulation["saved_points"]]
    if stored and simulation.get("observation_protocol") == "large_sparse_rk45_v1":
        times = np.linspace(0, simulation["T"], simulation["time_points"])
        return times if full else times[:simulation["saved_points"]]
    settings = observation_settings(simulation, n_nodes)
    if settings["time_dtype"] == "float32":
        import torch
        times = torch.linspace(0, settings["T"], settings["time_points"],
                               dtype=torch.float32, device="cpu").numpy()
    else:
        times = np.linspace(0, settings["T"], settings["time_points"])
    return times if full else times[:settings["saved_points"]]

def terminal_settings(simulation, n_nodes, *, adjacency=None, delta=None):
    """Strict terminal settings, independent of observation integration."""
    large = n_nodes >= simulation.get("explicit_solver_threshold", 2000)
    method = simulation.get("method", "auto")
    method = ("RK45" if large else "LSODA") if method == "auto" else method
    if large and method != "RK45":
        raise ValueError("Large SIS terminal systems require RK45 to avoid a dense implicit Jacobian")
    rtol, atol = float(simulation["rtol"]), float(simulation["atol"])
    if method == "RK45" and adjacency is not None and delta is not None:
        maximum_degree = np.asarray(adjacency.sum(1)).max()
        tolerance = simulation["residual_tol"] * .01 / max(1., delta + simulation["infection_rate"] * maximum_degree)
        rtol, atol = min(rtol, tolerance), min(atol, tolerance)
    return dict(method=method, rtol=rtol, atol=atol,
                configured_rtol=float(simulation["rtol"]), configured_atol=float(simulation["atol"]),
                effective_tolerances_resolved=(method != "RK45" or (adjacency is not None and delta is not None)),
                independent_initial_conditions=True,
                change_tol=simulation.get("change_tol"), residual_tol=simulation.get("residual_tol"),
                max_T=simulation.get("max_T"))

def simulate(A, delta, cfg, rng, terminal, *, return_diagnostics=False,
             keep_observations=True, initial_conditions=None,
             return_observation_endpoints=False):
    """Generate historical-style observations and independently strict terminal states."""
    settings = observation_settings(cfg, A.shape[0]) if keep_observations else None
    if return_observation_endpoints and (not keep_observations or
            not settings["integrate_full_horizon"]):
        raise ValueError("Observation endpoints require the complete legacy 0-20 observation integration")
    times = observation_times(cfg, A.shape[0]) if keep_observations else np.empty(cfg["saved_points"])
    shape = (cfg["trajectories"], len(times), A.shape[0])
    if initial_conditions is not None:
        initial_conditions = np.asarray(initial_conditions, dtype=np.float64)
        if (initial_conditions.shape != (shape[0], shape[2])
                or not np.isfinite(initial_conditions).all()
                or np.any(initial_conditions < 0) or np.any(initial_conditions > 1)):
            raise ValueError("Explicit initial conditions must be finite [trajectories,nodes] values in [0,1]")
    # Check before dense allocation: adjacency + LSODA/Jacobian workspace +
    # complete 200-point solver output + retained trajectories and strict tail.
    estimate = int(np.prod(shape)) * 16 + A.shape[0] * 1024
    if keep_observations and settings["matrix_format"] == "dense":
        estimate += A.shape[0] ** 2 * 24 + A.shape[0] * settings["time_points"] * 24
    resource_guard(estimate)
    if not keep_observations and not terminal:
        raise ValueError("Terminal-only simulation requires terminal=True")
    trajectories = np.empty(shape, dtype=np.float64) if keep_observations else None
    ends = np.empty((shape[0], shape[2]), dtype=np.float64) if terminal else None
    observation_endpoints = (np.empty((shape[0], shape[2]), dtype=np.float64)
                             if return_observation_endpoints else None)
    end_times = []
    diagnostics = []
    rate = cfg["infection_rate"]
    large = A.shape[0] >= cfg.get("explicit_solver_threshold", 2000)
    strict = terminal_settings(cfg, A.shape[0], adjacency=A, delta=delta) if terminal else None
    observation_matrix = ((A.toarray() if sparse.issparse(A) else np.asarray(A))
                          if keep_observations and settings["matrix_format"] == "dense"
                          else sparse.csr_matrix(A) if keep_observations else None)
    deadline = 0.

    def integrate(x, start, stop, evaluation, *, observation=False):
        matrix = observation_matrix if observation else A
        solver = settings if observation else strict
        method = solver["method"]
        def rhs(t, state):
            if time.monotonic() > deadline:
                raise TimeoutError("SIS trajectory exceeded trajectory_timeout_seconds; no label assigned")
            return sis_rhs(t, state, matrix, delta, rate)
        rtol, atol = solver["rtol"], solver["atol"]
        sol = solve_ivp(rhs, (start, stop), x,
                        method=method, rtol=rtol, atol=atol, t_eval=evaluation)
        if (not sol.success or sol.y.shape != (A.shape[0], len(evaluation))
                or not np.isfinite(sol.y).all()):
            raise RuntimeError(f"SIS solver failed: {sol.message}")
        if not observation and (sol.y.min() < -1e-7 or sol.y.max() > 1 + 1e-7):
            raise RuntimeError("SIS trajectory outside [0,1] beyond numerical tolerance")
        # Legacy LSODA output may contain finite small negatives. Preserve its
        # actual values, including the first point; never clip, fill or rewrite.
        return sol.y

    for trajectory in range(cfg["trajectories"]):
        if large:
            solver_name = settings["method"] if keep_observations else strict["method"]
            print(f"SIS N={A.shape[0]}: trajectory {trajectory + 1}/{cfg['trajectories']}, solver={solver_name}", flush=True)
        deadline = time.monotonic() + cfg.get("trajectory_timeout_seconds", 1800)
        initial = (rng.uniform(0, 1, A.shape[0]).astype(np.float32) if initial_conditions is None
                   else initial_conditions[trajectory].copy())
        if keep_observations:
            evaluation = observation_times(cfg, A.shape[0], full=settings["integrate_full_horizon"])
            stop = settings["T"] if settings["integrate_full_horizon"] else float(times[-1])
            short = integrate(initial, 0., stop, evaluation, observation=True)
            trajectories[trajectory] = short[:, :len(times)].T
            if return_observation_endpoints:
                observation_endpoints[trajectory] = short[:, -1]
        if not terminal:
            continue
        # The loose observation solution is never a terminal starting state.
        # Both integrations start independently from this one sampled x0.
        state = initial.copy()
        start = 0.
        stop = float(cfg["T"])
        while True:
            evaluation = [stop - 1, stop]
            if evaluation[0] <= start:
                raise ValueError("Terminal check requires saved trajectory to end before T-1")
            tail = integrate(state, start, stop, evaluation)
            state = tail[:, -1]
            change = np.max(np.abs(state - tail[:, -2]))
            residual = np.max(np.abs(sis_rhs(stop, state, A, delta, rate)))
            if change <= cfg["change_tol"] and residual <= cfg["residual_tol"]:
                break
            if stop >= cfg["max_T"]:
                raise RuntimeError(f"SIS did not converge by t={stop}; delta={delta}, N={A.shape[0]}")
            next_stop = min(2 * stop, cfg["max_T"])
            if next_stop - stop <= 1:
                state, start = tail[:, 0], stop - 1
            else:
                start = stop
            stop = next_stop
        ends[trajectory] = state
        end_times.append(stop)
        diagnostics.append(dict(time=float(stop), change=float(change), residual=float(residual)))
    result = (trajectories, ends, end_times)
    if return_diagnostics:
        result = (*result, diagnostics)
    return (*result, observation_endpoints) if return_observation_endpoints else result
