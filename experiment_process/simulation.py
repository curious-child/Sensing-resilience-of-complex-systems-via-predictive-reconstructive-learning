"""Reconstruct the neuronal forecasts and repeated Neutral observations."""
import hashlib
import numpy as np
from .cache import SEED, SIS_RECOVERY

BOUND_RETRY_RTOL = 1e-9
BOUND_RETRY_ATOL = 1e-11
class BoundRetryExhausted(RuntimeError):
    """A single path's segment still failed after its tighter replay."""


def simulate_with_bound_retry(a, settings, initials):
    """Retry only out-of-range segments, then let the original guard accept them."""
    from unittest.mock import patch
    from dataset import neuronal as generator

    solve = generator.solve_ivp
    degree_max = float(np.asarray(a.sum(axis=1)).max())
    slot, upper = -1, None

    def bounded_solve(fun, span, y0, *args, **options):
        nonlocal slot, upper
        if span[0] == 0:
            slot += 1
            upper = max(float(y0.max()), degree_max)
        original = solve(fun, span, y0, *args, **options)
        expected_shape = (a.shape[0], len(options["t_eval"]))
        if not original.success or original.y.shape != expected_shape or not np.isfinite(original.y).all():
            return original
        low, high = float(original.y.min()), float(original.y.max())
        if low >= -1e-7 and high <= upper + 1e-6:
            return original
        tighter = dict(options, rtol=min(options["rtol"], BOUND_RETRY_RTOL),
                       atol=min(options["atol"], BOUND_RETRY_ATOL))
        retried = solve(fun, span, y0, *args, **tighter)
        if not retried.success or retried.y.shape != expected_shape or not np.isfinite(retried.y).all():
            raise BoundRetryExhausted(f"RK45 bound retry failed at trajectory {slot}, segment {span}: {retried.message}")
        new_low, new_high = float(retried.y.min()), float(retried.y.max())
        if new_low < -1e-7 or new_high > upper + 1e-6:
            raise BoundRetryExhausted(
                f"RK45 bounds still exceeded at trajectory {slot}, segment {span}: "
                f"min={new_low}, max={new_high}, upper={upper}")
        return retried

    # This runner integrates serially. Restore the shared function after this snapshot.
    with patch.object(generator, "solve_ivp", bounded_solve):
        return generator.simulate(a, settings["parameters"], settings, "perturbation", SEED, initials=initials)


def physical_inputs(a, identity, snapshot):
    from dataset import neuronal

    seed = np.frombuffer(hashlib.sha256(identity.encode()).digest()[:16], dtype="<u4").tolist()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, *seed, snapshot]))
    n = a.shape[0]
    initial = np.empty((16, n), dtype=np.float32)
    initial[0], initial[15] = 0., 5.
    initial[1:15] = rng.uniform(.01, 10., size=(14, n))
    settings = neuronal.settings()
    x, terminal, convergence, _ = simulate_with_bound_retry(a, settings, initial)
    ids = [0, *sorted(rng.choice(np.arange(1, 15), size=3, replace=False).tolist()), 15]
    bounds = settings["simulation"]
    if (x.shape != (16, 20, n) or not np.array_equal(x[:, 0], initial) or not np.isfinite(x).all()
            or terminal.shape != (16, n) or not np.isfinite(terminal).all() or len(convergence) != 16
            or any(c["change"] > bounds["change_tol"] or c["residual"] > bounds["residual_tol"]
                   or c["time"] > bounds["max_T"] for c in convergence)):
        raise ValueError("Physical input or terminal convergence verification failed")
    return np.ascontiguousarray(x[ids], dtype=np.float32), ids, terminal.mean(axis=1).tolist(), convergence


def fixed_observation(matrix, dynamic, key, slots):
    """Repeat the original fixed-topology simulation with its five trajectory identities."""
    from dataset import sis


    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:15], 16))
    n = matrix.shape[0]
    if dynamic == 'SIS':
        settings = dict(sis.SIMULATION, trajectories=5)
        initial = rng.uniform(0, 1, (16, n)).astype(np.float32)
        values, _, _ = sis.simulate(matrix, SIS_RECOVERY, settings, rng, False, initial_conditions=initial[slots])
    else:
        from dataset import neuronal


        initial = np.empty((16, n), np.float32)
        initial[0], initial[15] = 0, 5
        initial[1:15] = rng.uniform(.01, 10., (14, n))
        settings = neuronal.settings()
        settings['simulation']['random_trajectories'] = len(slots) - 2
        values, _, _, _ = simulate_with_bound_retry(matrix, settings, initial[slots])
    return np.ascontiguousarray(values[:, :10], dtype=np.float32)


def series(path,j,matrix):
    if path.dynamic=='SIS':
        return path.x(j,20)
    from dataset import neuronal
    settings=neuronal.settings()
    settings['simulation']['random_trajectories']=3
    x=path.x(j)
    values=simulate_with_bound_retry(matrix,settings,np.ascontiguousarray(x[:,0]))[0]
    data=np.ascontiguousarray(values,dtype=np.float32)
    if not np.array_equal(data[:,:10],x):
        _,size,family,_,parent=path.key.split('/')
        key=f'{size}/{family}/{parent}' if j==0 else path.key.split('/',1)[1]
        data=physical_inputs(matrix,key,j)[0].astype('f4')
    if not np.array_equal(data[:,:10],x):
        raise ValueError(f"Trajectory replay differs on {path.key} at {j}")
    return data
