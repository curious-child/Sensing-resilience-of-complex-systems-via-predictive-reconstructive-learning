"""PRISM pretraining on the original trajectory arrays and per-snapshot fitting."""
from contextlib import ExitStack
import io
import json
import math
import pickle
import random
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from models.pred_model.AE_recon_model import AE_recon_model
from .cache import DATA, ROOT, RESULTS, FAMILIES, model_config, store
from .original_sampling_protocol import seed_original as seed

TASKS = {"joint": 2, "prediction": 0, "reconstruction": 1, "untrained": None}


def graph(x, edges):
    values = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1), dtype="f4")).unsqueeze(-1)
    if values.shape[1:] != (5, 20, 1):
        raise ValueError("Expected five trajectories with ten inputs and ten targets")
    edge = torch.from_numpy(np.ascontiguousarray(edges, dtype=np.int64))
    return Data(x=values[:, :, :10], y=values[:, :, 10:], edge_index=edge, num_nodes=len(values))


# The two SIS files are lists of NumPy arrays. Decode one array at a time
# and retain only sparse edges and five float32 trajectories per graph.
def _numpy_type(module, name):
    if module == "numpy" and name in ("dtype", "ndarray"):
        return getattr(np, name)
    if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("_reconstruct", "scalar"):
        return getattr(np.core.multiarray, name)
    if module in ("numpy.core.numeric", "numpy._core.numeric") and name == "_frombuffer":
        return np.core.numeric._frombuffer
    raise pickle.UnpicklingError(f"Unexpected array type {module}.{name}")


class _TopologyReader(pickle.Unpickler):
    find_class = staticmethod(_numpy_type)


class _ArrayMemo(dict):
    def __setitem__(self, key, value):
        # Individual trajectory buffers are not shared in the released files.
        super().__setitem__(key, Ellipsis if isinstance(value, bytes) and len(value) > 256 else value)

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if value is Ellipsis:
            raise pickle.UnpicklingError("Unexpected shared trajectory buffer")
        return value


def _stream_sis(file, consume):
    class Array:
        def __init__(self, *args):
            pass

        def __setstate__(self, state):
            _, shape, dtype, fortran, raw = state
            if dtype.kind not in "buif":
                raise ValueError("Expected numeric SIS observations")
            consume(np.frombuffer(raw, dtype).reshape(shape, order="F" if fortran else "C"))

    class Reader(pickle._Unpickler):
        def find_class(self, module, name):
            cls = _numpy_type(module, name)
            return Array if cls is np.core.multiarray._reconstruct else cls

    reader = Reader(file)
    reader.memo = _ArrayMemo()
    reader.load()


def sis_graphs(rng, smoke):
    edges, data = {}, []
    limit = 4 if smoke else 66281

    class EnoughSamples(Exception):
        pass

    def topology(a):
        if len(a) > 20:
            edges[index] = (len(a), np.stack(np.nonzero(a)))

    def trajectories(x):
        if index in edges:
            n, edge = edges.pop(index)
            if x.shape != (16, 20, n):
                raise ValueError(f"Mismatched SIS adjacency and trajectories at {index}")
            ids = sorted(rng.sample(range(16), 5))
            data.append(graph(x[ids], edge))

    for name, consume in (("As.pkl", topology), ("numes.pkl", trajectories)):
        index = 0

        def take(a):
            nonlocal index
            consume(a)
            index += 1
            if smoke and (len(edges) if name == "As.pkl" else len(data)) == limit:
                raise EnoughSamples

        path = DATA / "SIS" / name
        with ExitStack() as stack:
            if path.exists():
                source = stack.enter_context(path.open("rb"))
            else:
                archive = stack.enter_context(ZipFile(ROOT / "PRISM-SIS-pretraining.zip"))
                source = stack.enter_context(io.BufferedReader(archive.open("dataset/SIS/" + name), 4 << 20))
            try:
                _stream_sis(source, take)
            except EnoughSamples:
                pass
        if not smoke and index != 89891:
            raise ValueError(f"Incomplete SIS file: {name}")
    if edges or len(data) != limit:
        raise ValueError("Incomplete SIS pretraining data")
    return data


def neuronal_graphs(rng, smoke):
    folder = DATA / "Neuronal_pretrain_nodewise_loguniform_v1"
    metadata = json.loads((folder / "generation.json").read_bytes())
    with (folder / "As.pkl").open("rb") as source:
        topologies = _TopologyReader(source).load()
    if len(topologies) != metadata["saved_samples"] or len(topologies) != 65458:
        raise ValueError("Incomplete neuronal pretraining data")
    data = []
    with np.load(folder / "numes.npz", allow_pickle=False) as traces:
        for i, record in enumerate(topologies[:4] if smoke else topologies):
            x = traces[f"sample_{i:06d}"]
            n = record["n_nodes"]
            if n <= 20 or x.shape != (16, 20, n) or x.dtype != np.float32:
                raise ValueError(f"Invalid neuronal sample {i}")
            e = record["edges"]
            directed = np.concatenate([e, e[:, ::-1]])
            edge = directed[np.lexsort((directed[:, 1], directed[:, 0]))].T
            data.append(graph(x[sorted(rng.sample(range(16), 5))], edge))
    return data


def network(config, device):
    config["device"] = config["Dy_transformer"]["device"] = device
    return AE_recon_model(config).to(device)


def recipe(dynamic, role, cfg):
    net = model_config(dynamic, role)
    schedule = dict(cfg[dynamic])
    lr = cfg["lr"]
    if role.startswith("parameter_comparison/"):
        parameter, value = role.split("/")[1].rsplit("_", 1)
        if parameter == "dropout":
            net["Dy_transformer"]["dropout"] = float(value)
            schedule.update(epochs=schedule["dropout_epochs"], batch=schedule["dropout_batch"])
        elif parameter == "learning_rate":
            lr = float(value)
        else:
            field = "neg_samples_ratio" if parameter == "negative_sampling_ratio" else parameter
            net[field] = float(value)
    return net, schedule, lr


def epoch_settings(schedule, role, epoch):
    """Return the original batch size and loss convention for a one-based epoch."""
    if "initial_epochs" not in schedule:
        return schedule["batch"], False
    batch = schedule["batch"] if epoch <= schedule["initial_epochs"] else schedule["larger_batch"]
    return batch, role == "joint" and epoch < schedule["joint_guard_epoch"]


def fit(run, roles):
    cfg = run.config["pretrain"]
    split = None
    for role in roles:
        task = TASKS.get(role, TASKS["joint"])
        net, schedule, lr = recipe(run.dynamic, role, cfg)
        shared = {k: v for k, v in cfg.items() if not isinstance(v, dict)}
        key = run.key(role, net, schedule, shared, lr)
        if run.reuse(role, key):
            continue
        seed(schedule["untrained_seed"] if task is None else cfg["seed"])
        model = network(net, run.device)
        if task is not None:
            if split is None:
                reader = sis_graphs if run.dynamic == "SIS" else neuronal_graphs
                graphs = reader(random.Random(cfg["seed"]), run.smoke)
                split = train_test_split(graphs, train_size=cfg["train_fraction"], random_state=cfg["seed"])
                print("Pretraining graphs (train, validation)", *(len(g) for g in split), flush=True)
            train, validation = split
            ablation = run.dynamic == "Neuronal" and role in ("prediction", "reconstruction")
            if ablation:
                seed(cfg["seed"])  # Both tasks start from the same seed-123 initialization.
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
            condition = torch.tensor([task], device=run.device)
            epochs = 1 if run.smoke else schedule["epochs"]
            for epoch in range(1, epochs + 1):
                batch, model.legacy_negative_loss = epoch_settings(schedule, role, epoch)
                model.train()
                for sample in DataLoader(train, batch_size=batch, shuffle=True):
                    losses, which = model.training_step(sample.to(run.device), condition)
                    loss = losses[which]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"{role} training loss")
                    optimizer.zero_grad()
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
                    if run.smoke and not norm.item():
                        raise RuntimeError(f"No gradient for {role}")
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    for sample in DataLoader(validation, batch_size=cfg["validation_batch"]):
                        losses, which = model.training_step(sample.to(run.device), condition)
                        if not torch.isfinite(losses[which]):
                            raise FloatingPointError(f"{role} validation loss")
                if epoch % 10 == 0:
                    print(role, epoch, "/", epochs, flush=True)
            del optimizer
        run.save(role, model.cpu().state_dict(), key)


def _widen_attention(model):
    """Use the original FP64 logit guard only for neuronal transductive fitting."""
    import types
    from torch_timeseries.nn import SelfAttention_Family as family

    def wide_exponent(module, args, output):
        # Promote before exp and the score multiplication can overflow fp32.
        return output.double() if bool((output.detach() > 50).any()) else output

    model.cond_pred_model.tau_learner.register_forward_hook(wide_exponent)
    for module in model.modules():
        if not isinstance(module, family.DSAttention):
            continue

        def forward(self, queries, keys, values, attn_mask, tau=None, delta=None, original=module.forward):
            if tau is None or tau.dtype != torch.float64:
                return original(queries, keys, values, attn_mask, tau=tau, delta=delta)
            batch, length, _, width = queries.shape
            dot = torch.einsum("blhe,bshe->bhls", queries, keys)
            scores = dot.double() * tau.unsqueeze(1).unsqueeze(1)
            if delta is not None:
                scores = scores + delta.double().unsqueeze(1).unsqueeze(1)
            if self.mask_flag:
                if attn_mask is None:
                    attn_mask = family.TriangularCausalMask(batch, length, device=queries.device)
                scores.masked_fill_(attn_mask.mask, float("-inf"))
            weights = torch.softmax((self.scale or 1 / math.sqrt(width)) * scores, dim=-1).to(values.dtype)
            weights = self.dropout(weights)
            value = torch.einsum("bhls,bshd->blhd", weights, values).contiguous()
            return value, weights if self.output_attention else None

        module.forward = types.MethodType(forward, module)


def _snapshot_loss(model, sample, task, cfg, smoke):
    """Original per-snapshot Adam loop with the last-ten loss readout."""
    sample = sample.to(model.device)
    if task is None:
        if sample.edge_index.numel():
            return [float(v) for v in model.eval_pred_error(sample)]
        from .original_sampling_protocol import evaluate_original
        result = evaluate_original(model, sample, allow_empty_edges=True)
        return float(result["prediction_loss"]), np.nan
    if not sample.edge_index.numel():
        return np.nan, np.nan
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    history, readouts, patience = [], [], 0
    condition = torch.tensor([task], device=model.device)
    window = cfg["window"]
    model.train()
    for step in range(1 if smoke else cfg["steps"]):
        losses, which = model.training_step_onegraph(sample, condition)
        readouts.append([float(v.detach()) for v in losses[:2]])
        loss = losses[which]
        if torch.isnan(loss):
            continue
        history.append(float(loss.detach()))
        if step >= window:
            mean, sd = np.mean(history[-window:]), np.std(history[-window:])
            small = cfg["absolute_tolerance"]
            converged = sd < small if mean < small else sd / mean < cfg["relative_tolerance"]
            patience = patience + 1 if converged else 0
            if patience > cfg["patience"]:
                break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return np.mean(readouts[-window:], axis=0)


def _snapshot_inputs(dynamic, family, smoke):
    """Restore the 16 SIS trajectories or generate the neuronal forecast targets."""
    from .encoder import PathData
    from .simulation import series
    if family == "SF_degree":
        # The original first batch ran SF random, SF degree, then ER random.
        with np.load(DATA / "SIS/transductive_trajectories.npz") as raw:
            ns, counts = raw["SF_degree_n"], raw["SF_degree_counts"]
            traces, edges = raw["SF_degree"], raw["SF_degree_edges"]
        offset, ptr = np.r_[0, ns.cumsum()], np.r_[0, counts.cumsum()]
        for i in range(len(ns) - 1 if smoke else 0, len(ns)):
            e = edges[ptr[i]:ptr[i + 1]]
            e = np.concatenate((e, e[:, ::-1]))
            yield traces[:, :, offset[i]:offset[i + 1]], e[np.lexsort((e[:, 1], e[:, 0]))].T
        return
    path = PathData(f"{dynamic}/1000/{family}/random/original")
    if dynamic == "SIS":
        with np.load(DATA / "SIS/transductive_trajectories.npz") as raw:
            extra, slots = raw[family], raw[family + "_slots"]
    indices = range(len(path.n))
    if smoke:
        indices = [next(j for j in reversed(indices) if path.graph(j).nnz >= 10)]
    for j in indices:
        matrix = path.graph(j)
        if dynamic == "SIS":
            if not matrix.nnz:
                yield None, None
                continue
            x = np.empty((16, 20, path.n[j]), dtype=np.float32)
            if len(np.unique(np.r_[path.slots[j], slots[j]])) != 16:
                raise ValueError("Incomplete SIS trajectory slots")
            x[path.slots[j]] = path.x(j, 20)
            x[slots[j]] = extra[:, :, path.offset[j]:path.offset[j + 1]]
        else:
            x = series(path, j, matrix)
        yield x, np.stack(matrix.nonzero())


def transductive(run):
    """Recompute Fig. S2 losses independently of the pretrained checkpoints."""
    cfg = run.config["transductive"]
    dyn = run.dynamic
    key = run.key("transductive", cfg, model_config(dyn, "joint"))
    output = RESULTS / f"transductive_{dyn}.npz"
    if not run.force and output.is_file():
        with np.load(output) as saved:
            if str(saved["_config"]) == key:
                print("Reusing", output.name)
                return
    sis = dyn == "SIS"
    groups = (("SF", "SF_degree", "ER"), ("WS", "SBM", "DCSBM", "S1H2")) if sis else (FAMILIES,)
    result = {}
    for families in groups:
        if sis:
            seed(cfg["seed"])
            model = network(model_config(dyn, "joint"), run.device)
            model.legacy_negative_loss = True
        for family in families:
            # Prepare inputs once outside all four optimization loops.
            inputs = list(_snapshot_inputs(dyn, family, run.smoke))
            for role, task in TASKS.items():
                if not sis:
                    seed(cfg["seed"])
                    model = network(model_config(dyn, "joint"), run.device)
                    _widen_attention(model)
                initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
                rows = []
                for x, edges in inputs:
                    if x is None:
                        rows.append((np.nan, np.nan))
                        continue
                    ids = random.sample(range(16), 5)
                    sample = graph(x[ids] if sis else x, edges)
                    if task is not None or not sis:
                        model.load_state_dict(initial)
                    if task is None and not sis:
                        model.eval()
                    rows.append(_snapshot_loss(model, sample, task, cfg, run.smoke))
                # SIS retains the last fitted state between conditions in a batch.
                if family != "SF_degree":
                    result[family + "_" + role.title()] = np.asarray(rows)
                if run.smoke and not np.isfinite(rows).all():
                    raise FloatingPointError(f"Nonfinite snapshot loss for {dyn}/{family}/{role}")
            print("Transductive", dyn, family, len(inputs), flush=True)
            del inputs
    store("transductive", dyn, result, key)
