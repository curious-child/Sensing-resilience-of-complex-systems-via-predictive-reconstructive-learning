"""Reuse an experiment when its settings and the weights it uses match."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
RUN = os.environ.get("PRISM_RUN") or "published"
if RUN not in ("published", "retrained", "smoke"):
    raise ValueError("Expected PRISM_RUN=published, retrained or smoke")
OUTPUT_ROOT = ROOT if RUN == "published" else ROOT / RUN
WEIGHTS = OUTPUT_ROOT / "pretrained_models"
RESULTS = OUTPUT_ROOT / "experiment_results"
DYNAMICS = ("SIS", "Neuronal")
EXPERIMENTS = ("training_comparison", "training_objectives", "baseline_indicators",
               "path_coverage", "resilience_classification", "representation_tsne",
               "transition_prediction", "scaling")

RATIOS = (.002, .005, .01, .02, .05, .1, .2, .4, .8, 1.)
FAMILIES = ("ER", "WS", "SBM", "SF", "DCSBM", "S1H2")
ROLES = ("joint", "reconstruction", "prediction", "untrained")
GROUPS = ("random", "degree", "continuous", "discontinuous")
SIS_VARIANTS = ("negative_sampling_ratio_3", "degree_loss_weight_10", "learning_rate_1e-4",
                "dropout_0.05", "dropout_0.10", "dropout_0.20", "dropout_0.50")
SIS_RECOVERY = 6.
SIS_MLP = "parameter_comparison/dropout_0.05"
SCALE_FAMILIES = ("ER", "SF")
SCALE_METHODS = ("knn", "mlp", "resinf", "gbb")
SAMPLES_PER_FAMILY = 10
LORA_RANK, LORA_SCALE = 8, 2.
SEED = 1029
BATCH_SIZE = 8
TRIALS = 10
NEIGHBORS = 4
KNN = dict(n_neighbors=NEIGHBORS, weights='distance', metric='euclidean')
FEATURES = {'SIS': ('std',), 'Neuronal': ('max', 'min', 'mean', 'std')}
WINDOW = 5
TSNE_OPTIONS = dict(init="pca", learning_rate="auto", random_state=42, max_iter=1000)
RESINF = dict(input_plane=5, seq_len=10, trans_layers=1, gcn_layers=3, hidden_layers=1,
              gcn_emb_size=8, trans_emb_size=32, pool_type="virtual", n_heads=4)


def read(file):
    with np.load(file, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def model_config(dyn, role, config=None):
    if config is None:
        config = yaml.safe_load((ROOT / "configs/model.yaml").read_text(encoding="utf-8"))
    return config.get(dyn + "_" + role, config[dyn])


def settings(name, dyn):
    """Return the parameters, PRISM models and additional weights used by this run."""
    if name not in EXPERIMENTS or dyn not in DYNAMICS or (name == "scaling" and dyn != "SIS"):
        raise ValueError((name, dyn))
    if name == "training_comparison":
        roles = ["joint", "finetuning/mixed_60", "finetuning/mixed_240"]
        roles.extend(f"finetuning/{family}_60" for family in FAMILIES)
        if dyn == "SIS":
            roles.extend("parameter_comparison/" + s for s in SIS_VARIANTS)
            return (SEED,), roles, ()
        from dataset.neuronal import PARAMETERS
        return (SEED, PARAMETERS, LORA_RANK, LORA_SCALE), roles, ("finetuning/mixed_240_lora",)
    if name == "training_objectives":
        return (), ROLES, ()
    if name == "baseline_indicators":
        return (), ("joint",), ()
    if name == "path_coverage":
        from . import scoring
        params = (scoring.thresholds, scoring.min_side, scoring.distance_limit, scoring.models)
        return params, (*ROLES, "finetuning/mixed_60", "finetuning/mixed_240"), ()
    if name == "resilience_classification":
        tasks = ("binary",) if dyn == "SIS" else ("binary", "three_class")
        banks = [f"classification/{task}_{method}" for task in tasks for method in ("mlp", "resinf")]
        roles = (*ROLES, SIS_MLP) if dyn == "SIS" else ROLES
        return (RATIOS, TRIALS, KNN, FEATURES[dyn], BATCH_SIZE, RESINF), roles, banks
    if name == "representation_tsne":
        with np.load(DATA / dyn / "projection_frame.npz", allow_pickle=False) as frame:
            perplexity = int(frame["perplexity"])
        return (TSNE_OPTIONS, perplexity, BATCH_SIZE), ("joint",), ()
    if name == "transition_prediction":
        from dataset import sis, neuronal
        simulation = (sis.SIMULATION, SIS_RECOVERY) if dyn == "SIS" else neuronal.PARAMETERS
        return (WINDOW, NEIGHBORS, TRIALS, GROUPS, simulation), ROLES, ()
    # S13 aggregates measured predictions, time and memory without running a model.
    return (SCALE_FAMILIES, SCALE_METHODS, SAMPLES_PER_FAMILY), (), ()


def signature(name, dyn):
    params, roles, extra = settings(name, dyn)
    config = yaml.safe_load((ROOT / "configs/model.yaml").read_text(encoding="utf-8")) if roles else {}
    models = {role: model_config(dyn, role, config) for role in roles}
    key = json.dumps([name, dyn, params, models], sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(key.encode())
    for stem in (*roles, *extra):
        digest.update(stem.encode())
        weight = hashlib.sha256()
        with (WEIGHTS / dyn / (stem + ".pt")).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                weight.update(chunk)
        digest.update(weight.digest())
    return digest.hexdigest()


def store(name, dyn, values, key=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    file = RESULTS / f"{name}_{dyn}.npz"
    if any(np.asarray(v).dtype.hasobject for v in values.values()):
        raise TypeError("Result arrays must not contain Python objects")
    key = key or signature(name, dyn)
    with NamedTemporaryFile(dir=RESULTS, delete=False) as tmp:
        np.savez_compressed(tmp, _config=key, **values)
    os.replace(tmp.name, file)


def ensure(name, dyn, cache_only=False):
    file = RESULTS / f"{name}_{dyn}.npz"
    key = signature(name, dyn)
    try:
        data = read(file)
        if str(data.pop("_config")) == key:
            print("Read", file.name, flush=True)
            return data
    except (FileNotFoundError, ValueError, EOFError, BadZipFile, KeyError):
        pass
    if cache_only:
        raise RuntimeError(f"Missing, invalid or incompatible cache: {file.name}")
    print("Compute", file.name, flush=True)
    if name == "scaling":
        from .scaling import compute
    elif name == "transition_prediction":
        from .transition import compute
    elif name in ("representation_tsne", "resilience_classification"):
        from .classification import compute
    else:
        from .paths import compute
    data = compute(name, dyn)
    store(name, dyn, data, key)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=EXPERIMENTS)
    p.add_argument("dynamics", choices=DYNAMICS)
    p.add_argument("--cache-only", action="store_true")
    a = p.parse_args()
    ensure(a.experiment, a.dynamics, a.cache_only)
