"""Specialist and pooled LoRA adaptation, using the original fitting losses."""
from collections import Counter, defaultdict
from copy import deepcopy
import io
import json
import random
from zipfile import ZipFile

import numpy as np
import torch

from models.lora import attach, LoRALinear
from .cache import DATA, ROOT, FAMILIES, LORA_RANK, LORA_SCALE, model_config
from .encoder import load_model
from .pretraining import graph, seed

SETTINGS = (*FAMILIES, "mixed60", "mixed240")


def samples(dynamic, setting, smoke):
    path = DATA / (dynamic + "_finetuning") / "snapshots.zip"
    group = setting if setting.startswith("mixed") else "special60/" + setting
    if dynamic == "SIS" and not path.is_file():
        with ZipFile(ROOT / "PRISM-SIS-pretraining.zip") as outer:
            path = io.BytesIO(outer.read("dataset/SIS_finetuning/snapshots.zip"))
    with ZipFile(path) as archive:
        rows = json.loads(archive.read("bindings/" + group + ".json"))["graphs"]
        if len(rows) != (240 if setting == "mixed240" else 60):
            raise ValueError("Incomplete snapshot set: " + group)
        keys = sorted(rows)
        if dynamic == "SIS" and setting == "mixed60":
            # Original loop: network family, target degree, deletion position.
            keys.sort(key=lambda k: (FAMILIES.index(rows[k]["family"]),
                                     int(k.split("__k_")[1].split("/")[0])))
        counts = Counter(r["family"] for r in rows.values())
        if smoke:
            keys = [keys[0], keys[-1]]
        result = []
        for k in keys:
            item = rows[k]
            with np.load(io.BytesIO(archive.read(item["member"])), allow_pickle=False) as z:
                sample = graph(z["input"], z["edges"])
            family = item["family"]
            weight = len(rows) / (len(counts) * counts[family])
            result.append((sample, family, weight))
        return result


def step(model, optimizer, batch, clip):
    # Prediction averages over elements, reconstruction over graphs. Use
    # the derivative from the original uncertainty-weighted joint loss.
    model.train()
    optimizer.zero_grad(set_to_none=True)
    n = sum(g.y.numel() for g, _, _ in batch)
    k = len(batch)
    for g, _, weight in batch:
        losses, _ = model.training_step_onegraph(g.to(model.device), torch.tensor([2], device=model.device))
        dp, = torch.autograd.grad(losses[2], losses[0], create_graph=True, retain_graph=True)
        correction = (g.y.numel() / n - 1 / k) * dp * losses[0]
        objective = (losses[2] / k + correction) * weight
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite LoRA fitting loss")
        objective.backward()
        g.cpu()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    return norm


@torch.no_grad()
def evaluate(model, data, fixed_seed):
    # Pair the negative edges across readouts without changing the training RNG.
    model.eval()
    families = defaultdict(list)
    state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[] if model.device == "cpu" else [torch.device(model.device)]):
            for g, family, _ in data:
                random.seed(fixed_seed)
                torch.random.default_generator.manual_seed(fixed_seed)
                if model.device != "cpu":
                    torch.cuda.default_generators[torch.device(model.device).index or 0].manual_seed(fixed_seed)
                values, _ = model.training_step_onegraph(g.to(model.device), torch.tensor([2], device=model.device))
                families[family].append([float(v) for v in values])
                g.cpu()
    finally:
        random.setstate(state)
    scores = np.mean([np.mean(group, axis=0) for group in families.values()], axis=0)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite LoRA readout")
    return scores


def plateau(history, cfg):
    window, patience = cfg["window"], cfg["patience"]
    if len(history) < max(cfg["min_epochs"], 2 * window + patience - 1):
        return False
    values = np.asarray(history)
    for end in range(len(values) - patience + 1, len(values) + 1):
        previous = values[end - 2 * window:end - window].mean(axis=0)
        current = values[end - window:end].mean(axis=0)
        relative = np.abs(current - previous) / np.maximum(np.abs(previous), 1e-12)
        if not np.all(relative < cfg["relative_tolerance"]):
            return False
    return True


def merged(model):
    result = deepcopy(model).cpu()
    with torch.no_grad():
        for name, layer in list(result.named_modules()):
            if isinstance(layer, LoRALinear):
                layer.base.weight.add_((layer.B @ layer.A) * layer.scale)
                parent, _, member = name.rpartition(".")
                setattr(result.get_submodule(parent), member, layer.base)
    return result.state_dict()


def fit(run, setting):
    cfg = run.config["finetune"]
    for group in ([setting] if setting else SETTINGS):
        pooled = group == "mixed240"
        stem = "finetuning/" + ("mixed_240" if pooled else "mixed_60" if group == "mixed60" else group + "_60")
        key = run.key(group, cfg, LORA_RANK, LORA_SCALE, model_config(run.dynamic, "joint"), parent="joint")
        keep_adapter = pooled and run.dynamic == "Neuronal"
        if run.reuse(stem, key) and (not keep_adapter or run.reuse(stem + "_lora", key)):
            continue
        data = samples(run.dynamic, group, run.smoke)
        seed(cfg["seed"])
        model = load_model(run.dynamic, "joint", run.device)
        if run.dynamic == "Neuronal":
            seed(cfg["seed"])
        attach(model, LORA_RANK, LORA_SCALE)
        seed(cfg["seed"])
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        order_rng = random.Random(cfg["seed"])
        history = []
        if pooled:
            best = evaluate(model, data, cfg["seed"])[2]
            best_state = deepcopy(model.state_dict())
        for _ in range(1 if run.smoke else cfg["epochs"]):
            order = list(range(len(data)))
            order_rng.shuffle(order)
            for start in range(0, len(order), cfg["batch"]):
                batch = [data[i] for i in order[start:start + cfg["batch"]]]
                norm = step(model, optimizer, batch, cfg["clip"])
                if run.smoke and (not norm.item() or not any(
                        torch.any(layer.B) for layer in model.modules() if isinstance(layer, LoRALinear))):
                    raise RuntimeError("No LoRA update")
            if pooled:
                scores = evaluate(model, data, cfg["seed"])
                history.append(scores[:2])
                if scores[2] < best:
                    best, best_state = scores[2], deepcopy(model.state_dict())
                if plateau(history, cfg):
                    break
        if pooled:
            model.load_state_dict(best_state)
        if keep_adapter:
            run.save(stem + "_lora", {k: p.detach().cpu() for k, p in model.named_parameters()
                                      if p.requires_grad}, key)
        run.save(stem, merged(model), key)
        if run.smoke:
            restored = load_model(run.dynamic, stem, run.device)
            np.testing.assert_allclose(evaluate(restored, data, cfg["seed"]),
                                       evaluate(model, data, cfg["seed"]), rtol=2e-5, atol=1e-8)
