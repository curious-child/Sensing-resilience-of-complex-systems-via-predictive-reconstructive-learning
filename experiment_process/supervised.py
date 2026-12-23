"""Train frozen-encoder MLP heads and full ResInf models on the original splits."""
import math
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader

from . import resinf
from .cache import BATCH_SIZE, RATIOS, TRIALS, SIS_MLP, RESINF, model_config
from .classification import Classifier, graph_set, load_head
from .encoder import load_model
from .original_sampling_protocol import seed_original


def reference_indices(labels, classes, ratio, seed):
    """Preserve binary class order and the original progressive three-class quota."""
    count = math.ceil(len(labels) * ratio / classes)
    groups = [np.flatnonzero(labels == i) for i in range(classes)]
    if classes == 2:
        count = min(count, *(len(group) for group in groups))
        groups.reverse()
    indices = []
    rng = np.random.RandomState(seed)
    for group in groups:
        if classes == 3:
            rng = np.random.RandomState(seed)
            count = min(count, len(group))
        indices.extend(rng.permutation(group)[:count].tolist())
    random.Random(seed).shuffle(indices)
    return indices


def learning_rate_factor(epoch, epochs, fraction):
    warmup = int(epochs * fraction)
    if epoch < warmup:
        return epoch / max(1, warmup)
    return .5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))


@torch.no_grad()
def validate(model, validation, classes, device, method):
    model.eval()
    if method == "resinf":
        return resinf.predict(model, validation, classes, device)
    predictions = []
    for graph in DataLoader(validation, batch_size=BATCH_SIZE, shuffle=False):
        out = model(graph.to(device))
        if not torch.isfinite(out).all():
            raise FloatingPointError("Nonfinite MLP validation output")
        pred = (out.reshape(-1) > .5).long() if classes == 2 else out.argmax(-1)
        predictions.extend(pred.cpu().tolist())
    return predictions


def train_one(run, train, validation, labels, task, method, encoder, seed):
    cfg = run.config["supervised"]
    opt = cfg[method]
    device = run.device
    classes = 2 if task == "binary" else 3
    seed_original(seed)
    rng = torch.Generator().manual_seed(seed)
    if method == "mlp":
        model = Classifier(encoder, classes).to(device)
        lr = opt[task + "_lr"]
        loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=rng)
    else:
        model = resinf.build_model(classes).to(device)
        lr = opt["lr"]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=cfg["weight_decay"])
    # A single-epoch check must execute an actual update even during warmup.
    epochs = 1 if run.smoke else opt["epochs"]
    if method == "mlp":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: learning_rate_factor(epoch, epochs, opt["warmup"]))
    criterion = torch.nn.BCELoss() if classes == 2 else torch.nn.CrossEntropyLoss()
    best = -1.
    if run.smoke:
        before = [p.detach().clone() for p in params]
    for _ in range(epochs):
        model.train()  # Keep the original encoder dropout active, with frozen parameters.
        batches = loader if method == "mlp" else (train[i] for i in torch.randperm(len(train), generator=rng))
        for sample in batches:
            if method == "mlp":
                sample = sample.to(device)
                scores, target = model(sample), sample.y
            else:
                scores, _ = resinf.output(model, sample, classes, device)
                target = torch.tensor([sample.y], device=device)
            loss = (criterion(scores.reshape(-1), target.float()) if classes == 2
                    else criterion(scores, target.long()))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {task} {method} training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if method == "mlp":
            scheduler.step()
        predicted = validate(model, validation, classes, device, method)
        score = f1_score(labels, predicted, average="weighted")
        if score > best:
            best = score
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                     if method != "mlp" or not k.startswith("encoder.")}
    if run.smoke:
        if all(torch.equal(p, old) for p, old in zip(params, before)):
            raise RuntimeError(f"No parameter update for {method}")
        if method == "mlp":
            restored = load_head(Classifier(encoder, classes), state)
        else:
            restored = resinf.build_model(classes)
            restored.load_state_dict(state)
        if validate(restored.to(device), validation, classes, device, method) != predicted:
            raise RuntimeError("Classifier reload changed predictions")
    return state


def fit(run, task, model):
    cfg = run.config["supervised"]
    tasks = ("binary",) if run.dynamic == "SIS" else ("binary", "three_class")
    for name in ([task] if task else tasks):
        classes = 2 if name == "binary" else 3
        for method in ([model] if model else ("mlp", "resinf")):
            stem = f"classification/{name}_{method}"
            role = SIS_MLP if run.dynamic == "SIS" else "joint"
            parent = role if method == "mlp" else None
            net = model_config(run.dynamic, role) if parent else RESINF
            key = run.key(stem, cfg, RATIOS, TRIALS, BATCH_SIZE, net, parent=parent)
            if run.reuse(stem, key):
                continue
            encoder = load_model(run.dynamic, role, run.device) if parent else None
            train, y, _ = graph_set(run.dynamic, "train", name, resinf_slots=method == "resinf")
            val, truth, _ = graph_set(run.dynamic, "validation", name, resinf_slots=method == "resinf")
            if run.smoke:
                subset = np.concatenate([np.flatnonzero(truth == i)[:2] for i in range(classes)])
                val, truth = [val[i] for i in subset], truth[subset]
            bank = {}
            for ratio in (RATIOS[:1] if run.smoke else RATIOS):
                print(stem, "fraction", ratio, flush=True)
                for trial in range(1 if run.smoke else TRIALS):
                    seed = cfg[name + "_seed"] + trial * cfg["trial_stride"]
                    indices = reference_indices(y, classes, ratio, seed)
                    bank[f"{ratio:.3f}/{trial}"] = train_one(
                        run, [train[i] for i in indices], val, truth, name, method, encoder, seed)
            run.save(stem, bank, key)
            del train, val, bank, encoder
