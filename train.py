"""Train the PRISM models locally, keeping publication checkpoints read-only."""
import argparse
from collections import OrderedDict
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import torch
import yaml


class Run:
    """Save only inference weights. A config key on the mapping needs no sidecar."""
    def __init__(self, args, cache):
        self.dynamic = args.dynamics
        self.smoke = args.smoke
        self.force = args.from_scratch
        self.device = args.device or ("cuda:0" if torch.cuda.is_available() and not self.smoke else "cpu")
        self.config = yaml.safe_load((cache.ROOT / "configs/training.yaml").read_text(encoding="utf8"))
        self.folder = cache.WEIGHTS / self.dynamic
        if cache.RUN == "published":
            raise RuntimeError("Refusing to train into publication weights")

    def path(self, stem):
        return self.folder / (stem + ".pt")

    def key(self, *settings, parent=None):
        digest = hashlib.sha256(json.dumps(
            [self.dynamic, self.smoke, settings], sort_keys=True).encode())
        if parent:
            with self.path(parent).open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
        return digest.hexdigest()

    def reuse(self, stem, key):
        path = self.path(stem)
        if self.force or not path.is_file():
            return False
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if getattr(saved, "prism_config", None) != key:
            return False
        print("Reusing", stem, flush=True)
        return True

    def save(self, stem, state, key):
        path = self.path(stem)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = OrderedDict(state)
        payload.prism_config = key
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            torch.save(payload, tmp)
            if self.smoke:
                loaded = torch.load(tmp, map_location="cpu", weights_only=True)
                for name, value in payload.items():
                    torch.testing.assert_close(loaded[name], value, rtol=0, atol=0, check_device=False)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        print("Saved", stem, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pretrain", "finetune", "supervised", "transductive", "all"))
    parser.add_argument("--dynamics", choices=("SIS", "Neuronal"), required=True)
    parser.add_argument("--objective", choices=("joint", "prediction", "reconstruction", "untrained", "all"))
    parser.add_argument("--setting", help="mixed60, mixed240 or one of ER, WS, SBM, SF, DCSBM, S1H2")
    parser.add_argument("--task", choices=("binary", "three_class"))
    parser.add_argument("--model", choices=("mlp", "resinf"))
    parser.add_argument("--smoke", action="store_true", help="Small real-data training and reload check")
    parser.add_argument("--from-scratch", action="store_true", help="Rebuild requested models and dependencies")
    parser.add_argument("--device", help="Examples: cpu, cuda:0")
    args = parser.parse_args()
    os.environ["PRISM_RUN"] = "smoke" if args.smoke else "retrained"
    from experiment_process import cache, pretraining, finetuning, supervised
    for opt, stage in (("objective", "pretrain"), ("setting", "finetune"),
                       ("task", "supervised"), ("model", "supervised")):
        if getattr(args, opt) and args.stage != stage:
            parser.error(f"--{opt} applies only to {stage}")
    if args.task == "three_class" and args.dynamics == "SIS":
        parser.error("SIS uses binary classification")
    if args.setting and args.setting not in finetuning.SETTINGS:
        parser.error("Unknown setting: " + args.setting)
    run = Run(args, cache)
    torch.set_num_threads(1 if run.smoke else 2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(run.dynamic, args.stage, run.device, cache.OUTPUT_ROOT, flush=True)
    stages = {args.stage} if args.stage != "all" else {"pretrain", "finetune", "supervised", "transductive"}
    roles = []
    if "pretrain" in stages:
        if (args.objective or "joint") == "all" or args.stage == "all":
            roles.extend(cache.ROLES)
            if run.dynamic == "SIS":
                roles.extend("parameter_comparison/" + v for v in cache.SIS_VARIANTS)
        else:
            roles.append(args.objective or "joint")
    if "finetune" in stages:
        roles.append("joint")
    if "supervised" in stages and args.model != "resinf":
        roles.append(cache.SIS_MLP if run.dynamic == "SIS" else "joint")
    if roles:
        pretraining.fit(run, list(dict.fromkeys(roles)))
    if "finetune" in stages:
        finetuning.fit(run, args.setting)
    if "supervised" in stages:
        supervised.fit(run, args.task, args.model)
    if "transductive" in stages:
        pretraining.transductive(run)


if __name__ == "__main__":
    main()
