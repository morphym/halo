#!/usr/bin/env python
"""Plan or run paired single-GPU offline comparisons without modifying the reference kit."""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.portable.policy import batch_plan, detect_gpu, gpu_kind, model_keys, profile  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="train; without this flag only print the plan")
    parser.add_argument("--gpu", choices=("auto", "h200", "rtx-pro-6000"), default="auto")
    parser.add_argument("--device", help="physical nvidia-smi index or GPU UUID; exactly one GPU is used")
    parser.add_argument(
        "--models", default="auto", help="comma-separated models.json keys; auto uses smaller models on RTX"
    )
    parser.add_argument("--batches", default="auto", help="auto GPU/model sweep, or comma-separated batches 1..64")
    parser.add_argument("--path", choices=("auto", "sdpa-retention"), default="auto")
    parser.add_argument("--base", default="d18283633f241412d888c2d9a3c3858698be38bd")
    parser.add_argument("--root", type=Path, default=Path("/tmp/halo-portable"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args(argv)
    available = json.loads(Path(__file__).with_name("models.json").read_text())
    try:
        if args.repeats < 3 or args.timeout <= 0:
            raise ValueError("Use at least three repeats and a positive launch timeout")
        gpu = detect_gpu(args.device) if args.run or args.gpu == "auto" else None
        kind = gpu_kind(gpu) if gpu is not None else args.gpu
        if args.run and args.gpu != "auto" and args.gpu != kind:
            raise ValueError("Requested profile does not match the detected GPU")
        selected = model_keys(kind) if args.models == "auto" else args.models.split(",")
        if len(selected) != len(set(selected)) or set(selected) - {m["key"] for m in available}:
            raise ValueError("--models must name distinct keys from models.json")
        models = [next(m for m in available if m["key"] == key) for key in selected]
        batches = batch_plan(kind, models, args.batches)
    except ValueError as error:
        parser.error(str(error))
    plan = {
        "type": "portable exploratory comparison; not an official reference result",
        "hardware": None if gpu is None else gpu.record(),
        "profile": profile(kind, args.path),
        "base_commit": args.base,
        "models": models,
        "batches": batches,
        "steps": 100,
        "seed": 42,
        "repeats": args.repeats,
        "launches_including_discarded_warmups": sum(map(len, batches.values())) * (args.repeats * 2 + 2),
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.run:
        # Bind the chosen card before importing Torch/Transformers, which may initialize CUDA while importing.
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu.uuid
        return importlib.import_module("scripts.benchmarks.portable.experiment").run(args, plan, gpu, ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
