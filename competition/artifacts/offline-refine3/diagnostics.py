"""Diagnostic replay of the unchanged Qwen offline row; run inside the Halo Hopper image.

CUDA event intervals include launch gaps, not just kernel busy time. Diagnostic
throughput and memory are not clean baseline measurements. No tensors are modified.
"""

import argparse
import functools
import json
import os
import runpy
import sys
import time
from pathlib import Path

import torch
import yaml
from transformers import TrainerCallback

import halo.entrypoints.script as script_runner
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from scripts.benchmarks.reference.launching import (
    launch_env,
    launch_overrides,
    render_config,
)
from scripts.benchmarks.reference.rows import Point, load_rows

ROW = "qwen3-4b-offline-grpo-1gpu"


def mark():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def aggregate(records):
    valid = sum(r["valid_tokens"] for r in records)
    negative = sum(r["negative_tokens"] for r in records)
    clamped = sum(r["floor_active_tokens"] for r in records)
    return {
        "steps": len(records),
        "valid_tokens": valid,
        "negative_tokens": negative,
        "floor_active_tokens": clamped,
        "floor_active_pct_all_valid": 100 * clamped / valid if valid else None,
        "floor_active_pct_negative_valid": 100 * clamped / negative if negative else None,
        "geometry": {
            key: sum(r["geometry"][key] for r in records)
            for key in (
                "body_tokens",
                "head_rows",
                "valid_body_tokens",
                "valid_completion_tokens",
                "padded_body_slots",
                "padded_completion_slots",
            )
        },
        "mean_host_ms": {key: sum(r["host_ms"][key] for r in records) / len(records) for key in records[0]["host_ms"]}
        if records
        else {},
        "mean_ms": {key: sum(r["ms"][key] for r in records) / len(records) for key in records[0]["ms"]}
        if records
        else {},
    }


class Diagnostics(TrainerCallback):
    def __init__(self, output):
        self.output = output
        self.records = []
        self.events = {}
        self.raw_scores = []
        self.mask = None
        self.attached = False
        self.metadata = {}
        self.geometry = {}

    def point(self, name):
        if name in self.events:
            raise RuntimeError(f"Repeated diagnostic boundary {name}; expected one microbatch per step")
        self.events[name] = mark()

    def duration(self, start, end):
        return self.events[start].elapsed_time(self.events[end])

    def timed(self, start, end, function, *args, **kwargs):
        self.point(start)
        result = function(*args, **kwargs)
        self.point(end)
        return result

    def attach(self, trainer):
        if self.attached:
            return
        if trainer.args.gradient_accumulation_steps != 1 or trainer.beta != 0:
            raise RuntimeError("This diagnostic is restricted to the reference single-GPU beta=0/accum=1 row")
        if not trainer._scores_full_logits:
            raise RuntimeError("Expected the reference full-logits scoring path")
        model = trainer.model
        body = model.get_decoder()
        head = model.get_output_embeddings()
        self.metadata = {
            "gpu": torch.cuda.get_device_name(),
            "attention_backend": model.config._attn_implementation,
            "gradient_checkpointing": trainer.args.gradient_checkpointing,
            "gradient_checkpointing_kwargs": trainer.args.gradient_checkpointing_kwargs,
            "optimizer": str(trainer.args.optim),
            "batch": trainer.args.per_device_train_batch_size,
            "unpadded": bool(getattr(trainer, "_use_unpadded_offline", False)),
            "offline_step": bool(getattr(trainer, "_offline_step_enabled", False)),
            "loss_filter": trainer.args.logging_nan_inf_filter,
        }
        sys.stdout.write("DIAGNOSTIC_CONFIG " + json.dumps(self.metadata) + "\n")
        sys.stdout.flush()

        def body_pre(module, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            self.geometry["body_shape"] = list(ids.shape)
            self.geometry["selected_backend"] = model.config._attn_implementation
            self.geometry["body_tokens"] = ids.numel()
            self.geometry["cu_present"] = all(
                kwargs.get(k) is not None
                for k in (
                    "cu_seq_lens_q",
                    "cu_seq_lens_k",
                    "max_length_q",
                    "max_length_k",
                )
            )
            self.point("body_forward_start")

        body.register_forward_pre_hook(body_pre, with_kwargs=True)
        body.register_forward_hook(lambda module, args, result: self.point("body_forward_end"))

        def head_pre(module, args):
            self.geometry["head_rows"] = args[0].numel() // args[0].size(-1)
            self.point("head_forward_start")
            if not args[0].requires_grad:
                raise RuntimeError("Expected a trainable full-finetune head input")
            args[0].register_hook(lambda grad: self.point("head_backward_end"))

        def head_post(module, args, result):
            self.point("head_forward_end")
            result.register_hook(lambda grad: self.point("head_backward_start"))

        head.register_forward_pre_hook(head_pre)
        head.register_forward_hook(head_post)
        original_clip = trainer._clip_grad_norm

        @functools.wraps(original_clip)
        def clip(*args, **kwargs):
            start = time.perf_counter()
            result = self.timed("clip_start", "clip_end", original_clip, *args, **kwargs)
            self.host_ms["clip"] = (time.perf_counter() - start) * 1000
            self.geometry["norm_dtype"] = str(result.dtype)
            return result

        trainer._clip_grad_norm = clip
        original_zero = model.zero_grad

        @functools.wraps(original_zero)
        def zero(*args, **kwargs):
            if "optimizer_end" not in self.events:
                return original_zero(*args, **kwargs)
            start = time.perf_counter()
            self.point("zero_start")
            result = original_zero(*args, **kwargs)
            self.point("zero_end")
            self.host_ms["zero_grad"] = (time.perf_counter() - start) * 1000
            return result

        model.zero_grad = zero
        original_backward = trainer.accelerator.backward

        @functools.wraps(original_backward)
        def backward(*args, **kwargs):
            return self.timed("backward_start", "backward_end", original_backward, *args, **kwargs)

        trainer.accelerator.backward = backward
        self.attached = True

    def on_step_begin(self, args, state, control, **kwargs):
        self.events = {}
        self.raw_scores = []
        self.geometry = {}
        self.host_ms = {}
        self.point("step_start")

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.point("optimizer_start")

    def on_optimizer_step(self, args, state, control, **kwargs):
        self.point("optimizer_end")

    def on_step_end(self, args, state, control, **kwargs):
        self.point("step_end")
        if len(self.raw_scores) != 1:
            raise RuntimeError("Expected one objective observation per optimizer step")
        q, advantages, mask, floor = self.raw_scores[0]
        with torch.no_grad():
            valid = mask.bool()
            negative = (advantages < 0).unsqueeze(1) & valid
            floor_active = negative & (q < floor)
            counts = torch.stack(
                (
                    valid.sum(),
                    negative.sum(),
                    floor_active.sum(),
                    self.geometry.pop("body_valid_tensor"),
                )
            )
        torch.cuda.synchronize()
        n_valid, n_negative, n_floor, n_body = counts.cpu().tolist()
        self.geometry.update(
            valid_body_tokens=n_body,
            valid_completion_tokens=n_valid,
            logps_dtype=str(q.dtype),
        )
        if self.metadata["unpadded"]:
            assert self.geometry["body_tokens"] == n_body
            assert self.geometry["head_rows"] == n_valid
            assert self.geometry["body_shape"][0] == 1
            if self.metadata["offline_step"] and self.metadata["batch"] == 1:
                assert not self.geometry["cu_present"] and self.geometry["selected_backend"] == "sdpa"
            else:
                assert self.geometry["cu_present"] and self.geometry["selected_backend"] == "flash_attention_3"
        assert q.dtype == torch.float32
        body_forward = self.duration("body_forward_start", "body_forward_end")
        head_forward = self.duration("head_forward_start", "head_forward_end")
        loss_forward = self.duration("loss_forward_start", "loss_forward_end") - body_forward - head_forward
        head_backward = self.duration("head_backward_start", "head_backward_end")
        loss_backward = self.duration("backward_start", "head_backward_start")
        body_backward = self.duration("head_backward_end", "backward_end")
        optimizer = self.duration("optimizer_start", "optimizer_end")
        step = self.duration("step_start", "step_end")
        accounted = (
            body_forward + head_forward + loss_forward + head_backward + loss_backward + body_backward + optimizer
        )
        record = {
            "step": state.global_step,
            "floor": float(floor),
            "valid_tokens": n_valid,
            "negative_tokens": n_negative,
            "floor_active_tokens": n_floor,
            "floor_active_pct_all_valid": 100 * n_floor / n_valid if n_valid else None,
            "floor_active_pct_negative_valid": 100 * n_floor / n_negative if n_negative else None,
            "ms": {
                "body_forward": body_forward,
                "body_backward_recompute_and_gradient_accumulation": body_backward,
                "head_forward": head_forward,
                "head_backward": head_backward,
                "loss_scoring_and_metrics_forward": loss_forward,
                "loss_backward": loss_backward,
                "optimizer": optimizer,
                "other_including_clipping": step - accounted,
                "step_cuda_elapsed": step,
            },
        }
        record["ms"]["clip_norm_and_scale"] = self.duration("clip_start", "clip_end")
        record["ms"]["zero_grad_cuda_interval"] = self.duration("zero_start", "zero_end")
        record["host_ms"] = self.host_ms.copy()
        record["geometry"] = self.geometry.copy()
        optimizer = kwargs.get("optimizer")
        optimizer = getattr(optimizer, "optimizer", optimizer)
        tables = getattr(optimizer, "_hopper_tables", {})
        record["optimizer_tables"] = {
            "builds": getattr(optimizer, "_hopper_table_builds", None),
            "tables": len(tables),
            "bytes": sum(
                t.index.numel() * t.index.element_size() + t.hparams.numel() * t.hparams.element_size()
                for t in tables.values()
            ),
        }
        self.records.append(record)
        with (self.output / "steps.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        sys.stdout.write("DIAGNOSTIC_STEP " + json.dumps(record) + "\n")
        sys.stdout.flush()
        self.raw_scores = []
        self.mask = None

    def on_train_end(self, args, state, control, **kwargs):
        if len(self.records) != 100:
            raise RuntimeError(f"Expected 100 reference steps, got {len(self.records)}")
        summary = {
            "diagnostic_only": True,
            "timing": "CUDA elapsed intervals include launch gaps; body backward includes gradient accumulation. Statistics are reduced after the step end event. Use clean measure.json for throughput and peak VRAM.",
            "configuration": self.metadata,
            "all_steps": aggregate(self.records),
            "steps_6_to_100": aggregate(self.records[5:]),
        }
        (self.output / "diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n")
        sys.stdout.write("DIAGNOSTIC_SUMMARY " + json.dumps(summary) + "\n")
        sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", required=True, type=int, choices=(1, 8))
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name():
        raise SystemExit("Expose exactly one H200 with CUDA_VISIBLE_DEVICES before running")
    row = load_rows()[ROW]
    values = launch_env(args.root.resolve(), row, Point(6144, args.batch), row["steps"], args.out)
    template = Path(row["config"]).read_text()
    config = args.out / "config.yaml"
    config.write_text(render_config(template, values))
    os.environ.update(row.get("env", {}))
    os.environ.update(values)
    os.environ["HF_DATASETS_CACHE"] = str(args.out / "datasets-cache")
    observer = Diagnostics(args.out)
    original_step = OfflineGRPOTrainer.training_step
    original_loss = OfflineGRPOTrainer._compute_loss_inner
    original_objective = OfflineGRPOTrainer._token_objective
    original_callbacks = script_runner.configure_balancing_and_build_callbacks

    @functools.wraps(original_step)
    def training_step(trainer, *args, **kwargs):
        observer.attach(trainer)
        return original_step(trainer, *args, **kwargs)

    @functools.wraps(original_loss)
    def compute_loss(trainer, model, inputs, *args, **kwargs):
        observer.mask = inputs["completion_attention_mask"].detach()
        observer.geometry["body_valid_tensor"] = inputs["prompt_attention_mask"].sum() + observer.mask.sum()
        observer.geometry["padded_body_slots"] = (
            inputs["prompt_input_ids"].numel() + inputs["completion_input_ids"].numel()
        )
        observer.geometry["padded_completion_slots"] = inputs["completion_input_ids"].numel()
        return observer.timed(
            "loss_forward_start",
            "loss_forward_end",
            original_loss,
            trainer,
            model,
            inputs,
            *args,
            **kwargs,
        )

    @functools.wraps(original_objective)
    def objective(trainer, logps, advantages, ref_logps, min_log_prob):
        if min_log_prob is None or observer.mask is None:
            raise RuntimeError("Expected a live floor and completion mask")
        observer.raw_scores.append((logps.detach(), advantages.detach(), observer.mask, min_log_prob))
        return original_objective(trainer, logps, advantages, ref_logps, min_log_prob)

    def callbacks(*args, **kwargs):
        return [*original_callbacks(*args, **kwargs), observer]

    OfflineGRPOTrainer.training_step = training_step
    OfflineGRPOTrainer._compute_loss_inner = compute_loss
    OfflineGRPOTrainer._token_objective = objective
    script_runner.configure_balancing_and_build_callbacks = callbacks
    recording = Path("scripts/benchmarks/reference/recording.py")
    sys.argv = [
        str(recording),
        row["script"],
        str(config),
        *launch_overrides(row, yaml.safe_load(template)),
    ]
    runpy.run_path(str(recording), run_name="__main__")


if __name__ == "__main__":
    main()
