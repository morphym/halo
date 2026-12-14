#!/usr/bin/env python
"""Portable planning, safe GPU selection and pinned-model counts without a GPU allocation."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import Qwen3Config, Qwen3ForCausalLM

from scripts.benchmarks.portable import policy
from scripts.benchmarks.portable.experiment import stage_rollouts, training_template
from scripts.benchmarks.portable.run import main
from scripts.benchmarks.reference.provenance import require_data
from scripts.benchmarks.reference.rows import CANONICAL_FILE, data_dir

FOLDER = Path(__file__).resolve().parents[3] / "scripts/benchmarks/portable"


def test_gpu_selection_respects_uuid_and_refuses_ambiguous_or_older_cards():
    cards = policy.parse_inventory(
        "0, GPU-aaa, NVIDIA H200, 143158, 140000, 9.0, 580.1\n"
        "1, GPU-bbb, NVIDIA RTX PRO 6000 Blackwell, 97887, 96000, 12.0, 580.1\n"
    )
    assert policy.gpu_kind(policy.select_gpu(cards, visible="GPU-aaa")) == "h200"
    assert policy.gpu_kind(policy.select_gpu(cards, device="1")) == "rtx-pro-6000"
    with pytest.raises(ValueError, match="exactly one"):
        policy.select_gpu(cards)
    with pytest.raises(ValueError, match="multi-GPU"):
        policy.select_gpu(cards, visible="0")
    with pytest.raises(ValueError, match="disables"):
        policy.select_gpu(cards, visible="")
    ada = policy.GPU("0", "GPU-ccc", "NVIDIA RTX 6000 Ada", 48000, 47000, (8, 9), "580.1")
    with pytest.raises(ValueError, match="Unsupported"):
        policy.gpu_kind(ada)


def test_rtx_and_explicit_sdpa_preserve_retention_without_hopper_assumptions():
    rtx = policy.profile("rtx-pro-6000")
    assert rtx["attention"] == "sdpa" and rtx["env"]["HALO_OFFLINE_RETENTION"] == "on"
    assert rtx["env"]["HALO_OFFLINE_UNPADDING"] == rtx["env"]["HALO_OFFLINE_STEP"] == "off"
    h200 = policy.profile("h200", "sdpa-retention")
    assert h200["attention"] == "sdpa" and "hopper-1.3.0" in h200["image"]
    assert h200["env"] == rtx["env"]
    assert policy.profile("h200")["attention"] is None


def test_large_batch_plans_and_cpu_only_cli(monkeypatch, capsys):
    monkeypatch.setattr("scripts.benchmarks.portable.run.detect_gpu", lambda *a: pytest.fail("GPU probe"))
    assert main(["--gpu", "h200"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["batches"]["qwen3-0.6b"][-2:] == [32, 64]
    assert plan["batches"]["qwen3-1.7b"][-1] == 32
    assert plan["launches_including_discarded_warmups"] == 112
    assert main(["--gpu", "rtx-pro-6000"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [model["key"] for model in plan["models"]] == ["qwen3-0.6b", "qwen3-1.7b"]
    with pytest.raises(SystemExit):
        main(["--gpu", "h200", "--batches", "128"])


def test_custom_template_keeps_the_reference_loss_data_seed_and_optimizer():
    source = (FOLDER.parent / "reference/configs/qwen3-4b-offline-grpo-1gpu.yaml").read_text()
    model = json.loads((FOLDER / "models.json").read_text())[0]
    actual = yaml.safe_load(training_template(source, model, policy.profile("rtx-pro-6000")))
    original = yaml.safe_load(source)
    for key in ("dataset", "learning_rate", "loss_type", "seed", "data_seed", "max_steps", "optim", "max_grad_norm"):
        assert actual[key] == original[key]
    assert actual["model_name_or_path"] == model["id"]
    assert actual["model_revision"] == model["revision"]
    assert actual["attn_implementation"] == "sdpa"


def test_run_binds_gpu_before_importing_the_training_driver(monkeypatch, capsys):
    gpu = policy.GPU("1", "GPU-selected", "NVIDIA H200", 143158, 140000, (9, 0), "580.1")
    monkeypatch.setattr("scripts.benchmarks.portable.run.detect_gpu", lambda *a: gpu)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "old-value")

    def load(name):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-selected"
        return SimpleNamespace(run=lambda *a: 0)

    monkeypatch.setattr("scripts.benchmarks.portable.run.importlib.import_module", load)
    assert main(["--run", "--models", "qwen3-0.6b"]) == 0
    capsys.readouterr()


def test_rollout_staging_copies_both_files_and_resumes_without_hiding_corruption(tmp_path):
    source = tmp_path / CANONICAL_FILE
    payload = b'{"prompt":"test"}\n'
    source.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    source.with_suffix(".jsonl.sha256").write_text(digest + "\n")
    row = {"id": "portable-toy-offline", "launcher": "python", "dataset": {"sha256": digest}}
    target = data_dir(tmp_path, row["id"], 6144) / CANONICAL_FILE
    for _ in range(2):
        stage_rollouts(source, target)
        assert require_data(tmp_path, row, [6144]) == {"6144": digest}
        assert target.read_bytes() == payload
    target.write_bytes(b"corrupt")
    stage_rollouts(source, target)
    with pytest.raises(ValueError, match="sha256"):
        require_data(tmp_path, row, [6144])
    assert source.read_bytes() == payload


@pytest.mark.parametrize("key", ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b"])
def test_unique_model_parameters_match_pinned_meta_model(key):
    registry = json.loads((FOLDER / "models.json").read_text())
    model = next(item for item in registry if item["key"] == key)
    config = Qwen3Config.from_dict(json.loads((FOLDER / "model_configs" / (key + ".json")).read_text()))
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        instantiated = Qwen3ForCausalLM(config)
    assert sum(p.numel() for p in instantiated.parameters()) == model["parameters"]
    assert model["full_bf16_state_floor_gib"] == model["parameters"] * 8 / 2**30
    assert len(model["revision"]) == 40


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
