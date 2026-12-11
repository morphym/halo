"""Sub-block retention preserves the offline step while adapting to allocated-memory pressure."""

import copy
import math
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.trainers.grpo.offline import retention
from halo.trainers.grpo.offline.retention import (
    OfflineRetentionStepMixin,
    RetentionPrice,
    SubblockRetention,
    build_offline_retention,
)


def _model(dtype=torch.float32):
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(config).to(dtype=dtype).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def _loss(model):
    ids = torch.tensor([[1, 7, 3, 12, 8, 4, 6, 2, 9]])
    return model(input_ids=ids, labels=ids).loss


def test_price_moves_both_directions_and_obeys_bounds():
    price = RetentionPrice(value=0.5)
    price.update(25, 100)
    assert price.value == pytest.approx(0.5 * math.exp(0.25 - 0.72))
    low = price.value
    price.update(95, 100)
    assert price.value == pytest.approx(low * math.exp(0.95 - 0.72))
    for _ in range(100):
        price.update(0, 100)
    assert price.value == price.minimum
    for _ in range(100):
        price.update(100, 100)
    assert price.value == price.maximum


def test_mlp_sheds_before_attention_and_bottom_before_top():
    price = RetentionPrice(value=0.3)
    assert not price.retains(0, "mlp", 4)
    assert price.retains(0, "attn", 4)
    assert price.retains(3, "mlp", 4)
    price.value = 0.5
    assert not price.retains(0, "attn", 4)  # Strict survival inequality.
    assert price.retains(3, "attn", 4)
    price.value = 2.0
    assert not any(price.retains(i, kind, 4) for i in range(4) for kind in ("attn", "mlp"))


@pytest.mark.parametrize("allocated,total", [(-1, 100), (1, 0)])
def test_invalid_pressure_is_refused(allocated, total):
    with pytest.raises(ValueError, match="memory"):
        RetentionPrice().update(allocated, total)


def test_pressure_reads_allocated_without_touching_peak_or_reserved():
    controller = SubblockRetention(_model(), total_memory=100, price=RetentionPrice(value=0.5))
    controller.prepare()
    with (
        mock.patch.object(torch.cuda, "memory_allocated", return_value=25) as allocated,
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=AssertionError("reserved is not pressure")),
        mock.patch.object(torch.cuda, "reset_peak_memory_stats", side_effect=AssertionError("peak reset")),
    ):
        controller.capture_pressure()
        result = controller.commit()
    allocated.assert_called_once_with(torch.device("cpu"))
    assert result["retention/forward_pressure"] == 0.25
    assert controller.price.value < 0.5


@pytest.mark.parametrize("price", [2.0, 0.3, 1e-6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_whole_layer_and_subblock_checkpoint_loss_gradient_parity(price, dtype):
    torch.manual_seed(4)
    base = _model(dtype)
    candidate = copy.deepcopy(base)
    controller = SubblockRetention(candidate, total_memory=100, price=RetentionPrice(value=price))
    controller.prepare()
    assert not any(layer.gradient_checkpointing for layer in candidate.model.layers)
    assert all(layer.gradient_checkpointing for layer in base.model.layers)
    base_loss, candidate_loss = _loss(base), _loss(candidate)
    torch.testing.assert_close(candidate_loss, base_loss, rtol=0, atol=0)
    base_loss.backward()
    candidate_loss.backward()
    tolerance = {"rtol": 0.02, "atol": 0.002} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 1e-7}
    for (name, expected), (actual_name, actual) in zip(
        base.named_parameters(), candidate.named_parameters(), strict=True
    ):
        assert actual_name == name
        assert expected.grad is not None and actual.grad is not None, name
        torch.testing.assert_close(actual.grad, expected.grad, **tolerance, msg=name)


def test_eval_and_no_grad_bypass_checkpointing():
    model = _model()
    controller = SubblockRetention(model, total_memory=100)
    controller.prepare()
    with mock.patch.object(retention, "checkpoint", side_effect=AssertionError("unexpected checkpoint")):
        model.eval()
        _loss(model)
        model.train()
        with torch.no_grad():
            _loss(model)


def test_retry_tightening_changes_the_failed_policy_without_replaying_identical_masks():
    controller = SubblockRetention(_model(), total_memory=100, price=RetentionPrice(value=1e-6))
    assert controller.tighten()
    assert not all(controller.price.retains(i, kind, 4) for i in range(4) for kind in ("attn", "mlp"))
    controller.price.value = controller.price.maximum
    assert not controller.tighten()


def test_resume_restores_the_next_price_from_the_saved_optimizer_step():
    controller = SubblockRetention(_model(), total_memory=100)
    state = SimpleNamespace(global_step=9, log_history=[{"step": 9, "retention/next_price": 0.125}])
    controller.restore(state)
    controller.prepare()
    assert controller.active_price == 0.125
    stale = SubblockRetention(_model(), total_memory=100)
    with pytest.raises(ValueError, match="last optimizer step"):
        stale.restore(SimpleNamespace(global_step=10, log_history=state.log_history))


def test_price_change_does_not_change_an_inflight_backward():
    model = _model()
    controller = SubblockRetention(model, total_memory=100)
    controller.prepare()
    original = retention.checkpoint
    with mock.patch.object(retention, "checkpoint", wraps=original) as checkpoints:
        loss = _loss(model)
        assert checkpoints.call_count == 8
        controller.price.value = controller.price.minimum
        loss.backward()
        assert checkpoints.call_count == 8
    assert controller.active_price == 2.0
    assert all(parameter.grad is not None for parameter in model.parameters())


class _AttemptTrainer:
    def training_step(self, model, inputs, num_items_in_batch=None):
        self.attempts += 1
        assert all(parameter.grad is None for parameter in model.parameters())
        self.draws.append(torch.rand(()).item())
        self._activation_retention.pending_metrics = (self.attempts,)
        self._activation_retention.forward_allocated = 25
        model.weight.grad = torch.full_like(model.weight, self.attempts)
        if self.attempts == 1:
            raise torch.OutOfMemoryError("synthetic backward OOM")
        return torch.tensor(3.0)


class _RetryTrainer(OfflineRetentionStepMixin, _AttemptTrainer):
    def __init__(self, controller):
        self._activation_retention = controller
        self.attempts = 0
        self.draws = []
        self.metrics = []

    def _record_sign_metrics(self, attempt):
        self.metrics.append(attempt)


def test_oom_retry_clears_partial_gradients_and_restores_rng():
    controller = SubblockRetention(_model(), total_memory=100, price=RetentionPrice(value=0.3))
    model = torch.nn.Linear(2, 1, bias=False)
    trainer = _RetryTrainer(controller)
    state = torch.tensor([1, 2], dtype=torch.uint8)
    with (
        mock.patch.object(torch.cuda, "get_rng_state", return_value=state),
        mock.patch.object(torch.cuda, "set_rng_state") as restore,
        mock.patch.object(torch.cuda, "empty_cache") as clear,
    ):
        loss = trainer.training_step(model, {})
    assert loss.item() == 3
    assert trainer.attempts == 2
    assert trainer.draws[0] == trainer.draws[1]
    assert trainer.metrics == [2]
    assert len(controller.history) == 1
    assert controller.history[0]["retention/price"] > 0.3
    assert torch.equal(model.weight.grad, torch.full_like(model.weight, 2))
    restore.assert_called_once_with(state, torch.device("cpu"))
    clear.assert_called_once()


def _args(**overrides):
    values = {
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "n_gpu": 1,
        "torch_compile": False,
        "gradient_checkpointing_plan": "off",
        "gradient_accumulation_steps": 1,
        "kl_beta": 0,
        "use_chunked_grpo_logprobs": False,
    }
    return SimpleNamespace(**(values | overrides))


def test_factory_auto_skips_cpu_and_explicit_on_refuses(monkeypatch):
    model = _model()
    monkeypatch.setenv("HALO_OFFLINE_RETENTION", "auto")
    assert build_offline_retention(model, _args(), is_vlm=False) is None
    monkeypatch.setenv("HALO_OFFLINE_RETENTION", "on")
    with pytest.raises(ValueError, match="CUDA"):
        build_offline_retention(model, _args(), is_vlm=False)


@pytest.mark.parametrize("override", [{"torch_compile": True}, {"gradient_accumulation_steps": 2}])
def test_factory_refuses_conflicting_execution_modes(monkeypatch, override):
    monkeypatch.setenv("HALO_OFFLINE_RETENTION", "on")
    with pytest.raises(ValueError, match="compile, another checkpoint plan or gradient accumulation"):
        build_offline_retention(_model(), _args(**override), is_vlm=False)
