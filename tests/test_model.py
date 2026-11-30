import pytest
import torch

from homebrew_moe.cli.train import check_training_hardware, resolve_training_device
from homebrew_moe.config import ModelConfig
from homebrew_moe.model import CausalLanguageModel


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        context_length=16,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        dense_intermediate_size=64,
        expert_intermediate_size=128,
        num_experts=2,
        experts_per_token=1,
        moe_layers=(1,),
        tie_embeddings=False,
    )


def test_actual_parameter_count_matches_estimate() -> None:
    config = tiny_config()
    model = CausalLanguageModel(config)
    assert model.count_parameters() == config.total_parameter_count


def test_model_forward_returns_logits_and_router_losses() -> None:
    config = tiny_config()
    model = CausalLanguageModel(config)
    tokens = torch.randint(0, config.vocab_size, (2, 8))
    logits, auxiliary_loss, router_z_loss = model(tokens)
    assert logits.shape == (2, 8, config.vocab_size)
    assert auxiliary_loss.ndim == 0
    assert router_z_loss.ndim == 0
    assert torch.isfinite(logits).all()


def test_auto_device_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert resolve_training_device("auto").type == "cuda"


def test_auto_device_falls_back_to_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert resolve_training_device("auto").type == "mps"


def test_explicit_mps_overrides_available_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert resolve_training_device("mps").type == "mps"


def test_hardware_check_reports_resolved_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert check_training_hardware("auto")["backend"] == "mps"


def test_unavailable_requested_device_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    with pytest.raises(RuntimeError, match="cuda was requested"):
        resolve_training_device("cuda")
