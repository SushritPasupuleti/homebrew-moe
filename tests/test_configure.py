from homebrew_moe.cli.configure import generate_config, write_config
from homebrew_moe.config import DEFAULT_CONFIG, load_config


def test_generate_16gb_config_fits_training_budget(tmp_path) -> None:
    config, report = generate_config(
        DEFAULT_CONFIG,
        vram_gb=16,
        reserve_fraction=0.45,
        bytes_per_parameter=18,
        name="homebrew-moe-16gb",
    )

    assert report["estimated_training_state_bytes"] <= report["optimizer_and_model_budget_bytes"]
    assert 100_000_000 <= config.total_parameter_count <= 600_000_000
    assert config.context_length == DEFAULT_CONFIG.context_length
    assert config.name == "homebrew-moe-16gb"

    output = tmp_path / "model-16gb.yaml"
    write_config(config, output)
    assert load_config(output) == config


def test_generated_16gb_config_preserves_valid_moe_routing() -> None:
    config, _ = generate_config(
        DEFAULT_CONFIG,
        vram_gb=16,
        reserve_fraction=0.45,
        bytes_per_parameter=18,
        name=None,
    )

    config.validate()
    assert config.experts_per_token <= config.num_experts
    assert all(layer < config.num_layers for layer in config.moe_layers)
