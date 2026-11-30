from homebrew_moe.config import DEFAULT_CONFIG, ModelConfig


def test_default_configuration_targets_four_billion_parameters() -> None:
    DEFAULT_CONFIG.validate()
    assert 3_800_000_000 <= DEFAULT_CONFIG.total_parameter_count <= 4_200_000_000


def test_each_expert_is_between_200m_and_250m_parameters() -> None:
    assert 200_000_000 <= DEFAULT_CONFIG.expert_parameter_count <= 250_000_000


def test_invalid_expert_size_is_rejected() -> None:
    config = ModelConfig(expert_intermediate_size=1_024)
    try:
        config.validate()
    except ValueError as error:
        assert "each expert" in str(error)
    else:
        raise AssertionError("expected invalid expert size to be rejected")
