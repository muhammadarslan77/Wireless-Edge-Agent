from pathlib import Path

import pytest

from wireless_edge import ConfigError, load_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.toml"


def test_default_config_loads_with_expected_values() -> None:
    config = load_config(DEFAULT_CONFIG)
    assert config.task.min_input_bytes == 250_000
    assert config.task.max_input_bytes == 2_000_000
    assert config.task.min_cycles_per_byte == 500.0
    assert config.task.max_cycles_per_byte == 2000.0
    assert config.task.output_size_bytes == 10_000
    assert config.computing.user_cpu_frequency_hz == 1e9
    assert config.computing.edge_cpu_frequency_hz == 1e10
    assert config.wireless.bandwidth_hz == 1e6
    assert config.wireless.noise_spectral_density_w_per_hz == pytest.approx(3.981071705534986e-21)
    assert config.wireless.path_loss.path_loss_exponent == 3.5
    assert config.evaluation.random_seeds == (1, 2, 3, 4, 5)
    assert config.evaluation.tasks_per_seed == 100


def test_missing_required_value_has_actionable_error(tmp_path: Path) -> None:
    text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    text = text.replace("min_input_bytes = 250000\n", "")
    path = tmp_path / "missing.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=r"\[task\].*min_input_bytes"):
        load_config(path)


def test_invalid_ranges_are_rejected(tmp_path: Path) -> None:
    text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    text = text.replace("temporal_correlation = 0.9", "temporal_correlation = 1.2")
    path = tmp_path / "invalid.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="temporal_correlation"):
        load_config(path)


def test_missing_file_has_meaningful_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.toml")


def test_unit_consistency_by_explicit_names_and_positive_scales() -> None:
    config = load_config(DEFAULT_CONFIG)
    assert config.task.min_input_bytes > 0
    assert config.computing.user_cpu_frequency_hz > 0
    assert config.wireless.bandwidth_hz > 0
    assert config.wireless.noise_spectral_density_w_per_hz > 0
    assert config.wireless.channel_slot_duration_s > 0
    assert config.query.server_processing_delay_s >= 0
    assert config.evaluation.energy_normalization_j > 0
    assert config.evaluation.communication_normalization_bytes > 0
