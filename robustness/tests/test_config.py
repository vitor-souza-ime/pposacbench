import json
from pathlib import Path

import pytest

from humanoid_benchmark.config import load_config, validate_config

CONFIG = Path(__file__).parents[1] / "configs" / "benchmark.json"


def test_default_configuration_is_valid():
    config = load_config(CONFIG)
    assert len(config["training_seeds"]) == 10
    assert {s["name"] for s in config["scenarios"]} >= {"nominal", "lateral_push", "low_friction"}


def test_configuration_requires_nominal_scenario():
    config = json.loads(CONFIG.read_text())
    config["scenarios"] = [s for s in config["scenarios"] if s["name"] != "nominal"]
    with pytest.raises(ValueError):
        validate_config(config)
