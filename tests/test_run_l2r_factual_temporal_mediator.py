from __future__ import annotations

import json
from pathlib import Path

from scripts.run_l2r_factual_temporal_mediator import load_prereg


REPOSITORY = Path(__file__).resolve().parents[1]
PREREGISTRATION = REPOSITORY / "experiments/l2r-factual-temporal-mediator-v1.json"


def test_l2r_is_one_fixed_causal_development_gate() -> None:
    prereg = load_prereg(PREREGISTRATION)

    assert prereg["fit"]["models"] == [
        "factorized_centered",
        "marginal_primary",
        "factorized_state_only",
    ]
    assert prereg["targets"]["marginalization"].startswith(
        "Marginal HIT probability"
    )
    assert prereg["gate"]["auxiliary_accuracy_alone_can_pass"] is False
    assert prereg["representation_contract"]["forbidden"].startswith(
        "realized future lifecycle"
    )
    assert prereg["data"]["independent_confirmation"] is False
    assert prereg["online_wine"] is False
    assert prereg["runs_learned_policy"] is False


def test_l2r_preregistration_is_canonical_json_data() -> None:
    text = PREREGISTRATION.read_text(encoding="utf-8")
    assert json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n" == text
