from __future__ import annotations

import json
from pathlib import Path

from scripts.run_l2o_bounded_action_centered_hazard import load_prereg


REPOSITORY = Path(__file__).resolve().parents[1]
PREREGISTRATION = (
    REPOSITORY / "experiments/l2o-bounded-action-centered-hazard-v1.json"
)


def test_l2o_freezes_finite_bounded_development_family() -> None:
    prereg = load_prereg(PREREGISTRATION)
    candidates = prereg["candidate_family"]["candidates"]

    assert len(candidates) == 8
    assert {row["hidden_width"] for row in candidates} == {0, 16, 32}
    assert {row["loss_name"] for row in candidates} == {"bernoulli-log", "brier"}
    assert prereg["fit"]["models"] == ["centered", "uncentered", "state_only"]
    assert prereg["fit"]["output_link"] == "sigmoid"
    assert prereg["data"]["reuses_previously_evaluated_validation_as_development"]
    assert prereg["gate"]["fresh_complete_episode_confirmation_required"]
    assert prereg["online_wine"] is False
    assert prereg["runs_learned_policy"] is False


def test_l2o_preregistration_is_canonical_json_data() -> None:
    text = PREREGISTRATION.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n" == text
