from __future__ import annotations

import json
from pathlib import Path

from scripts.run_l2q_history_object_centered_hazard import load_prereg


REPOSITORY = Path(__file__).resolve().parents[1]
PREREGISTRATION = (
    REPOSITORY / "experiments/l2q-history-object-centered-hazard-v1.json"
)


def test_l2q_freezes_bounded_object_family_and_exact_ablation() -> None:
    prereg = load_prereg(PREREGISTRATION)
    candidates = prereg["candidate_family"]["candidates"]

    assert prereg["fit"]["history_length_decision_roots"] == 16
    assert prereg["fit"]["history_hidden_width"] == 16
    assert prereg["fit"]["object_token_cap"] == 48
    assert prereg["fit"]["require_zero_token_truncation"] is True
    assert len(candidates) == 3
    assert {row["object_hidden_width"] for row in candidates} == {16, 32}
    assert "history_scalar_centered" in prereg["fit"]["models"]
    assert "history_object_state_only" in prereg["fit"]["models"]
    assert prereg["gate"]["fresh_complete_episode_confirmation_required"]
    assert prereg["online_wine"] is False
    assert prereg["runs_learned_policy"] is False


def test_l2q_preregistration_is_canonical_json_data() -> None:
    text = PREREGISTRATION.read_text(encoding="utf-8")
    assert json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n" == text
