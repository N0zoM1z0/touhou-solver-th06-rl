from __future__ import annotations

import json
from pathlib import Path

from scripts.run_l2p_fixed_history_centered_hazard import load_prereg


REPOSITORY = Path(__file__).resolve().parents[1]
PREREGISTRATION = (
    REPOSITORY / "experiments/l2p-fixed-history-centered-hazard-v1.json"
)


def test_l2p_freezes_one_causal_history_and_finite_temporal_family() -> None:
    prereg = load_prereg(PREREGISTRATION)
    candidates = prereg["candidate_family"]["candidates"]

    assert prereg["fit"]["history_length_decision_roots"] == 16
    assert prereg["fit"]["history_padding"].startswith("none-drop")
    assert prereg["fit"]["history_resets_on_hit_or_ineligible_root"] is True
    assert len(candidates) == 4
    assert {row["encoder_kind"] for row in candidates} == {"flat", "gru"}
    assert prereg["fit"]["maximum_parameter_count"] == 12000
    assert prereg["gate"]["fresh_complete_episode_confirmation_required"]
    assert prereg["online_wine"] is False
    assert prereg["runs_learned_policy"] is False


def test_l2p_preregistration_is_canonical_json_data() -> None:
    text = PREREGISTRATION.read_text(encoding="utf-8")
    assert json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n" == text
