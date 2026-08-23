from __future__ import annotations

import json
from pathlib import Path

from scripts.run_l2q_history_object_centered_hazard_v2 import load_prereg


REPOSITORY = Path(__file__).resolve().parents[1]
PREREGISTRATION = (
    REPOSITORY / "experiments/l2q-history-object-centered-hazard-v2.json"
)


def test_l2q_v2_changes_only_bounded_zero_truncation_capacity() -> None:
    prereg = load_prereg(PREREGISTRATION)
    audit = prereg["prototype_evidence"]["all_corpus_root_count_audit"]

    assert prereg["supersedes"] == "l2q-history-object-centered-hazard-v1"
    assert prereg["fit"]["object_token_cap"] == 72
    assert audit["maximum_observed_tokens"] == 68
    assert audit["roots_above_48"] == 60
    assert audit["learner_labels_or_predictions_read"] is False
    assert prereg["fit"]["require_zero_token_truncation"] is True
    assert prereg["online_wine"] is False
    assert prereg["runs_learned_policy"] is False


def test_l2q_v2_preregistration_is_canonical_json_data() -> None:
    text = PREREGISTRATION.read_text(encoding="utf-8")
    assert json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n" == text
