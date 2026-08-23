from __future__ import annotations

import json
from pathlib import Path

from scripts.diagnose_l2n_intention_boundaries import load_prereg


REPOSITORY = Path(__file__).resolve().parents[1]
PREREGISTRATION = (
    REPOSITORY / "experiments/l2n-intention-boundary-diagnosis-v1.json"
)


def test_l2n_preregistration_is_read_only_post_hoc_diagnosis() -> None:
    prereg = load_prereg(PREREGISTRATION)

    assert prereg["data"]["reuses_previously_evaluated_validation"] is True
    assert prereg["data"]["independent_confirmation"] is False
    assert prereg["gate"]["descriptive_only"] is True
    assert prereg["gate"]["new_fit_admitted"] is False
    assert prereg["gate"]["online_wine_admitted"] is False
    assert prereg["gate"]["value_learning_admitted"] is False


def test_l2n_preregistration_is_canonical_json_data() -> None:
    observed = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))

    assert observed["schema"] == "th06-rl-l2n-intention-boundary-prereg-v1"
    assert observed["online_wine"] is False
    assert observed["fits_model"] is False
