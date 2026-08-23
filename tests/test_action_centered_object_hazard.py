from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from th06_rl.action_centered_object_hazard import (
    evaluate_history_object_hazard_models,
    fit_history_object_hazard_models,
    history_object_hazard_predictions,
)
from th06_rl.action_intention_objects import (
    OBJECT_HISTORY_DATASET_SCHEMA,
    ObjectHistoryActionIntentionDataset,
)
from th06_rl.factual_primitive_dataset import TOKEN_FEATURE_NAMES

from tests.test_action_centered_history_hazard import _dataset as _history_dataset


def _dataset(name: str) -> ObjectHistoryActionIntentionDataset:
    source = _history_dataset(name)
    source = replace(source, history_features=np.zeros_like(source.history_features))
    phases = np.where((source.source.group_ids // 100) % 2 == 0, -1.0, 1.0)
    token_cap = 4
    tokens = np.zeros(
        (source.rows, token_cap, len(TOKEN_FEATURE_NAMES)), dtype=np.float32
    )
    masks = np.zeros((source.rows, token_cap), dtype=np.bool_)
    tokens[:, 0, 6] = phases
    masks[:, 0] = True
    return ObjectHistoryActionIntentionDataset(
        OBJECT_HISTORY_DATASET_SCHEMA,
        token_cap,
        source,
        tokens,
        masks,
        np.ones(source.rows, dtype=np.int16),
        np.zeros(source.rows, dtype=np.int16),
        source.inventory,
    )


def test_object_set_recovers_action_interaction_missing_from_scalars() -> None:
    train = _dataset("train")
    validation = _dataset("validation")
    state = fit_history_object_hazard_models(
        train,
        history_hidden_width=8,
        object_hidden_width=8,
        head_hidden_width=16,
        epochs=100,
        batch_size=512,
        learning_rate=0.003,
        weight_decay=0.0,
        gradient_clip_norm=5.0,
        seed=20260870,
        threads=2,
        expected_torch_version=torch.__version__,
    )
    result = evaluate_history_object_hazard_models(
        state,
        validation,
        batch_size=512,
        bootstrap_samples=200,
        bootstrap_seed=20260871,
        randomization_samples=200,
        randomization_seed=20260872,
        calibration_bins=10,
        minimum_favorable_episodes=6,
        maximum_randomization_p=0.05,
        maximum_calibration_in_the_large_absolute=1.0,
        maximum_expected_calibration_error=1.0,
        maximum_saturated_fraction=1.0,
    )
    centered, _ = history_object_hazard_predictions(
        state,
        validation,
        model_name="history_object_centered",
        batch_size=512,
    )
    uncentered, _ = history_object_hazard_predictions(
        state,
        validation,
        model_name="history_object_uncentered",
        batch_size=512,
    )

    assert not np.array_equal(centered, uncentered)
    assert result["gates"]["object_set_improves_same_rows_scalar_history"] is True
    assert result["gates"][
        "history_object_improves_history_object_state_only"
    ] is True
    assert result["gates"]["history_object_assignment_alignment"] is True
    assert result["maximum_admissible_mean_action_deviation"] <= 1e-5
    assert result["summary"]["current_observed_objects_only"] is True
    assert result["summary"]["counterfactual_successors"] is False
    assert result["summary"]["online_policy_admitted"] is False
