from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from th06_rl.temporal_mediator_hazard import (
    evaluate_temporal_mediator_models,
    fit_temporal_mediator_models,
    temporal_event_targets,
    temporal_mediator_predictions,
)

from tests.test_action_centered_object_hazard import _dataset as _object_dataset


def _dataset(name: str):
    dataset = _object_dataset(name)
    diagnostic = dataset.source.source
    labels = diagnostic.labels
    hit_offsets = np.where(labels, 5, -1).astype(np.int16)
    observed_lengths = np.where(labels, 6, 12).astype(np.int16)
    action_end = np.where(labels, 2, -1).astype(np.int16)
    dead_end = np.where(labels, 4, -1).astype(np.int16)
    diagnostic = replace(
        diagnostic,
        hit_offsets=hit_offsets,
        first_nonintended_execution_offsets=action_end,
        first_control_dead_end_offsets=dead_end,
        observed_lengths=observed_lengths,
    )
    history = replace(dataset.source, source=diagnostic)
    return replace(dataset, source=history)


def test_event_targets_are_first_event_and_right_censored() -> None:
    dataset = _dataset("targets")
    targets = temporal_event_targets(dataset)
    positive = int(np.flatnonzero(dataset.source.source.labels)[0])
    negative = int(np.flatnonzero(~dataset.source.source.labels)[0])

    assert np.flatnonzero(targets["action_end"]["labels"][positive]).tolist() == [2]
    assert np.flatnonzero(targets["action_end"]["at_risk"][positive]).tolist() == [0, 1, 2]
    assert np.flatnonzero(targets["control_dead_end"]["labels"][positive]).tolist() == [4]
    assert np.flatnonzero(targets["physical_hit"]["labels"][positive]).tolist() == [5]
    assert int(np.sum(targets["physical_hit"]["at_risk"][positive])) == 6
    assert not np.any(targets["physical_hit"]["labels"][negative])
    assert int(np.sum(targets["physical_hit"]["at_risk"][negative])) == 12


def test_factorized_model_uses_predicted_not_realized_mediators() -> None:
    train = _dataset("train")
    development = _dataset("development")
    state = fit_temporal_mediator_models(
        train,
        history_hidden_width=4,
        object_hidden_width=4,
        latent_width=8,
        offset_width=3,
        epochs=2,
        batch_size=512,
        learning_rate=0.003,
        weight_decay=0.0,
        gradient_clip_norm=5.0,
        auxiliary_action_end_weight=0.25,
        auxiliary_control_dead_end_weight=0.25,
        seed=20260890,
        threads=2,
        expected_torch_version=torch.__version__,
    )
    surface = temporal_mediator_predictions(
        state,
        development,
        model_name="factorized_centered",
        batch_size=512,
    )
    result = evaluate_temporal_mediator_models(
        state,
        development,
        batch_size=512,
        bootstrap_samples=20,
        bootstrap_seed=20260891,
        randomization_samples=20,
        randomization_seed=20260892,
        calibration_bins=5,
        minimum_favorable_episodes=1,
        maximum_randomization_p=1.0,
        maximum_calibration_in_the_large_absolute=1.0,
        maximum_expected_calibration_error=1.0,
        maximum_saturated_fraction=1.0,
    )

    assert surface["physical_hit_logits"].shape == (development.rows, 12)
    assert np.all(
        (surface["marginal_hit_probability"] >= 0.0)
        & (surface["marginal_hit_probability"] <= 1.0)
    )
    assert state["mediator_use"] == "predicted-probabilities-only-no-realized-future-input"
    assert result["summary"]["realized_future_mediators_are_inputs"] is False
    assert result["summary"]["auxiliary_accuracy_is_not_a_gate"] is True
    assert result["summary"]["counterfactual_successors"] is False
    assert result["summary"]["online_policy_admitted"] is False
