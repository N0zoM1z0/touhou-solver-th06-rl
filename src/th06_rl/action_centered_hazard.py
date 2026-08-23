"""Bounded state/action decomposition for randomized h12 HIT intentions.

Only the factual assigned action receives a label.  Other shield-admissible
actions are evaluated at the same captured root solely to impose the exact
mean-zero action-logit decomposition; no alternate successor is constructed.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from .actions import ACTION_NAMES
from .action_intention_diagnostics import (
    DIAGNOSTIC_DATASET_SCHEMA,
    ActionIntentionDiagnosticDataset,
)
from .factual_probe_boundary_diagnostics import (
    _calibration_summary,
    _stratum_result,
)
from .factual_probe_diagnostics import STATE_ONLY_FEATURE_INDICES
from .factual_probes import (
    PROBE_FEATURE_NAMES,
    PROBE_FEATURE_SCHEMA,
    _binary_metrics,
    _episode_bootstrap_brier_delta,
)


FIT_SCHEMA = "th06-rl-l2o-bounded-action-centered-hazard-fit-v1"
EVALUATION_SCHEMA = "th06-rl-l2o-bounded-action-centered-hazard-evaluation-v1"
MODEL_KIND = "paired-bounded-state-action-hazard"
MODEL_NAMES = ("centered", "uncentered", "state_only")
TARGET = "physical-hit-during-randomized-h12-intention-before-next-assignment"
_ACTION_INDEX = {name: index for index, name in enumerate(ACTION_NAMES)}


def _branch(input_width: int, hidden_width: int) -> nn.Module:
    if hidden_width == 0:
        return nn.Linear(input_width, 1)
    return nn.Sequential(
        nn.Linear(input_width, hidden_width),
        nn.ReLU(),
        nn.Linear(hidden_width, 1),
    )


class BoundedActionHazard(nn.Module):
    """Compute ``v(s)`` plus an optional assigned-action logit component."""

    def __init__(self, *, hidden_width: int) -> None:
        super().__init__()
        if hidden_width < 0:
            raise ValueError("action-centered hidden width cannot be negative")
        self.hidden_width = hidden_width
        self.state_branch = _branch(len(STATE_ONLY_FEATURE_INDICES), hidden_width)
        self.action_branch = _branch(len(PROBE_FEATURE_NAMES), hidden_width)

    def forward(
        self,
        state: torch.Tensor,
        alternatives: torch.Tensor,
        admissible: torch.Tensor,
        assigned: torch.Tensor,
        *,
        model_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state_logit = self.state_branch(state)[:, 0]
        if model_name == "state_only":
            zero = torch.zeros_like(admissible, dtype=state_logit.dtype)
            return state_logit, zero, zero
        if model_name not in {"centered", "uncentered"}:
            raise ValueError(f"unknown bounded action model: {model_name}")
        rows, actions, width = alternatives.shape
        if width != len(PROBE_FEATURE_NAMES):
            raise ValueError("action-centered feature width changed")
        action_logits = self.action_branch(
            alternatives.reshape(rows * actions, width)
        ).reshape(rows, actions)
        selected = action_logits.gather(1, assigned[:, None])[:, 0]
        counts = admissible.sum(dim=1).clamp_min(1).to(action_logits.dtype)
        means = (
            action_logits.masked_fill(~admissible, 0.0).sum(dim=1) / counts
        )
        deviations = action_logits - means[:, None]
        action_component = (
            deviations.gather(1, assigned[:, None])[:, 0]
            if model_name == "centered"
            else selected
        )
        return state_logit + action_component, action_logits, deviations


def _validate_dataset(dataset: ActionIntentionDiagnosticDataset) -> np.ndarray:
    if (
        dataset.schema != DIAGNOSTIC_DATASET_SCHEMA
        or dataset.exposure_roots != 12
        or dataset.alternative_features is None
        or dataset.features.shape != (dataset.rows, len(PROBE_FEATURE_NAMES))
        or dataset.admissible_masks.shape != (dataset.rows, len(ACTION_NAMES))
        or dataset.alternative_features.shape != (
            dataset.rows,
            len(ACTION_NAMES),
            len(PROBE_FEATURE_NAMES),
        )
    ):
        raise ValueError("bounded action-centered dataset identity changed")
    assigned = np.asarray(
        [_ACTION_INDEX[action] for action in dataset.intended_actions],
        dtype=np.int64,
    )
    row = np.arange(dataset.rows)
    if (
        np.any(np.sum(dataset.admissible_masks, axis=1) <= 0)
        or not np.all(dataset.admissible_masks[row, assigned])
        or not np.array_equal(
            dataset.alternative_features[row, assigned], dataset.features
        )
        or not np.all(np.isfinite(dataset.features))
    ):
        raise ValueError("assigned action is not reproduced by current-root surface")
    state = dataset.features[:, STATE_ONLY_FEATURE_INDICES]
    alternatives = dataset.alternative_features
    for index in STATE_ONLY_FEATURE_INDICES:
        observed = alternatives[:, :, index]
        expected = dataset.features[:, index, None]
        if not np.all(observed[dataset.admissible_masks] == np.broadcast_to(
            expected, observed.shape
        )[dataset.admissible_masks]):
            raise ValueError("state danger fields vary across candidate actions")
    return assigned


def _normalization(dataset: ActionIntentionDiagnosticDataset) -> dict[str, object]:
    assert dataset.alternative_features is not None
    state = dataset.features[:, STATE_ONLY_FEATURE_INDICES]
    actions = dataset.alternative_features[dataset.admissible_masks]
    state_mean = np.mean(state, axis=0)
    state_scale = np.std(state, axis=0)
    action_mean = np.mean(actions, axis=0)
    action_scale = np.std(actions, axis=0)
    state_scale = np.where(state_scale < 1e-9, 1.0, state_scale)
    action_scale = np.where(action_scale < 1e-9, 1.0, action_scale)
    return {
        "source": "train-only-current-root-admissible-actions",
        "state_mean": state_mean.tolist(),
        "state_scale": state_scale.tolist(),
        "action_mean": action_mean.tolist(),
        "action_scale": action_scale.tolist(),
    }


def _normalized_tensors(
    dataset: ActionIntentionDiagnosticDataset,
    normalization: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assigned = _validate_dataset(dataset)
    assert dataset.alternative_features is not None
    state_mean = np.asarray(normalization["state_mean"], dtype=np.float64)
    state_scale = np.asarray(normalization["state_scale"], dtype=np.float64)
    action_mean = np.asarray(normalization["action_mean"], dtype=np.float64)
    action_scale = np.asarray(normalization["action_scale"], dtype=np.float64)
    if (
        state_mean.shape != (len(STATE_ONLY_FEATURE_INDICES),)
        or state_scale.shape != state_mean.shape
        or action_mean.shape != (len(PROBE_FEATURE_NAMES),)
        or action_scale.shape != action_mean.shape
        or np.any(state_scale <= 0.0)
        or np.any(action_scale <= 0.0)
        or not all(np.all(np.isfinite(row)) for row in (
            state_mean, state_scale, action_mean, action_scale
        ))
    ):
        raise ValueError("bounded action-centered normalization changed")
    state = (
        dataset.features[:, STATE_ONLY_FEATURE_INDICES] - state_mean
    ) / state_scale
    alternatives = np.where(
        dataset.admissible_masks[:, :, None],
        (dataset.alternative_features - action_mean) / action_scale,
        0.0,
    )
    return (
        torch.from_numpy(state.astype(np.float32)),
        torch.from_numpy(alternatives.astype(np.float32)),
        torch.from_numpy(dataset.admissible_masks),
        torch.from_numpy(assigned),
    )


def _serialized_model(model: nn.Module) -> dict[str, object]:
    return {
        name: {
            "shape": list(value.shape),
            "values": value.detach().cpu().tolist(),
        }
        for name, value in model.state_dict().items()
    }


def _load_model(state: dict[str, object], model_name: str) -> BoundedActionHazard:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"unknown bounded action model: {model_name}")
    model = BoundedActionHazard(
        hidden_width=int(state["architecture"]["hidden_width"])
    )
    expected = model.state_dict()
    unresolved = state["models"][model_name]
    if set(unresolved) != set(expected):
        raise ValueError("bounded action model parameter names changed")
    resolved = {}
    for name, template in expected.items():
        row = unresolved[name]
        value = torch.as_tensor(row["values"], dtype=torch.float32)
        if list(value.shape) != row.get("shape") or value.shape != template.shape:
            raise ValueError("bounded action model parameter shape changed")
        resolved[name] = value
    model.load_state_dict(resolved, strict=True)
    model.eval()
    return model


def _surface(
    state: dict[str, object],
    dataset: ActionIntentionDiagnosticDataset,
    *,
    model_name: str,
    batch_size: int,
) -> dict[str, np.ndarray]:
    if (
        state.get("schema") != FIT_SCHEMA
        or state.get("torch_version") != torch.__version__
        or batch_size <= 0
    ):
        raise ValueError("bounded action fit identity changed")
    scalar, alternatives, masks, assigned = _normalized_tensors(
        dataset, state["normalization"]
    )
    model = _load_model(state, model_name)
    logits = []
    action_logits = []
    deviations = []
    with torch.inference_mode():
        for start in range(0, dataset.rows, batch_size):
            stop = min(start + batch_size, dataset.rows)
            result = model(
                scalar[start:stop],
                alternatives[start:stop],
                masks[start:stop],
                assigned[start:stop],
                model_name=model_name,
            )
            logits.append(result[0].cpu().numpy())
            action_logits.append(result[1].cpu().numpy())
            deviations.append(result[2].cpu().numpy())
    resolved_logits = np.concatenate(logits).astype(np.float64)
    resolved_actions = np.concatenate(action_logits).astype(np.float64)
    resolved_deviations = np.concatenate(deviations).astype(np.float64)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(resolved_logits, -80.0, 80.0)))
    if not np.all(np.isfinite(probabilities)) or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("bounded action sigmoid produced an invalid probability")
    return {
        "probabilities": probabilities,
        "logits": resolved_logits,
        "action_logits": resolved_actions,
        "action_deviations": resolved_deviations,
    }


def bounded_action_hazard_predictions(
    state: dict[str, object],
    dataset: ActionIntentionDiagnosticDataset,
    *,
    model_name: str,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return intrinsic sigmoid probabilities and probability-surface facts."""
    old_threads = torch.get_num_threads()
    torch.set_num_threads(int(state["fit"]["threads"]))
    try:
        surface = _surface(
            state, dataset, model_name=model_name, batch_size=batch_size
        )
    finally:
        torch.set_num_threads(old_threads)
    probabilities = surface["probabilities"]
    logits = surface["logits"]
    saturated = (probabilities <= 1e-7) | (probabilities >= 1.0 - 1e-7)
    return probabilities, {
        "intrinsically_bounded": True,
        "minimum_probability": float(np.min(probabilities)),
        "maximum_probability": float(np.max(probabilities)),
        "minimum_logit": float(np.min(logits)),
        "maximum_logit": float(np.max(logits)),
        "saturated_rows": int(np.sum(saturated)),
        "saturated_fraction": float(np.mean(saturated)),
    }


def fit_bounded_action_hazard_models(
    dataset: ActionIntentionDiagnosticDataset,
    *,
    hidden_width: int,
    loss_name: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
    seed: int,
    threads: int,
    expected_torch_version: str,
) -> dict[str, object]:
    """Fit centered, uncentered, and state-only variants with shared controls."""
    assigned = _validate_dataset(dataset)
    if (
        torch.__version__ != expected_torch_version
        or hidden_width < 0
        or loss_name not in {"bernoulli-log", "brier"}
        or epochs <= 0
        or batch_size <= 0
        or not 0.0 < learning_rate <= 1.0
        or weight_decay < 0.0
        or gradient_clip_norm <= 0.0
        or threads <= 0
    ):
        raise ValueError("bounded action-centered fit settings are invalid")
    positives = int(np.sum(dataset.labels))
    if not positives or positives == dataset.rows:
        raise ValueError("bounded action target requires both classes")
    normalization = _normalization(dataset)
    scalar, alternatives, masks, assigned_tensor = _normalized_tensors(
        dataset, normalization
    )
    if not np.array_equal(assigned, assigned_tensor.numpy()):
        raise ValueError("bounded action assignment indexing changed")
    labels = torch.from_numpy(dataset.labels.astype(np.float32))
    prevalence = positives / dataset.rows

    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    initial = BoundedActionHazard(hidden_width=hidden_width)
    state_output = (
        initial.state_branch
        if isinstance(initial.state_branch, nn.Linear)
        else initial.state_branch[-1]
    )
    action_output = (
        initial.action_branch
        if isinstance(initial.action_branch, nn.Linear)
        else initial.action_branch[-1]
    )
    with torch.no_grad():
        state_output.bias.fill_(math.log(prevalence / (1.0 - prevalence)))
        action_output.bias.zero_()
    initial_state = copy.deepcopy(initial.state_dict())
    serialized = {}
    traces = {}
    try:
        for model_name in MODEL_NAMES:
            model = BoundedActionHazard(hidden_width=hidden_width)
            model.load_state_dict(initial_state, strict=True)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=weight_decay,
            )
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed + 1)
            epoch_losses = []
            for _epoch in range(epochs):
                permutation = torch.randperm(dataset.rows, generator=generator)
                loss_sum = 0.0
                for start in range(0, dataset.rows, batch_size):
                    indices = permutation[start:start + batch_size]
                    logits, _actions, _deviations = model(
                        scalar[indices],
                        alternatives[indices],
                        masks[indices],
                        assigned_tensor[indices],
                        model_name=model_name,
                    )
                    if loss_name == "bernoulli-log":
                        loss = nn.functional.binary_cross_entropy_with_logits(
                            logits, labels[indices]
                        )
                    else:
                        loss = torch.mean(
                            (torch.sigmoid(logits) - labels[indices]) ** 2
                        )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), gradient_clip_norm
                    )
                    if not torch.isfinite(loss) or not torch.isfinite(gradient_norm):
                        raise ValueError("bounded action optimization became non-finite")
                    optimizer.step()
                    loss_sum += float(loss.detach()) * len(indices)
                epoch_losses.append(loss_sum / dataset.rows)
            serialized[model_name] = _serialized_model(model)
            traces[model_name] = {
                "epoch_proper_score": epoch_losses,
                "final_epoch_proper_score": epoch_losses[-1],
            }
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic)

    state: dict[str, object] = {
        "schema": FIT_SCHEMA,
        "model": MODEL_KIND,
        "feature_schema": PROBE_FEATURE_SCHEMA,
        "feature_names": list(PROBE_FEATURE_NAMES),
        "state_feature_indices": list(STATE_ONLY_FEATURE_INDICES),
        "action_names": list(ACTION_NAMES),
        "target": TARGET,
        "exposure_roots": 12,
        "architecture": {
            "hidden_width": hidden_width,
            "activation": "relu" if hidden_width else "linear",
            "state_logit": "v(s)",
            "centered_logit": "v(s)+u(s,a)-mean-admissible-u(s,a')",
            "uncentered_logit": "v(s)+u(s,a)",
            "output_link": "sigmoid",
            "parameter_count_per_model": sum(
                value.numel() for value in initial.parameters()
            ),
        },
        "normalization": normalization,
        "training_proper_score": (
            "mean-unweighted-bernoulli-log-score-with-logits"
            if loss_name == "bernoulli-log"
            else "mean-unweighted-sigmoid-brier"
        ),
        "torch_version": torch.__version__,
        "fit": {
            "loss_name": loss_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "adamw",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "gradient_clip_norm": gradient_clip_norm,
            "seed": seed,
            "threads": threads,
            "dtype": "float32",
            "shared_initialization": True,
            "shared_minibatch_order": True,
            "validation_early_stopping": False,
        },
        "models": serialized,
        "train": {
            "episode_ids": list(dataset.episode_ids),
            "rows": dataset.rows,
            "positives": positives,
            "negatives": dataset.rows - positives,
            "prevalence": prevalence,
            "optimization": traces,
        },
    }
    predictions = {}
    bounds = {}
    for model_name in MODEL_NAMES:
        predictions[model_name], bounds[model_name] = (
            bounded_action_hazard_predictions(
                state,
                dataset,
                model_name=model_name,
                batch_size=batch_size,
            )
        )
    state["train"]["metrics"] = {
        **{
            name: _binary_metrics(predictions[name], dataset.labels)
            for name in MODEL_NAMES
        },
        "constant_prevalence": _binary_metrics(
            np.full(dataset.rows, prevalence, dtype=np.float64), dataset.labels
        ),
    }
    state["train"]["probability_surfaces"] = bounds
    return state


def _all_action_probabilities(
    state: dict[str, object],
    dataset: ActionIntentionDiagnosticDataset,
    *,
    model_name: str,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    surface = _surface(state, dataset, model_name=model_name, batch_size=batch_size)
    masks = dataset.admissible_masks
    state_logits = surface["logits"]
    assigned = _validate_dataset(dataset)
    chosen_action_logits = surface["action_logits"][np.arange(dataset.rows), assigned]
    inferred_state = (
        state_logits - surface["action_deviations"][np.arange(dataset.rows), assigned]
        if model_name == "centered"
        else state_logits - chosen_action_logits
    )
    components = (
        surface["action_deviations"]
        if model_name == "centered"
        else surface["action_logits"]
    )
    logits = inferred_state[:, None] + components
    probabilities = np.full(masks.shape, np.nan, dtype=np.float64)
    probabilities[masks] = 1.0 / (
        1.0 + np.exp(-np.clip(logits[masks], -80.0, 80.0))
    )
    mean_error = 0.0
    if model_name == "centered":
        centered_mean = np.sum(
            np.where(masks, surface["action_deviations"], 0.0), axis=1
        ) / np.sum(masks, axis=1)
        mean_error = float(np.max(np.abs(centered_mean)))
    return probabilities, mean_error


def _assignment_randomization(
    candidate: np.ndarray,
    state: np.ndarray,
    dataset: ActionIntentionDiagnosticDataset,
    *,
    samples: int,
    seed: int,
) -> dict[str, object]:
    if samples <= 0:
        raise ValueError("bounded action randomization samples must be positive")
    assigned = _validate_dataset(dataset)
    row = np.arange(dataset.rows)
    actual = candidate[row, assigned]
    if not np.all(np.isfinite(actual)):
        raise ValueError("bounded action assigned surface is non-finite")
    counts = np.sum(dataset.admissible_masks, axis=1).astype(np.int64)
    options = np.full(dataset.admissible_masks.shape, -1, dtype=np.int16)
    for index, mask in enumerate(dataset.admissible_masks):
        selected = np.flatnonzero(mask)
        options[index, : selected.size] = selected
    labels = dataset.labels.astype(np.float64)
    state_loss = (state - labels) ** 2
    observed_delta = (actual - labels) ** 2 - state_loss
    random = np.random.default_rng(seed)
    null_all = np.empty(samples, dtype=np.float64)
    null_episode = np.empty((samples, len(dataset.episode_ids)), dtype=np.float64)
    chunk = 128
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        positions = np.floor(
            random.random((stop - start, dataset.rows)) * counts[None, :]
        ).astype(np.int64)
        choices = options[row[None, :], positions]
        predicted = candidate[row[None, :], choices]
        delta = (predicted - labels[None, :]) ** 2 - state_loss[None, :]
        null_all[start:stop] = np.mean(delta, axis=1)
        for episode in range(len(dataset.episode_ids)):
            members = dataset.episode_indices == episode
            null_episode[start:stop, episode] = np.mean(delta[:, members], axis=1)

    def result(observed: float, null: np.ndarray) -> dict[str, object]:
        return {
            "observed_candidate_minus_state_brier": observed,
            "null_mean": float(np.mean(null)),
            "null_lower_95": float(np.quantile(null, 0.025)),
            "null_median": float(np.quantile(null, 0.5)),
            "null_upper_95": float(np.quantile(null, 0.975)),
            "lower_tail_randomization_p": float(
                (1 + np.sum(null <= observed)) / (samples + 1)
            ),
        }

    return {
        "samples": samples,
        "seed": seed,
        "assignment": "uniform-over-recorded-current-root-admissible-set",
        "current_root_features_only": True,
        "counterfactual_successors": False,
        "all_rows": result(float(np.mean(observed_delta)), null_all),
        "per_episode": [
            {
                "episode_id": episode_id,
                **result(
                    float(np.mean(observed_delta[dataset.episode_indices == episode])),
                    null_episode[:, episode],
                ),
            }
            for episode, episode_id in enumerate(dataset.episode_ids)
        ],
    }


def evaluate_bounded_action_hazard_models(
    state: dict[str, object],
    dataset: ActionIntentionDiagnosticDataset,
    *,
    batch_size: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    randomization_samples: int,
    randomization_seed: int,
    calibration_bins: int,
    minimum_favorable_episodes: int,
    maximum_randomization_p: float,
    maximum_calibration_in_the_large_absolute: float,
    maximum_expected_calibration_error: float,
    maximum_saturated_fraction: float,
) -> dict[str, object]:
    """Evaluate one finite-family candidate on the reused development split."""
    if (
        state.get("target") != TARGET
        or state.get("exposure_roots") != dataset.exposure_roots
        or calibration_bins <= 1
        or minimum_favorable_episodes <= 0
        or not 0.0 <= maximum_randomization_p <= 1.0
    ):
        raise ValueError("bounded action-centered evaluation settings changed")
    predictions = {}
    surfaces = {}
    for model_name in MODEL_NAMES:
        predictions[model_name], surfaces[model_name] = (
            bounded_action_hazard_predictions(
                state, dataset, model_name=model_name, batch_size=batch_size
            )
        )
    centered = predictions["centered"]
    uncentered = predictions["uncentered"]
    state_only = predictions["state_only"]
    constant = np.full(
        dataset.rows, float(state["train"]["prevalence"]), dtype=np.float64
    )
    all_rows = np.ones(dataset.rows, dtype=np.bool_)
    overall = _stratum_result(
        all_rows,
        full=centered,
        state_only=state_only,
        labels=dataset.labels,
        episode_indices=dataset.episode_indices,
        episode_ids=dataset.episode_ids,
        calibration_bins=calibration_bins,
    )
    bootstraps = {
        "centered_minus_state_only_brier": _episode_bootstrap_brier_delta(
            centered,
            state_only,
            dataset.labels,
            dataset.episode_indices,
            episode_count=len(dataset.episode_ids),
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        ),
        "centered_minus_uncentered_brier": _episode_bootstrap_brier_delta(
            centered,
            uncentered,
            dataset.labels,
            dataset.episode_indices,
            episode_count=len(dataset.episode_ids),
            samples=bootstrap_samples,
            seed=bootstrap_seed + 1,
        ),
        "centered_minus_constant_brier": _episode_bootstrap_brier_delta(
            centered,
            constant,
            dataset.labels,
            dataset.episode_indices,
            episode_count=len(dataset.episode_ids),
            samples=bootstrap_samples,
            seed=bootstrap_seed + 2,
        ),
    }
    action_surfaces = {}
    centering_errors = {}
    randomization = {}
    for offset, model_name in enumerate(("centered", "uncentered")):
        action_surfaces[model_name], centering_errors[model_name] = (
            _all_action_probabilities(
                state,
                dataset,
                model_name=model_name,
                batch_size=batch_size,
            )
        )
        randomization[model_name] = _assignment_randomization(
            action_surfaces[model_name],
            state_only,
            dataset,
            samples=randomization_samples,
            seed=randomization_seed + offset,
        )
    calibration = {
        name: _calibration_summary(value, dataset.labels, bins=calibration_bins)
        for name, value in predictions.items()
    }
    action_ended = (
        (dataset.first_nonintended_execution_offsets >= 0)
        & (dataset.first_nonintended_execution_offsets < dataset.observed_lengths)
    )
    gates = {
        "centered_point_improves_state_only": (
            float(bootstraps["centered_minus_state_only_brier"]["point"]) < 0.0
        ),
        "centered_episode_directions": (
            int(overall["episodes_favoring_full"]) >= minimum_favorable_episodes
        ),
        "centered_assignment_alignment": (
            float(randomization["centered"]["all_rows"][
                "lower_tail_randomization_p"
            ]) <= maximum_randomization_p
        ),
        "centered_calibration": (
            abs(float(calibration["centered"]["calibration_in_the_large"]))
            <= maximum_calibration_in_the_large_absolute
            and float(calibration["centered"]["expected_calibration_error"])
            <= maximum_expected_calibration_error
        ),
        "intrinsic_probability_surface": (
            bool(surfaces["centered"]["intrinsically_bounded"])
            and float(surfaces["centered"]["saturated_fraction"])
            <= maximum_saturated_fraction
            and centering_errors["centered"] <= 1e-5
        ),
    }
    return {
        "schema": EVALUATION_SCHEMA,
        "model": MODEL_KIND,
        "target": TARGET,
        "inventory": list(dataset.inventory),
        "metrics": {
            **{
                name: _binary_metrics(value, dataset.labels)
                for name, value in predictions.items()
            },
            "constant_train_prevalence": _binary_metrics(constant, dataset.labels),
        },
        "calibration": calibration,
        "probability_surfaces": surfaces,
        "maximum_admissible_mean_action_deviation": centering_errors,
        "bootstrap": bootstraps,
        "overall_centered_ablation": overall,
        "assignment_randomization": randomization,
        "lifecycle": {
            "action_ended_before_outcome": _stratum_result(
                action_ended,
                full=centered,
                state_only=state_only,
                labels=dataset.labels,
                episode_indices=dataset.episode_indices,
                episode_ids=dataset.episode_ids,
                calibration_bins=calibration_bins,
            ),
            "action_retained_through_outcome": _stratum_result(
                ~action_ended,
                full=centered,
                state_only=state_only,
                labels=dataset.labels,
                episode_indices=dataset.episode_indices,
                episode_ids=dataset.episode_ids,
                calibration_bins=calibration_bins,
            ),
        },
        "gates": gates,
        "summary": {
            "development_selected": all(gates.values()),
            "reused_unblinded_development_episodes": True,
            "independent_confirmation": False,
            "factual_chosen_action_labels_only": True,
            "counterfactual_successors": False,
            "online_policy_admitted": False,
            "value_learning_admitted": False,
        },
    }
