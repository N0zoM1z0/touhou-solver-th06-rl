"""Bounded temporal state/action hazards for randomized h12 intentions."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from .actions import ACTION_NAMES
from .action_centered_hazard import (
    TARGET,
    _assignment_randomization,
    _serialized_model,
    _validate_dataset,
)
from .action_intention_history import (
    HISTORY_DATASET_SCHEMA,
    HistoryActionIntentionDataset,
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


FIT_SCHEMA = "th06-rl-l2p-fixed-history-centered-hazard-fit-v1"
EVALUATION_SCHEMA = "th06-rl-l2p-fixed-history-centered-hazard-evaluation-v1"
MODEL_KIND = "paired-bounded-temporal-state-action-hazard"
MODEL_NAMES = (
    "history_centered",
    "history_uncentered",
    "history_state_only",
    "current_centered",
    "current_state_only",
)


class TemporalActionHazard(nn.Module):
    def __init__(
        self,
        *,
        history_length: int,
        hidden_width: int,
        encoder_kind: str,
    ) -> None:
        super().__init__()
        if history_length <= 0 or hidden_width <= 0:
            raise ValueError("temporal hazard widths must be positive")
        if encoder_kind == "flat":
            self.history_encoder: nn.Module = nn.Sequential(
                nn.Flatten(),
                nn.Linear(history_length * len(PROBE_FEATURE_NAMES), hidden_width),
                nn.ReLU(),
            )
        elif encoder_kind == "gru":
            self.history_encoder = nn.GRU(
                len(PROBE_FEATURE_NAMES), hidden_width, batch_first=True
            )
        else:
            raise ValueError(f"unknown history encoder: {encoder_kind}")
        self.encoder_kind = encoder_kind
        self.state_branch = nn.Sequential(
            nn.Linear(hidden_width + len(STATE_ONLY_FEATURE_INDICES), hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, 1),
        )
        self.action_branch = nn.Sequential(
            nn.Linear(hidden_width + len(PROBE_FEATURE_NAMES), hidden_width),
            nn.ReLU(),
            nn.Linear(hidden_width, 1),
        )

    def encode(self, history: torch.Tensor) -> torch.Tensor:
        if self.encoder_kind == "flat":
            return self.history_encoder(history)
        _output, hidden = self.history_encoder(history)
        return hidden[-1]

    def forward(
        self,
        history: torch.Tensor,
        state: torch.Tensor,
        alternatives: torch.Tensor,
        admissible: torch.Tensor,
        assigned: torch.Tensor,
        *,
        model_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if model_name not in MODEL_NAMES:
            raise ValueError(f"unknown temporal action model: {model_name}")
        if model_name.startswith("history_"):
            context = self.encode(history)
        else:
            context = torch.zeros(
                (history.shape[0], self.state_branch[0].in_features - state.shape[1]),
                dtype=state.dtype,
                device=state.device,
            )
        state_logit = self.state_branch(torch.cat((context, state), dim=1))[:, 0]
        if model_name.endswith("state_only"):
            zero = torch.zeros_like(admissible, dtype=state_logit.dtype)
            return state_logit, zero, zero
        rows, actions, width = alternatives.shape
        expanded = context[:, None, :].expand(-1, actions, -1)
        action_logits = self.action_branch(torch.cat(
            (expanded, alternatives), dim=2
        ).reshape(rows * actions, -1)).reshape(rows, actions)
        selected = action_logits.gather(1, assigned[:, None])[:, 0]
        counts = admissible.sum(dim=1).clamp_min(1).to(action_logits.dtype)
        means = action_logits.masked_fill(~admissible, 0.0).sum(dim=1) / counts
        deviations = action_logits - means[:, None]
        component = (
            deviations.gather(1, assigned[:, None])[:, 0]
            if model_name in {"history_centered", "current_centered"}
            else selected
        )
        return state_logit + component, action_logits, deviations


def _validate_history(dataset: HistoryActionIntentionDataset) -> np.ndarray:
    assigned = _validate_dataset(dataset.source)
    if (
        dataset.schema != HISTORY_DATASET_SCHEMA
        or dataset.history_length <= 0
        or dataset.history_features.shape != (
            dataset.rows,
            dataset.history_length,
            len(PROBE_FEATURE_NAMES),
        )
        or dataset.source_row_indices.shape != (dataset.rows,)
        or dataset.history_elapsed_game_frames.shape != (dataset.rows,)
        or np.any(dataset.history_elapsed_game_frames != dataset.history_length)
        or not np.all(np.isfinite(dataset.history_features))
    ):
        raise ValueError("fixed intention history identity changed")
    return assigned


def _normalization(dataset: HistoryActionIntentionDataset) -> dict[str, object]:
    source = dataset.source
    assert source.alternative_features is not None
    histories = dataset.history_features.reshape(-1, len(PROBE_FEATURE_NAMES))
    states = source.features[:, STATE_ONLY_FEATURE_INDICES]
    actions = source.alternative_features[source.admissible_masks]

    def values(matrix: np.ndarray) -> tuple[list[float], list[float]]:
        mean = np.mean(matrix, axis=0)
        scale = np.std(matrix, axis=0)
        scale = np.where(scale < 1e-9, 1.0, scale)
        return mean.tolist(), scale.tolist()

    history_mean, history_scale = values(histories)
    state_mean, state_scale = values(states)
    action_mean, action_scale = values(actions)
    return {
        "source": "train-only-past-roots-and-current-admissible-actions",
        "history_mean": history_mean,
        "history_scale": history_scale,
        "state_mean": state_mean,
        "state_scale": state_scale,
        "action_mean": action_mean,
        "action_scale": action_scale,
    }


def _tensors(
    dataset: HistoryActionIntentionDataset,
    normalization: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assigned = _validate_history(dataset)
    source = dataset.source
    assert source.alternative_features is not None
    history_mean = np.asarray(normalization["history_mean"], dtype=np.float64)
    history_scale = np.asarray(normalization["history_scale"], dtype=np.float64)
    state_mean = np.asarray(normalization["state_mean"], dtype=np.float64)
    state_scale = np.asarray(normalization["state_scale"], dtype=np.float64)
    action_mean = np.asarray(normalization["action_mean"], dtype=np.float64)
    action_scale = np.asarray(normalization["action_scale"], dtype=np.float64)
    if (
        history_mean.shape != (len(PROBE_FEATURE_NAMES),)
        or history_scale.shape != history_mean.shape
        or state_mean.shape != (len(STATE_ONLY_FEATURE_INDICES),)
        or state_scale.shape != state_mean.shape
        or action_mean.shape != (len(PROBE_FEATURE_NAMES),)
        or action_scale.shape != action_mean.shape
        or any(np.any(row <= 0.0) for row in (
            history_scale, state_scale, action_scale
        ))
    ):
        raise ValueError("fixed intention history normalization changed")
    history = (dataset.history_features - history_mean) / history_scale
    state = (
        source.features[:, STATE_ONLY_FEATURE_INDICES] - state_mean
    ) / state_scale
    alternatives = np.where(
        source.admissible_masks[:, :, None],
        (source.alternative_features - action_mean) / action_scale,
        0.0,
    )
    return (
        torch.from_numpy(history.astype(np.float32)),
        torch.from_numpy(state.astype(np.float32)),
        torch.from_numpy(alternatives.astype(np.float32)),
        torch.from_numpy(source.admissible_masks),
        torch.from_numpy(assigned),
    )


def _model_kwargs(state: dict[str, object]) -> dict[str, object]:
    architecture = state["architecture"]
    return {
        "history_length": int(architecture["history_length"]),
        "hidden_width": int(architecture["hidden_width"]),
        "encoder_kind": str(architecture["encoder_kind"]),
    }


def _load_model(state: dict[str, object], model_name: str) -> TemporalActionHazard:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"unknown temporal action model: {model_name}")
    model = TemporalActionHazard(**_model_kwargs(state))
    expected = model.state_dict()
    unresolved = state["models"][model_name]
    if set(unresolved) != set(expected):
        raise ValueError("temporal action model parameter names changed")
    resolved = {}
    for name, template in expected.items():
        row = unresolved[name]
        value = torch.as_tensor(row["values"], dtype=torch.float32)
        if list(value.shape) != row.get("shape") or value.shape != template.shape:
            raise ValueError("temporal action parameter shape changed")
        resolved[name] = value
    model.load_state_dict(resolved, strict=True)
    model.eval()
    return model


def _surface(
    state: dict[str, object],
    dataset: HistoryActionIntentionDataset,
    *,
    model_name: str,
    batch_size: int,
) -> dict[str, np.ndarray]:
    if (
        state.get("schema") != FIT_SCHEMA
        or state.get("torch_version") != torch.__version__
        or batch_size <= 0
    ):
        raise ValueError("temporal action fit identity changed")
    history, scalar, alternatives, masks, assigned = _tensors(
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
                history[start:stop],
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
    return {
        "probabilities": 1.0 / (
            1.0 + np.exp(-np.clip(resolved_logits, -80.0, 80.0))
        ),
        "logits": resolved_logits,
        "action_logits": np.concatenate(action_logits).astype(np.float64),
        "action_deviations": np.concatenate(deviations).astype(np.float64),
    }


def temporal_action_hazard_predictions(
    state: dict[str, object],
    dataset: HistoryActionIntentionDataset,
    *,
    model_name: str,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, object]]:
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


def fit_temporal_action_hazard_models(
    dataset: HistoryActionIntentionDataset,
    *,
    encoder_kind: str,
    hidden_width: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
    seed: int,
    threads: int,
    expected_torch_version: str,
) -> dict[str, object]:
    _validate_history(dataset)
    if (
        torch.__version__ != expected_torch_version
        or encoder_kind not in {"flat", "gru"}
        or hidden_width <= 0
        or epochs <= 0
        or batch_size <= 0
        or not 0.0 < learning_rate <= 1.0
        or weight_decay < 0.0
        or gradient_clip_norm <= 0.0
        or threads <= 0
    ):
        raise ValueError("temporal action fit settings are invalid")
    labels_array = dataset.source.labels
    positives = int(np.sum(labels_array))
    if not positives or positives == dataset.rows:
        raise ValueError("temporal action target requires both classes")
    normalization = _normalization(dataset)
    history, scalar, alternatives, masks, assigned = _tensors(
        dataset, normalization
    )
    labels = torch.from_numpy(labels_array.astype(np.float32))
    prevalence = positives / dataset.rows
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    initial = TemporalActionHazard(
        history_length=dataset.history_length,
        hidden_width=hidden_width,
        encoder_kind=encoder_kind,
    )
    with torch.no_grad():
        initial.state_branch[-1].bias.fill_(
            math.log(prevalence / (1.0 - prevalence))
        )
        initial.action_branch[-1].bias.zero_()
    initial_state = copy.deepcopy(initial.state_dict())
    serialized = {}
    traces = {}
    try:
        for model_name in MODEL_NAMES:
            model = TemporalActionHazard(
                history_length=dataset.history_length,
                hidden_width=hidden_width,
                encoder_kind=encoder_kind,
            )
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
            losses = []
            for _epoch in range(epochs):
                permutation = torch.randperm(dataset.rows, generator=generator)
                loss_sum = 0.0
                for start in range(0, dataset.rows, batch_size):
                    indices = permutation[start:start + batch_size]
                    logits, _action_logits, _deviations = model(
                        history[indices],
                        scalar[indices],
                        alternatives[indices],
                        masks[indices],
                        assigned[indices],
                        model_name=model_name,
                    )
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        logits, labels[indices]
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), gradient_clip_norm
                    )
                    if not torch.isfinite(loss) or not torch.isfinite(gradient_norm):
                        raise ValueError("temporal action optimization became non-finite")
                    optimizer.step()
                    loss_sum += float(loss.detach()) * len(indices)
                losses.append(loss_sum / dataset.rows)
            serialized[model_name] = _serialized_model(model)
            traces[model_name] = {
                "epoch_bernoulli_log_score": losses,
                "final_epoch_bernoulli_log_score": losses[-1],
            }
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic)

    state: dict[str, object] = {
        "schema": FIT_SCHEMA,
        "model": MODEL_KIND,
        "dataset_schema": HISTORY_DATASET_SCHEMA,
        "feature_schema": PROBE_FEATURE_SCHEMA,
        "feature_names": list(PROBE_FEATURE_NAMES),
        "action_names": list(ACTION_NAMES),
        "target": TARGET,
        "exposure_roots": 12,
        "architecture": {
            "history_length": dataset.history_length,
            "encoder_kind": encoder_kind,
            "hidden_width": hidden_width,
            "activation": "relu",
            "temporal_order": "oldest-to-newest",
            "output_link": "sigmoid",
            "parameter_count_per_model": sum(
                value.numel() for value in initial.parameters()
            ),
        },
        "normalization": normalization,
        "training_proper_score": "mean-unweighted-bernoulli-log-score-with-logits",
        "torch_version": torch.__version__,
        "fit": {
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
            "source_rows": dataset.source_all_rows,
            "history_ready_rows": dataset.rows,
            "dropped_without_complete_history": dataset.source_all_rows - dataset.rows,
            "positives": positives,
            "negatives": dataset.rows - positives,
            "prevalence": prevalence,
            "optimization": traces,
        },
    }
    predictions = {}
    surfaces = {}
    for model_name in MODEL_NAMES:
        predictions[model_name], surfaces[model_name] = (
            temporal_action_hazard_predictions(
                state, dataset, model_name=model_name, batch_size=batch_size
            )
        )
    state["train"]["metrics"] = {
        **{
            name: _binary_metrics(value, labels_array)
            for name, value in predictions.items()
        },
        "constant_prevalence": _binary_metrics(
            np.full(dataset.rows, prevalence, dtype=np.float64), labels_array
        ),
    }
    state["train"]["probability_surfaces"] = surfaces
    return state


def _all_action_probabilities(
    state: dict[str, object],
    dataset: HistoryActionIntentionDataset,
    *,
    model_name: str,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    old_threads = torch.get_num_threads()
    torch.set_num_threads(int(state["fit"]["threads"]))
    try:
        surface = _surface(
            state, dataset, model_name=model_name, batch_size=batch_size
        )
    finally:
        torch.set_num_threads(old_threads)
    source = dataset.source
    assigned = _validate_history(dataset)
    row = np.arange(dataset.rows)
    selected_action = surface["action_logits"][row, assigned]
    if model_name in {"history_centered", "current_centered"}:
        component = surface["action_deviations"]
        state_logits = surface["logits"] - component[row, assigned]
    else:
        component = surface["action_logits"]
        state_logits = surface["logits"] - selected_action
    logits = state_logits[:, None] + component
    probabilities = np.full(source.admissible_masks.shape, np.nan, dtype=np.float64)
    probabilities[source.admissible_masks] = 1.0 / (
        1.0 + np.exp(-np.clip(logits[source.admissible_masks], -80.0, 80.0))
    )
    mean_error = 0.0
    if model_name in {"history_centered", "current_centered"}:
        mean = np.sum(np.where(
            source.admissible_masks, component, 0.0
        ), axis=1) / np.sum(source.admissible_masks, axis=1)
        mean_error = float(np.max(np.abs(mean)))
    return probabilities, mean_error


def _comparison(
    candidate: np.ndarray,
    baseline: np.ndarray,
    dataset: HistoryActionIntentionDataset,
    *,
    calibration_bins: int,
) -> dict[str, object]:
    return _stratum_result(
        np.ones(dataset.rows, dtype=np.bool_),
        full=candidate,
        state_only=baseline,
        labels=dataset.source.labels,
        episode_indices=dataset.source.episode_indices,
        episode_ids=dataset.episode_ids,
        calibration_bins=calibration_bins,
    )


def evaluate_temporal_action_hazard_models(
    state: dict[str, object],
    dataset: HistoryActionIntentionDataset,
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
    if state.get("target") != TARGET or state.get("dataset_schema") != dataset.schema:
        raise ValueError("temporal action evaluation identity changed")
    predictions = {}
    surfaces = {}
    for model_name in MODEL_NAMES:
        predictions[model_name], surfaces[model_name] = (
            temporal_action_hazard_predictions(
                state, dataset, model_name=model_name, batch_size=batch_size
            )
        )
    labels = dataset.source.labels
    history = predictions["history_centered"]
    history_state = predictions["history_state_only"]
    current = predictions["current_centered"]
    comparisons = {
        "temporal_gain": _comparison(
            history, current, dataset, calibration_bins=calibration_bins
        ),
        "history_action_gain": _comparison(
            history, history_state, dataset, calibration_bins=calibration_bins
        ),
        "current_action_gain": _comparison(
            current,
            predictions["current_state_only"],
            dataset,
            calibration_bins=calibration_bins,
        ),
    }
    bootstraps = {}
    for offset, (name, candidate, baseline) in enumerate((
        ("history_centered_minus_current_centered", history, current),
        ("history_centered_minus_history_state_only", history, history_state),
        (
            "history_centered_minus_history_uncentered",
            history,
            predictions["history_uncentered"],
        ),
    )):
        bootstraps[name] = _episode_bootstrap_brier_delta(
            candidate,
            baseline,
            labels,
            dataset.source.episode_indices,
            episode_count=len(dataset.episode_ids),
            samples=bootstrap_samples,
            seed=bootstrap_seed + offset,
        )
    action_surface, centering_error = _all_action_probabilities(
        state,
        dataset,
        model_name="history_centered",
        batch_size=batch_size,
    )
    randomization = _assignment_randomization(
        action_surface,
        history_state,
        dataset.source,
        samples=randomization_samples,
        seed=randomization_seed,
    )
    calibration = {
        name: _calibration_summary(value, labels, bins=calibration_bins)
        for name, value in predictions.items()
    }
    action_ended = (
        (dataset.source.first_nonintended_execution_offsets >= 0)
        & (
            dataset.source.first_nonintended_execution_offsets
            < dataset.source.observed_lengths
        )
    )
    gates = {
        "history_improves_same_rows_current_centered": (
            float(bootstraps[
                "history_centered_minus_current_centered"
            ]["point"]) < 0.0
            and int(comparisons["temporal_gain"]["episodes_favoring_full"])
            >= minimum_favorable_episodes
        ),
        "history_centered_improves_history_state_only": (
            float(bootstraps[
                "history_centered_minus_history_state_only"
            ]["point"]) < 0.0
            and int(comparisons["history_action_gain"]["episodes_favoring_full"])
            >= minimum_favorable_episodes
        ),
        "history_assignment_alignment": (
            float(randomization["all_rows"]["lower_tail_randomization_p"])
            <= maximum_randomization_p
        ),
        "history_calibration": (
            abs(float(calibration["history_centered"][
                "calibration_in_the_large"
            ])) <= maximum_calibration_in_the_large_absolute
            and float(calibration["history_centered"][
                "expected_calibration_error"
            ]) <= maximum_expected_calibration_error
        ),
        "intrinsic_probability_surface": (
            bool(surfaces["history_centered"]["intrinsically_bounded"])
            and float(surfaces["history_centered"]["saturated_fraction"])
            <= maximum_saturated_fraction
            and centering_error <= 1e-5
        ),
    }
    return {
        "schema": EVALUATION_SCHEMA,
        "model": MODEL_KIND,
        "target": TARGET,
        "inventory": list(dataset.inventory),
        "metrics": {
            name: _binary_metrics(value, labels)
            for name, value in predictions.items()
        },
        "calibration": calibration,
        "probability_surfaces": surfaces,
        "maximum_admissible_mean_action_deviation": centering_error,
        "comparisons": comparisons,
        "bootstrap": bootstraps,
        "assignment_randomization": randomization,
        "lifecycle": {
            "action_ended_before_outcome": _stratum_result(
                action_ended,
                full=history,
                state_only=history_state,
                labels=labels,
                episode_indices=dataset.source.episode_indices,
                episode_ids=dataset.episode_ids,
                calibration_bins=calibration_bins,
            ),
            "action_retained_through_outcome": _stratum_result(
                ~action_ended,
                full=history,
                state_only=history_state,
                labels=labels,
                episode_indices=dataset.source.episode_indices,
                episode_ids=dataset.episode_ids,
                calibration_bins=calibration_bins,
            ),
        },
        "gates": gates,
        "summary": {
            "development_selected": all(gates.values()),
            "reused_unblinded_development_episodes": True,
            "independent_confirmation": False,
            "past_factual_roots_only": True,
            "factual_chosen_action_labels_only": True,
            "counterfactual_successors": False,
            "online_policy_admitted": False,
            "value_learning_admitted": False,
        },
    }
