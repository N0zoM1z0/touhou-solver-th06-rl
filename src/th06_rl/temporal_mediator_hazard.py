"""Factual discrete-time mediator targets for randomized h12 intentions.

The deployable output is always marginal physical-HIT probability.  The
factorized model predicts action-end and control-dead-end hazards from causal
root inputs, then uses those *predictions* (never realized future lifecycle)
when predicting the HIT hazard.  Alternative actions receive no fabricated
successor or outcome.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from .actions import ACTION_NAMES
from .action_intention_objects import (
    OBJECT_HISTORY_DATASET_SCHEMA,
    ObjectHistoryActionIntentionDataset,
)
from .factual_primitive_dataset import TOKEN_FEATURE_NAMES
from .factual_probe_diagnostics import STATE_ONLY_FEATURE_INDICES
from .factual_probes import PROBE_FEATURE_NAMES, PROBE_FEATURE_SCHEMA


FIT_SCHEMA = "th06-rl-temporal-mediator-hazard-fit-v1"
EVALUATION_SCHEMA = "th06-rl-temporal-mediator-hazard-evaluation-v1"
MODEL_KIND = "bounded-causal-predicted-mediator-discrete-time-hazard"
MODEL_NAMES = (
    "factorized_centered",
    "marginal_primary",
    "factorized_state_only",
)
EVENT_NAMES = ("action_end", "control_dead_end", "physical_hit")
TARGET = "marginal-physical-hit-during-randomized-h12-intention"
_ACTION_INDEX = {name: index for index, name in enumerate(ACTION_NAMES)}


def _validate_dataset(dataset: ObjectHistoryActionIntentionDataset) -> np.ndarray:
    source = dataset.source.source
    alternatives = source.alternative_features
    assigned = np.asarray(
        [_ACTION_INDEX[action] for action in source.intended_actions],
        dtype=np.int64,
    )
    row = np.arange(dataset.rows)
    if (
        dataset.schema != OBJECT_HISTORY_DATASET_SCHEMA
        or source.exposure_roots != 12
        or dataset.history_length <= 0
        or dataset.token_cap <= 0
        or alternatives is None
        or dataset.source.history_features.shape
        != (dataset.rows, dataset.history_length, len(PROBE_FEATURE_NAMES))
        or source.features.shape != (dataset.rows, len(PROBE_FEATURE_NAMES))
        or alternatives.shape
        != (dataset.rows, len(ACTION_NAMES), len(PROBE_FEATURE_NAMES))
        or source.admissible_masks.shape != (dataset.rows, len(ACTION_NAMES))
        or dataset.primitive_tokens.shape
        != (dataset.rows, dataset.token_cap, len(TOKEN_FEATURE_NAMES))
        or dataset.primitive_masks.shape != (dataset.rows, dataset.token_cap)
        or np.any(np.sum(source.admissible_masks, axis=1) <= 0)
        or not np.all(source.admissible_masks[row, assigned])
        or not np.array_equal(alternatives[row, assigned], source.features)
        or not np.all(np.isfinite(dataset.source.history_features))
        or not np.all(np.isfinite(source.features))
        or not np.all(np.isfinite(dataset.primitive_tokens))
        or np.any(dataset.primitive_tokens[~dataset.primitive_masks] != 0.0)
    ):
        raise ValueError("temporal-mediator dataset identity changed")
    finite = np.all(np.isfinite(alternatives), axis=2)
    if not np.array_equal(finite, source.admissible_masks):
        raise ValueError("temporal-mediator alternative surface is malformed")
    return assigned


def _event_target(
    offsets: np.ndarray,
    observed_lengths: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.asarray(offsets, dtype=np.int64)
    observed = np.asarray(observed_lengths, dtype=np.int64)
    if (
        offsets.shape != observed.shape
        or horizon <= 0
        or np.any(observed <= 0)
        or np.any(observed > horizon)
        or np.any(offsets < -1)
        or np.any((offsets >= 0) & (offsets >= observed))
    ):
        raise ValueError("factual event offset is outside its observed window")
    time = np.arange(horizon, dtype=np.int64)[None, :]
    event = offsets[:, None] == time
    before_censor = time < observed[:, None]
    before_first_event = (offsets[:, None] < 0) | (time <= offsets[:, None])
    at_risk = before_censor & before_first_event
    if np.any(event & ~at_risk) or np.any(np.sum(event, axis=1) > 1):
        raise ValueError("factual event target violates first-event semantics")
    return event, at_risk


def temporal_event_targets(
    dataset: ObjectHistoryActionIntentionDataset,
) -> dict[str, dict[str, np.ndarray]]:
    """Return right-censored first-event labels without creating transitions."""
    _validate_dataset(dataset)
    source = dataset.source.source
    horizon = source.exposure_roots
    if (
        source.hit_offsets.shape != (dataset.rows,)
        or source.first_control_dead_end_offsets.shape != (dataset.rows,)
        or source.first_nonintended_execution_offsets.shape != (dataset.rows,)
        or source.observed_lengths.shape != (dataset.rows,)
        or not np.array_equal(source.labels, source.hit_offsets >= 0)
        or np.any(
            source.labels
            & (source.observed_lengths != source.hit_offsets.astype(np.int64) + 1)
        )
        or np.any((~source.labels) & (source.observed_lengths != horizon))
    ):
        raise ValueError("h12 HIT/censoring identity changed")
    offsets = {
        "action_end": source.first_nonintended_execution_offsets,
        "control_dead_end": source.first_control_dead_end_offsets,
        "physical_hit": source.hit_offsets,
    }
    result: dict[str, dict[str, np.ndarray]] = {}
    for name, values in offsets.items():
        labels, at_risk = _event_target(values, source.observed_lengths, horizon)
        result[name] = {
            "labels": labels,
            "at_risk": at_risk,
            "offsets": np.asarray(values, dtype=np.int16),
        }
    return result


def _normalization(
    dataset: ObjectHistoryActionIntentionDataset,
) -> dict[str, object]:
    source = dataset.source.source
    assert source.alternative_features is not None
    histories = dataset.source.history_features.reshape(-1, len(PROBE_FEATURE_NAMES))
    states = source.features[:, STATE_ONLY_FEATURE_INDICES]
    actions = source.alternative_features[source.admissible_masks]

    def moments(values: np.ndarray) -> tuple[list[float], list[float]]:
        mean = np.mean(values, axis=0)
        scale = np.std(values, axis=0)
        scale = np.where(scale < 1e-9, 1.0, scale)
        return mean.tolist(), scale.tolist()

    history_mean, history_scale = moments(histories)
    state_mean, state_scale = moments(states)
    action_mean, action_scale = moments(actions)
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
    dataset: ObjectHistoryActionIntentionDataset,
    normalization: dict[str, object],
) -> tuple[torch.Tensor, ...]:
    assigned = _validate_dataset(dataset)
    source = dataset.source.source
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
        or any(
            np.any(value <= 0.0)
            for value in (history_scale, state_scale, action_scale)
        )
    ):
        raise ValueError("temporal-mediator normalization changed")
    history = (dataset.source.history_features - history_mean) / history_scale
    state = (source.features[:, STATE_ONLY_FEATURE_INDICES] - state_mean) / state_scale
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
        torch.from_numpy(dataset.primitive_tokens.astype(np.float32)),
        torch.from_numpy(dataset.primitive_masks),
    )


def _cumulative_event_probability(logits: torch.Tensor) -> torch.Tensor:
    return 1.0 - torch.cumprod(torch.sigmoid(-logits), dim=1)


def _marginal_event_probability(logits: torch.Tensor) -> torch.Tensor:
    log_survival = nn.functional.logsigmoid(-logits).sum(dim=1)
    return -torch.expm1(log_survival)


class TemporalMediatorHazard(nn.Module):
    """Predict lifecycle mediators and HIT from causal history/root facts."""

    def __init__(
        self,
        *,
        history_hidden_width: int,
        object_hidden_width: int,
        latent_width: int,
        offset_width: int,
        token_cap: int,
        horizon: int,
    ) -> None:
        super().__init__()
        if min(
            history_hidden_width,
            object_hidden_width,
            latent_width,
            offset_width,
            token_cap,
            horizon,
        ) <= 0:
            raise ValueError("temporal-mediator widths must be positive")
        self.history_encoder = nn.GRU(
            len(PROBE_FEATURE_NAMES), history_hidden_width, batch_first=True
        )
        self.object_encoder = nn.Sequential(
            nn.Linear(len(TOKEN_FEATURE_NAMES), object_hidden_width),
            nn.ReLU(),
            nn.Linear(object_hidden_width, object_hidden_width),
            nn.ReLU(),
        )
        self.history_hidden_width = history_hidden_width
        self.object_hidden_width = object_hidden_width
        self.token_cap = token_cap
        self.horizon = horizon
        object_context_width = 2 * object_hidden_width + 1
        context_width = history_hidden_width + object_context_width
        self.state_branch = nn.Sequential(
            nn.Linear(context_width + len(STATE_ONLY_FEATURE_INDICES), latent_width),
            nn.ReLU(),
            nn.Linear(latent_width, latent_width),
        )
        self.action_branch = nn.Sequential(
            nn.Linear(context_width + len(PROBE_FEATURE_NAMES), latent_width),
            nn.ReLU(),
            nn.Linear(latent_width, latent_width),
        )
        self.offset_embedding = nn.Embedding(horizon, offset_width)
        self.event_trunk = nn.Sequential(
            nn.Linear(latent_width + offset_width, latent_width),
            nn.ReLU(),
        )
        self.action_end_head = nn.Linear(latent_width, 1)
        self.control_dead_end_head = nn.Linear(latent_width + 1, 1)
        self.physical_hit_head = nn.Linear(latent_width + 2, 1)

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        _output, hidden = self.history_encoder(history)
        return hidden[-1]

    def encode_objects(
        self, tokens: torch.Tensor, token_mask: torch.Tensor
    ) -> torch.Tensor:
        encoded = self.object_encoder(tokens)
        mask = token_mask[:, :, None]
        count = token_mask.sum(dim=1, keepdim=True)
        denominator = count.clamp_min(1).to(encoded.dtype)
        mean = (encoded * mask).sum(dim=1) / denominator
        maximum = encoded.masked_fill(~mask, -torch.inf).amax(dim=1)
        maximum = torch.where(count > 0, maximum, torch.zeros_like(maximum))
        normalized_count = torch.log1p(count.to(encoded.dtype)) / math.log1p(
            self.token_cap
        )
        return torch.cat((mean, maximum, normalized_count), dim=1)

    def forward(
        self,
        history: torch.Tensor,
        state: torch.Tensor,
        alternatives: torch.Tensor,
        admissible: torch.Tensor,
        assigned: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        *,
        model_name: str,
    ) -> dict[str, torch.Tensor]:
        if model_name not in MODEL_NAMES:
            raise ValueError(f"unknown temporal-mediator model: {model_name}")
        context = torch.cat(
            (self.encode_history(history), self.encode_objects(tokens, token_mask)),
            dim=1,
        )
        state_latent = self.state_branch(torch.cat((context, state), dim=1))
        rows, actions, _width = alternatives.shape
        expanded = context[:, None, :].expand(-1, actions, -1)
        action_latent = self.action_branch(
            torch.cat((expanded, alternatives), dim=2).reshape(rows * actions, -1)
        ).reshape(rows, actions, -1)
        counts = admissible.sum(dim=1).clamp_min(1).to(action_latent.dtype)
        means = action_latent.masked_fill(~admissible[:, :, None], 0.0).sum(dim=1)
        means = means / counts[:, None]
        deviations = action_latent - means[:, None, :]
        selected = deviations.gather(
            1,
            assigned[:, None, None].expand(-1, 1, deviations.shape[2]),
        )[:, 0, :]
        if model_name == "factorized_state_only":
            selected = torch.zeros_like(selected)
        latent = state_latent + selected
        offsets = self.offset_embedding.weight[None, :, :].expand(rows, -1, -1)
        repeated = latent[:, None, :].expand(-1, self.horizon, -1)
        event = self.event_trunk(torch.cat((repeated, offsets), dim=2))
        action_end = self.action_end_head(event)[:, :, 0]
        action_end_probability = _cumulative_event_probability(action_end)
        control_dead_end = self.control_dead_end_head(
            torch.cat((event, action_end_probability[:, :, None]), dim=2)
        )[:, :, 0]
        control_dead_end_probability = _cumulative_event_probability(control_dead_end)
        if model_name == "marginal_primary":
            mediators = torch.zeros(
                (rows, self.horizon, 2), dtype=event.dtype, device=event.device
            )
        else:
            mediators = torch.stack(
                (action_end_probability, control_dead_end_probability), dim=2
            )
        physical_hit = self.physical_hit_head(
            torch.cat((event, mediators), dim=2)
        )[:, :, 0]
        return {
            "action_end_logits": action_end,
            "control_dead_end_logits": control_dead_end,
            "physical_hit_logits": physical_hit,
            "marginal_hit_probability": _marginal_event_probability(physical_hit),
            "action_latent_deviations": deviations,
        }


def _hazard_loss(
    logits: torch.Tensor, labels: torch.Tensor, at_risk: torch.Tensor
) -> torch.Tensor:
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits, labels, reduction="none"
    )
    weight = at_risk.to(losses.dtype)
    return torch.sum(losses * weight) / torch.sum(weight)


def _serialized_model(model: nn.Module) -> dict[str, object]:
    return {
        name: {
            "shape": list(value.shape),
            "values": value.detach().cpu().tolist(),
        }
        for name, value in model.state_dict().items()
    }


def _model_kwargs(state: dict[str, object]) -> dict[str, int]:
    architecture = state["architecture"]
    return {
        "history_hidden_width": int(architecture["history_hidden_width"]),
        "object_hidden_width": int(architecture["object_hidden_width"]),
        "latent_width": int(architecture["latent_width"]),
        "offset_width": int(architecture["offset_width"]),
        "token_cap": int(architecture["token_cap"]),
        "horizon": int(architecture["horizon"]),
    }


def _load_model(state: dict[str, object], model_name: str) -> TemporalMediatorHazard:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"unknown temporal-mediator model: {model_name}")
    model = TemporalMediatorHazard(**_model_kwargs(state))
    expected = model.state_dict()
    unresolved = state["models"][model_name]
    if set(unresolved) != set(expected):
        raise ValueError("temporal-mediator parameter names changed")
    resolved = {}
    for name, template in expected.items():
        row = unresolved[name]
        value = torch.as_tensor(row["values"], dtype=torch.float32)
        if list(value.shape) != row.get("shape") or value.shape != template.shape:
            raise ValueError("temporal-mediator parameter shape changed")
        resolved[name] = value
    model.load_state_dict(resolved, strict=True)
    model.eval()
    return model


def _surface(
    state: dict[str, object],
    dataset: ObjectHistoryActionIntentionDataset,
    *,
    model_name: str,
    batch_size: int,
    assigned_override: int | None = None,
) -> dict[str, np.ndarray]:
    if (
        state.get("schema") != FIT_SCHEMA
        or state.get("torch_version") != torch.__version__
        or batch_size <= 0
    ):
        raise ValueError("temporal-mediator fit identity changed")
    tensors = list(_tensors(dataset, state["normalization"]))
    if assigned_override is not None:
        tensors[4] = torch.full_like(tensors[4], assigned_override)
    model = _load_model(state, model_name)
    collected: dict[str, list[np.ndarray]] = {
        "action_end_logits": [],
        "control_dead_end_logits": [],
        "physical_hit_logits": [],
        "marginal_hit_probability": [],
        "action_latent_deviations": [],
    }
    with torch.inference_mode():
        for start in range(0, dataset.rows, batch_size):
            stop = min(start + batch_size, dataset.rows)
            output = model(
                *(value[start:stop] for value in tensors), model_name=model_name
            )
            for name in collected:
                collected[name].append(output[name].cpu().numpy())
    return {
        name: np.concatenate(values).astype(np.float64)
        for name, values in collected.items()
    }


def temporal_mediator_predictions(
    state: dict[str, object],
    dataset: ObjectHistoryActionIntentionDataset,
    *,
    model_name: str,
    batch_size: int,
) -> dict[str, np.ndarray]:
    old_threads = torch.get_num_threads()
    torch.set_num_threads(int(state["fit"]["threads"]))
    try:
        return _surface(
            state, dataset, model_name=model_name, batch_size=batch_size
        )
    finally:
        torch.set_num_threads(old_threads)


def fit_temporal_mediator_models(
    dataset: ObjectHistoryActionIntentionDataset,
    *,
    history_hidden_width: int,
    object_hidden_width: int,
    latent_width: int,
    offset_width: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
    auxiliary_action_end_weight: float,
    auxiliary_control_dead_end_weight: float,
    seed: int,
    threads: int,
    expected_torch_version: str,
) -> dict[str, object]:
    _validate_dataset(dataset)
    if (
        torch.__version__ != expected_torch_version
        or min(history_hidden_width, object_hidden_width, latent_width, offset_width) <= 0
        or epochs <= 0
        or batch_size <= 0
        or not 0.0 < learning_rate <= 1.0
        or weight_decay < 0.0
        or gradient_clip_norm <= 0.0
        or auxiliary_action_end_weight < 0.0
        or auxiliary_control_dead_end_weight < 0.0
        or threads <= 0
    ):
        raise ValueError("temporal-mediator fit settings are invalid")
    targets = temporal_event_targets(dataset)
    source = dataset.source.source
    if not np.any(source.labels) or np.all(source.labels):
        raise ValueError("temporal-mediator HIT target requires both classes")
    normalization = _normalization(dataset)
    tensors = _tensors(dataset, normalization)
    target_tensors = {
        name: (
            torch.from_numpy(values["labels"].astype(np.float32)),
            torch.from_numpy(values["at_risk"]),
        )
        for name, values in targets.items()
    }
    kwargs = {
        "history_hidden_width": history_hidden_width,
        "object_hidden_width": object_hidden_width,
        "latent_width": latent_width,
        "offset_width": offset_width,
        "token_cap": dataset.token_cap,
        "horizon": source.exposure_roots,
    }
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    initial = TemporalMediatorHazard(**kwargs)
    with torch.no_grad():
        for head, event_name in (
            (initial.action_end_head, "action_end"),
            (initial.control_dead_end_head, "control_dead_end"),
            (initial.physical_hit_head, "physical_hit"),
        ):
            event = targets[event_name]
            prevalence = float(
                np.sum(event["labels"]) / np.sum(event["at_risk"])
            )
            prevalence = min(max(prevalence, 1e-6), 1.0 - 1e-6)
            head.bias.fill_(math.log(prevalence / (1.0 - prevalence)))
    initial_state = copy.deepcopy(initial.state_dict())
    serialized: dict[str, object] = {}
    traces: dict[str, object] = {}
    try:
        for model_name in MODEL_NAMES:
            model = TemporalMediatorHazard(**kwargs)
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
            epoch_rows = []
            for _epoch in range(epochs):
                permutation = torch.randperm(dataset.rows, generator=generator)
                totals = {"total": 0.0, **{name: 0.0 for name in EVENT_NAMES}}
                for start in range(0, dataset.rows, batch_size):
                    indices = permutation[start : start + batch_size]
                    output = model(
                        *(value[indices] for value in tensors), model_name=model_name
                    )
                    losses = {
                        event_name: _hazard_loss(
                            output[f"{event_name}_logits"],
                            target_tensors[event_name][0][indices],
                            target_tensors[event_name][1][indices],
                        )
                        for event_name in EVENT_NAMES
                    }
                    if model_name == "marginal_primary":
                        loss = losses["physical_hit"]
                    else:
                        loss = (
                            losses["physical_hit"]
                            + auxiliary_action_end_weight * losses["action_end"]
                            + auxiliary_control_dead_end_weight
                            * losses["control_dead_end"]
                        )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), gradient_clip_norm
                    )
                    if not torch.isfinite(loss) or not torch.isfinite(gradient_norm):
                        raise ValueError("temporal-mediator optimization became non-finite")
                    optimizer.step()
                    count = len(indices)
                    totals["total"] += float(loss.detach()) * count
                    for name, value in losses.items():
                        totals[name] += float(value.detach()) * count
                epoch_rows.append(
                    {name: value / dataset.rows for name, value in totals.items()}
                )
            serialized[model_name] = _serialized_model(model)
            traces[model_name] = {
                "epoch_losses": epoch_rows,
                "final_epoch_losses": epoch_rows[-1],
            }
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic)

    event_inventory = {
        name: {
            "events": int(np.sum(value["labels"])),
            "at_risk_cells": int(np.sum(value["at_risk"])),
        }
        for name, value in targets.items()
    }
    return {
        "schema": FIT_SCHEMA,
        "model": MODEL_KIND,
        "dataset_schema": OBJECT_HISTORY_DATASET_SCHEMA,
        "feature_schema": PROBE_FEATURE_SCHEMA,
        "feature_names": list(PROBE_FEATURE_NAMES),
        "token_feature_names": list(TOKEN_FEATURE_NAMES),
        "action_names": list(ACTION_NAMES),
        "target": TARGET,
        "architecture": {
            "history_length": dataset.history_length,
            "history_hidden_width": history_hidden_width,
            "object_hidden_width": object_hidden_width,
            "latent_width": latent_width,
            "offset_width": offset_width,
            "token_cap": dataset.token_cap,
            "horizon": source.exposure_roots,
            "history_encoder": "gru",
            "object_encoder": "shared-relu-mlp-mean-max-log-count",
            "action_decomposition": "mean-zero-admissible-latent-deviation",
            "hit_probability": "one-minus-product-of-offset-survival",
            "parameter_count_per_model": sum(
                value.numel() for value in initial.parameters()
            ),
        },
        "normalization": normalization,
        "training_proper_score": "right-censored-discrete-time-bernoulli-log-score",
        "mediator_use": "predicted-probabilities-only-no-realized-future-input",
        "torch_version": torch.__version__,
        "fit": {
            "epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "adamw",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "gradient_clip_norm": gradient_clip_norm,
            "auxiliary_action_end_weight": auxiliary_action_end_weight,
            "auxiliary_control_dead_end_weight": auxiliary_control_dead_end_weight,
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
            "rows": dataset.rows,
            "hit_positives": int(np.sum(source.labels)),
            "hit_negatives": dataset.rows - int(np.sum(source.labels)),
            "event_inventory": event_inventory,
            "maximum_observed_tokens": int(np.max(dataset.token_counts)),
            "truncated_tokens": int(np.sum(dataset.truncated_token_counts)),
            "optimization": traces,
        },
    }


def _binary_metrics(
    probabilities: np.ndarray, labels: np.ndarray
) -> dict[str, object]:
    labels = np.asarray(labels, dtype=np.bool_)
    targets = labels.astype(np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    clipped = np.clip(probabilities, 1e-9, 1.0 - 1e-9)
    positives = int(np.sum(labels))
    negatives = labels.size - positives
    return {
        "rows": int(labels.size),
        "positives": positives,
        "negatives": negatives,
        "prevalence": float(np.mean(targets)),
        "brier": float(np.mean((probabilities - targets) ** 2)),
        "negative_log_likelihood": float(
            -np.mean(
                targets * np.log(clipped)
                + (1.0 - targets) * np.log(1.0 - clipped)
            )
        ),
    }


def _hazard_metrics(
    logits: np.ndarray, labels: np.ndarray, at_risk: np.ndarray
) -> dict[str, object]:
    selected = np.asarray(at_risk, dtype=np.bool_)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits[selected], -80.0, 80.0)))
    return _binary_metrics(probabilities, labels[selected])


def _comparison(
    candidate: np.ndarray,
    baseline: np.ndarray,
    labels: np.ndarray,
    episode_indices: np.ndarray,
    episode_ids: tuple[str, ...],
) -> dict[str, object]:
    targets = labels.astype(np.float64)
    delta = (candidate - targets) ** 2 - (baseline - targets) ** 2
    per_episode = []
    for index, episode_id in enumerate(episode_ids):
        members = episode_indices == index
        per_episode.append(
            {
                "episode_id": episode_id,
                "rows": int(np.sum(members)),
                "positives": int(np.sum(labels[members])),
                "candidate_minus_baseline_brier": float(np.mean(delta[members])),
            }
        )
    return {
        "candidate_minus_baseline_brier": float(np.mean(delta)),
        "episodes_favoring_candidate": sum(
            row["candidate_minus_baseline_brier"] < 0.0 for row in per_episode
        ),
        "episode_count": len(episode_ids),
        "per_episode": per_episode,
    }


def _episode_bootstrap(
    candidate: np.ndarray,
    baseline: np.ndarray,
    labels: np.ndarray,
    episode_indices: np.ndarray,
    episode_count: int,
    *,
    samples: int,
    seed: int,
) -> dict[str, object]:
    if samples <= 0 or episode_count <= 0:
        raise ValueError("episode bootstrap settings must be positive")
    targets = labels.astype(np.float64)
    delta = (candidate - targets) ** 2 - (baseline - targets) ** 2
    sums = np.bincount(episode_indices, weights=delta, minlength=episode_count)
    counts = np.bincount(episode_indices, minlength=episode_count)
    if np.any(counts == 0):
        raise ValueError("episode bootstrap contains an empty episode")
    random = np.random.default_rng(seed)
    draws = random.integers(0, episode_count, size=(samples, episode_count))
    values = np.sum(sums[draws], axis=1) / np.sum(counts[draws], axis=1)
    return {
        "unit": "complete-physical-episode",
        "samples": samples,
        "seed": seed,
        "point": float(np.mean(delta)),
        "lower_95": float(np.quantile(values, 0.025)),
        "upper_95": float(np.quantile(values, 0.975)),
    }


def _calibration(
    probabilities: np.ndarray, labels: np.ndarray, *, bins: int
) -> dict[str, object]:
    if bins <= 1:
        raise ValueError("calibration requires at least two bins")
    targets = labels.astype(np.float64)
    difference = probabilities - targets
    ece = 0.0
    rows = []
    indices = np.minimum((probabilities * bins).astype(np.int64), bins - 1)
    for index in range(bins):
        members = indices == index
        count = int(np.sum(members))
        predicted = float(np.mean(probabilities[members])) if count else None
        observed = float(np.mean(targets[members])) if count else None
        if count:
            ece += count / labels.size * abs(float(predicted) - float(observed))
        rows.append(
            {
                "bin": index,
                "rows": count,
                "mean_prediction": predicted,
                "event_rate": observed,
            }
        )
    return {
        "mean_prediction": float(np.mean(probabilities)),
        "event_rate": float(np.mean(targets)),
        "calibration_in_the_large": float(np.mean(difference)),
        "expected_calibration_error": float(ece),
        "bins": rows,
    }


def _all_action_probabilities(
    state: dict[str, object],
    dataset: ObjectHistoryActionIntentionDataset,
    *,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    source = dataset.source.source
    surface = np.full(source.admissible_masks.shape, np.nan, dtype=np.float64)
    maximum_centering_error = 0.0
    for action in range(len(ACTION_NAMES)):
        result = _surface(
            state,
            dataset,
            model_name="factorized_centered",
            batch_size=batch_size,
            assigned_override=action,
        )
        members = source.admissible_masks[:, action]
        surface[members, action] = result["marginal_hit_probability"][members]
        deviations = result["action_latent_deviations"]
        mean = np.sum(
            np.where(source.admissible_masks[:, :, None], deviations, 0.0), axis=1
        ) / np.sum(source.admissible_masks, axis=1)[:, None]
        maximum_centering_error = max(
            maximum_centering_error, float(np.max(np.abs(mean)))
        )
    return surface, maximum_centering_error


def _assignment_randomization(
    candidate: np.ndarray,
    state_only: np.ndarray,
    dataset: ObjectHistoryActionIntentionDataset,
    *,
    samples: int,
    seed: int,
) -> dict[str, object]:
    if samples <= 0:
        raise ValueError("assignment randomization samples must be positive")
    source = dataset.source.source
    assigned = _validate_dataset(dataset)
    row = np.arange(dataset.rows)
    actual = candidate[row, assigned]
    counts = np.sum(source.admissible_masks, axis=1).astype(np.int64)
    options = np.full(source.admissible_masks.shape, -1, dtype=np.int16)
    for index, mask in enumerate(source.admissible_masks):
        selected = np.flatnonzero(mask)
        options[index, : selected.size] = selected
    labels = source.labels.astype(np.float64)
    state_loss = (state_only - labels) ** 2
    observed = float(np.mean((actual - labels) ** 2 - state_loss))
    random = np.random.default_rng(seed)
    null = np.empty(samples, dtype=np.float64)
    chunk = 128
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        positions = np.floor(
            random.random((stop - start, dataset.rows)) * counts[None, :]
        ).astype(np.int64)
        choices = options[row[None, :], positions]
        predicted = candidate[row[None, :], choices]
        null[start:stop] = np.mean(
            (predicted - labels[None, :]) ** 2 - state_loss[None, :], axis=1
        )
    return {
        "samples": samples,
        "seed": seed,
        "assignment": "uniform-over-recorded-current-root-admissible-set",
        "observed_candidate_minus_state_brier": observed,
        "null_mean": float(np.mean(null)),
        "null_lower_95": float(np.quantile(null, 0.025)),
        "null_median": float(np.quantile(null, 0.5)),
        "null_upper_95": float(np.quantile(null, 0.975)),
        "lower_tail_randomization_p": float(
            (1 + np.sum(null <= observed)) / (samples + 1)
        ),
        "counterfactual_successors": False,
    }


def evaluate_temporal_mediator_models(
    state: dict[str, object],
    dataset: ObjectHistoryActionIntentionDataset,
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
        raise ValueError("temporal-mediator evaluation identity changed")
    predictions = {
        name: temporal_mediator_predictions(
            state, dataset, model_name=name, batch_size=batch_size
        )
        for name in MODEL_NAMES
    }
    source = dataset.source.source
    labels = source.labels
    factorized = predictions["factorized_centered"]["marginal_hit_probability"]
    primary = predictions["marginal_primary"]["marginal_hit_probability"]
    state_only = predictions["factorized_state_only"]["marginal_hit_probability"]
    comparisons = {
        "factorization_gain": _comparison(
            factorized,
            primary,
            labels,
            source.episode_indices,
            dataset.episode_ids,
        ),
        "relative_action_gain": _comparison(
            factorized,
            state_only,
            labels,
            source.episode_indices,
            dataset.episode_ids,
        ),
    }
    bootstrap = {
        "factorized_minus_primary": _episode_bootstrap(
            factorized,
            primary,
            labels,
            source.episode_indices,
            len(dataset.episode_ids),
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        ),
        "factorized_minus_state_only": _episode_bootstrap(
            factorized,
            state_only,
            labels,
            source.episode_indices,
            len(dataset.episode_ids),
            samples=bootstrap_samples,
            seed=bootstrap_seed + 1,
        ),
    }
    all_actions, centering_error = _all_action_probabilities(
        state, dataset, batch_size=batch_size
    )
    randomization = _assignment_randomization(
        all_actions,
        state_only,
        dataset,
        samples=randomization_samples,
        seed=randomization_seed,
    )
    calibration = _calibration(factorized, labels, bins=calibration_bins)
    saturated = (factorized <= 1e-7) | (factorized >= 1.0 - 1e-7)
    event_targets = temporal_event_targets(dataset)
    auxiliary = {}
    for name in EVENT_NAMES:
        auxiliary[name] = _hazard_metrics(
            predictions["factorized_centered"][f"{name}_logits"],
            event_targets[name]["labels"],
            event_targets[name]["at_risk"],
        )
    gates = {
        "factorization_improves_marginal_hit": (
            bootstrap["factorized_minus_primary"]["point"] < 0.0
            and comparisons["factorization_gain"]["episodes_favoring_candidate"]
            >= minimum_favorable_episodes
        ),
        "factorized_action_improves_state_only": (
            bootstrap["factorized_minus_state_only"]["point"] < 0.0
            and comparisons["relative_action_gain"]["episodes_favoring_candidate"]
            >= minimum_favorable_episodes
        ),
        "assignment_alignment": (
            randomization["lower_tail_randomization_p"] <= maximum_randomization_p
        ),
        "marginal_hit_calibration": (
            abs(calibration["calibration_in_the_large"])
            <= maximum_calibration_in_the_large_absolute
            and calibration["expected_calibration_error"]
            <= maximum_expected_calibration_error
        ),
        "bounded_probability_and_centering": (
            float(np.mean(saturated)) <= maximum_saturated_fraction
            and centering_error <= 1e-5
        ),
    }
    return {
        "schema": EVALUATION_SCHEMA,
        "model": MODEL_KIND,
        "target": TARGET,
        "inventory": list(dataset.inventory),
        "marginal_hit_metrics": {
            name: _binary_metrics(
                value["marginal_hit_probability"], labels
            )
            for name, value in predictions.items()
        },
        "auxiliary_hazard_metrics": auxiliary,
        "comparisons": comparisons,
        "bootstrap": bootstrap,
        "assignment_randomization": randomization,
        "calibration": calibration,
        "probability_surface": {
            "minimum": float(np.min(factorized)),
            "maximum": float(np.max(factorized)),
            "saturated_rows": int(np.sum(saturated)),
            "saturated_fraction": float(np.mean(saturated)),
        },
        "maximum_admissible_mean_action_latent_deviation": centering_error,
        "event_inventory": {
            name: {
                "events": int(np.sum(value["labels"])),
                "at_risk_cells": int(np.sum(value["at_risk"])),
            }
            for name, value in event_targets.items()
        },
        "gates": gates,
        "summary": {
            "development_gate_passed": all(gates.values()),
            "auxiliary_accuracy_is_not_a_gate": True,
            "reused_unblinded_development_episodes": True,
            "independent_confirmation": False,
            "realized_future_mediators_are_inputs": False,
            "counterfactual_successors": False,
            "online_policy_admitted": False,
            "value_learning_admitted": False,
        },
    }
