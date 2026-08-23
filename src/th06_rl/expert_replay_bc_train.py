"""Finite controls and models for the expert-replay behavior-cloning gate."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Iterable, Iterator

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .actions import ACTION_NAMES
from .expert_replay_bc import FEATURE_NAMES, feature_artifact_inventory, segment_slices


EXPERIMENT_SCHEMA = "th06-rl-expert-replay-bc-experiment-v1"
MODEL_NAMES = ("physical_mlp", "action_gru", "physical_gru")
ACTION_COUNT = len(ACTION_NAMES)
DIRECTION_COUNT = ACTION_COUNT // 2


@dataclass(frozen=True)
class FeatureEpisode:
    path: Path
    source_id: str
    source_sha256: str
    run_id: str
    player: str
    shot_type: str
    features: np.ndarray
    current_actions: np.ndarray
    target_actions: np.ndarray
    segments: np.ndarray

    @property
    def rows(self) -> int:
        return int(self.target_actions.shape[0])


@dataclass(frozen=True)
class SequenceBlock:
    episode: int
    input_start: int
    loss_start: int
    stop: int


class PhysicalMlp(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, ACTION_COUNT),
        )

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.network(rows)


class HistoryGru(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.recurrent = nn.GRU(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, ACTION_COUNT)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.recurrent(rows)
        return self.output(encoded)


def _source_rows(path: Path) -> dict[str, dict[str, object]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = document.get("replays") if isinstance(document, dict) else None
    if not isinstance(rows, list):
        raise ValueError("expert replay source manifest is malformed")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("source_id"), str):
            raise ValueError("expert replay source row is malformed")
        result[str(row["source_id"])] = row
    return result


def load_feature_episodes(
    paths: Iterable[Path],
    source_manifest: Path,
) -> tuple[FeatureEpisode, ...]:
    source_rows = _source_rows(source_manifest)
    episodes = []
    for manifest in feature_artifact_inventory(paths):
        path = Path(str(manifest["path"]))
        source_id = str(manifest.get("source_id", ""))
        source = source_rows.get(source_id)
        if (
            source is None
            or source.get("sha256") != manifest.get("source_sha256")
            or not isinstance(source.get("player"), str)
            or not isinstance(source.get("shot_type"), str)
        ):
            raise ValueError(f"feature/source provenance differs: {source_id}")
        features = np.load(path / "features.npy", mmap_mode="r", allow_pickle=False)
        current = np.load(
            path / "current-actions.npy", mmap_mode="r", allow_pickle=False
        )
        target = np.load(
            path / "target-actions.npy", mmap_mode="r", allow_pickle=False
        )
        segments = np.load(path / "segments.npy", mmap_mode="r", allow_pickle=False)
        rows = int(manifest.get("rows", -1))
        if (
            features.shape != (rows, len(FEATURE_NAMES))
            or current.shape != (rows,)
            or target.shape != (rows,)
            or segments.shape != (rows,)
            or features.dtype != np.float32
            or current.dtype != np.uint8
            or target.dtype != np.uint8
            or segments.dtype != np.int32
            or np.any(current >= ACTION_COUNT)
            or np.any(target >= ACTION_COUNT)
        ):
            raise ValueError(f"feature array contract differs: {path}")
        segment_slices(segments)
        episodes.append(FeatureEpisode(
            path=path,
            source_id=source_id,
            source_sha256=str(manifest["source_sha256"]),
            run_id=str(manifest["run_id"]),
            player=str(source["player"]),
            shot_type=str(source["shot_type"]),
            features=features,
            current_actions=current,
            target_actions=target,
            segments=segments,
        ))
    if not episodes:
        raise ValueError("expert replay feature inventory is empty")
    identities = [(row.source_sha256, row.run_id) for row in episodes]
    if len(set(identities)) != len(identities):
        raise ValueError("expert replay feature inventory contains a duplicate episode")
    return tuple(episodes)


def validate_split(
    train: tuple[FeatureEpisode, ...],
    validation: tuple[FeatureEpisode, ...],
    *,
    development_smoke: bool,
) -> None:
    train_digests = {row.source_sha256 for row in train}
    validation_digests = {row.source_sha256 for row in validation}
    train_players = {row.player for row in train}
    validation_players = {row.player for row in validation}
    if development_smoke:
        return
    if train_digests & validation_digests:
        raise ValueError("train/validation replay digests overlap")
    if train_players & validation_players:
        raise ValueError("train/validation players overlap")
    if len(validation) < 2:
        raise ValueError("evidence validation requires at least two complete episodes")


def sequence_blocks(
    episodes: tuple[FeatureEpisode, ...],
    *,
    history: int,
    loss_chunk: int,
) -> tuple[SequenceBlock, ...]:
    if history < 0 or loss_chunk <= 0:
        raise ValueError("history and loss chunk are invalid")
    result = []
    for episode_index, episode in enumerate(episodes):
        for segment in segment_slices(episode.segments):
            if segment.start is None or segment.stop is None:
                raise AssertionError("concrete segment slice expected")
            for loss_start in range(segment.start, segment.stop, loss_chunk):
                stop = min(loss_start + loss_chunk, segment.stop)
                result.append(SequenceBlock(
                    episode=episode_index,
                    input_start=max(segment.start, loss_start - history),
                    loss_start=loss_start,
                    stop=stop,
                ))
    covered = sum(row.stop - row.loss_start for row in result)
    if covered != sum(row.rows for row in episodes):
        raise AssertionError("sequence blocks do not conserve learner rows")
    return tuple(result)


def _batches(
    episodes: tuple[FeatureEpisode, ...],
    blocks: tuple[SequenceBlock, ...],
    *,
    batch_size: int,
    rng: random.Random | None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[SequenceBlock]]]:
    indices = list(range(len(blocks)))
    if rng is not None:
        rng.shuffle(indices)
    for first in range(0, len(indices), batch_size):
        selected = [blocks[index] for index in indices[first : first + batch_size]]
        width = max(row.stop - row.input_start for row in selected)
        features = np.zeros((len(selected), width, len(FEATURE_NAMES)), dtype=np.float32)
        current = np.zeros((len(selected), width), dtype=np.int64)
        mask = np.zeros((len(selected), width), dtype=np.bool_)
        for batch_index, block in enumerate(selected):
            episode = episodes[block.episode]
            length = block.stop - block.input_start
            loss_offset = block.loss_start - block.input_start
            features[batch_index, :length] = episode.features[
                block.input_start : block.stop
            ]
            current[batch_index, :length] = episode.current_actions[
                block.input_start : block.stop
            ]
            mask[batch_index, loss_offset:length] = True
        yield (
            torch.from_numpy(features),
            torch.from_numpy(current),
            torch.from_numpy(mask),
            selected,
        )


def _model_input(
    model_name: str,
    features: torch.Tensor,
    current: torch.Tensor,
) -> torch.Tensor:
    if model_name == "action_gru":
        return F.one_hot(current, num_classes=ACTION_COUNT).to(torch.float32)
    return features


def _make_model(model_name: str, hidden_size: int) -> nn.Module:
    if model_name == "physical_mlp":
        return PhysicalMlp(len(FEATURE_NAMES), hidden_size)
    if model_name == "action_gru":
        return HistoryGru(ACTION_COUNT, hidden_size)
    if model_name == "physical_gru":
        return HistoryGru(len(FEATURE_NAMES), hidden_size)
    raise ValueError(f"unknown expert replay model: {model_name}")


def train_model(
    model_name: str,
    episodes: tuple[FeatureEpisode, ...],
    blocks: tuple[SequenceBlock, ...],
    *,
    seed: int,
    hidden_size: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    maximum_blocks: int | None = None,
) -> tuple[nn.Module, list[dict[str, float]]]:
    if model_name not in MODEL_NAMES or epochs <= 0 or batch_size <= 0:
        raise ValueError("expert replay model training configuration is invalid")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    model = _make_model(model_name, hidden_size)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    selected_blocks = blocks[:maximum_blocks] if maximum_blocks is not None else blocks
    if not selected_blocks:
        raise ValueError("expert replay training block inventory is empty")
    trace = []
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        rows = 0
        rng = random.Random(seed * 1009 + epoch)
        for features, current, mask, selected in _batches(
            episodes, selected_blocks, batch_size=batch_size, rng=rng
        ):
            target_parts = []
            for block in selected:
                target_parts.append(torch.from_numpy(np.asarray(
                    episodes[block.episode].target_actions[
                        block.loss_start : block.stop
                    ],
                    dtype=np.int64,
                )))
            logits = model(_model_input(model_name, features, current))
            chosen_logits = logits[mask]
            targets = torch.cat(target_parts)
            loss = F.cross_entropy(chosen_logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = int(targets.numel())
            loss_sum += float(loss.detach()) * count
            rows += count
        trace.append({"epoch": epoch + 1, "train_nll": loss_sum / rows})
    return model, trace


def fitted_controls(
    episodes: tuple[FeatureEpisode, ...], alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("control smoothing must be positive")
    target_counts = np.full(ACTION_COUNT, alpha, dtype=np.float64)
    transition_counts = np.full((ACTION_COUNT, ACTION_COUNT), alpha, dtype=np.float64)
    for episode in episodes:
        target_counts += np.bincount(
            episode.target_actions, minlength=ACTION_COUNT
        )
        np.add.at(
            transition_counts,
            (episode.current_actions, episode.target_actions),
            1.0,
        )
    frequency = target_counts / target_counts.sum()
    markov = transition_counts / transition_counts.sum(axis=1, keepdims=True)
    return frequency, markov


def predict_model(
    model_name: str,
    model: nn.Module,
    episodes: tuple[FeatureEpisode, ...],
    blocks: tuple[SequenceBlock, ...],
    *,
    batch_size: int,
) -> tuple[np.ndarray, ...]:
    result = [np.full((episode.rows, ACTION_COUNT), np.nan, dtype=np.float32)
              for episode in episodes]
    model.eval()
    with torch.inference_mode():
        for features, current, _mask, selected in _batches(
            episodes, blocks, batch_size=batch_size, rng=None
        ):
            probabilities = torch.softmax(
                model(_model_input(model_name, features, current)), dim=-1
            ).cpu().numpy()
            for batch_index, block in enumerate(selected):
                offset = block.loss_start - block.input_start
                length = block.stop - block.loss_start
                result[block.episode][block.loss_start : block.stop] = probabilities[
                    batch_index, offset : offset + length
                ]
    if any(not np.all(np.isfinite(rows)) for rows in result):
        raise RuntimeError("expert replay model did not predict every row")
    return tuple(result)


def _lease_lengths(actions: np.ndarray, segments: np.ndarray) -> list[int]:
    leases = []
    for part in segment_slices(segments):
        values = actions[part]
        if len(values) == 0:
            continue
        boundaries = np.flatnonzero(values[1:] != values[:-1]) + 1
        points = np.concatenate((np.asarray([0]), boundaries, np.asarray([len(values)])))
        leases.extend(int(right - left) for left, right in zip(points[:-1], points[1:]))
    return leases


def probability_metrics(
    probabilities: np.ndarray,
    episode: FeatureEpisode,
) -> dict[str, object]:
    targets = np.asarray(episode.target_actions, dtype=np.int64)
    current = np.asarray(episode.current_actions, dtype=np.int64)
    if (
        probabilities.shape != (episode.rows, ACTION_COUNT)
        or not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0.0)
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    ):
        raise ValueError("expert replay probabilities are malformed")
    chosen = np.maximum(probabilities[np.arange(episode.rows), targets], 1e-12)
    predictions = probabilities.argmax(axis=1)
    changes = targets != current
    predicted_changes = predictions != current
    true_positive = int(np.count_nonzero(changes & predicted_changes))
    predicted_positive = int(np.count_nonzero(predicted_changes))
    actual_positive = int(np.count_nonzero(changes))
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / actual_positive if actual_positive else 0.0
    change_f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    target_one_hot = np.eye(ACTION_COUNT, dtype=np.float64)[targets]
    confidence = probabilities.max(axis=1)
    correct = predictions == targets
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        selected = (confidence >= lower) & (
            confidence <= upper if upper >= 1.0 else confidence < upper
        )
        if np.any(selected):
            ece += float(np.mean(selected)) * abs(
                float(np.mean(confidence[selected])) - float(np.mean(correct[selected]))
            )
    target_leases = _lease_lengths(targets, episode.segments)
    predicted_leases = _lease_lengths(predictions, episode.segments)
    return {
        "rows": episode.rows,
        "action_changes": actual_positive,
        "nll": float(-np.log(chosen).mean()),
        "change_nll": float(-np.log(chosen[changes]).mean()) if actual_positive else None,
        "accuracy": float(np.mean(correct)),
        "change_accuracy": float(np.mean(correct[changes])) if actual_positive else None,
        "direction_accuracy": float(np.mean(
            predictions % DIRECTION_COUNT == targets % DIRECTION_COUNT
        )),
        "focus_accuracy": float(np.mean(
            (predictions < DIRECTION_COUNT) == (targets < DIRECTION_COUNT)
        )),
        "brier": float(np.mean(np.sum((probabilities - target_one_hot) ** 2, axis=1))),
        "ece_10": ece,
        "change_precision": precision,
        "change_recall": recall,
        "change_f1": change_f1,
        "target_mean_lease": float(np.mean(target_leases)),
        "predicted_mean_lease": float(np.mean(predicted_leases)),
        "mean_lease_absolute_error": abs(
            float(np.mean(target_leases)) - float(np.mean(predicted_leases))
        ),
        "predicted_action_counts": dict(sorted(Counter(
            ACTION_NAMES[int(value)] for value in predictions
        ).items())),
    }


def _episode_declaration(episode: FeatureEpisode) -> dict[str, object]:
    return {
        "source_id": episode.source_id,
        "source_sha256": episode.source_sha256,
        "run_id": episode.run_id,
        "player": episode.player,
        "shot_type": episode.shot_type,
        "rows": episode.rows,
        "feature_artifact": str(episode.path),
    }


def _median_metric(
    results: dict[str, object],
    model_name: str,
    source_id: str,
    metric: str,
) -> float:
    model = results[model_name]
    if not isinstance(model, dict):
        raise ValueError("expert replay result tree is malformed")
    if model_name in ("frequency", "action_markov"):
        episode = model[source_id]
        values = [episode[metric]] if isinstance(episode, dict) else []
    else:
        values = [
            seed_rows[source_id][metric]
            for seed_rows in model.values()
            if isinstance(seed_rows, dict)
            and isinstance(seed_rows.get(source_id), dict)
        ]
    if not values or any(value is None or not math.isfinite(float(value)) for value in values):
        raise ValueError(f"missing finite {model_name}/{source_id}/{metric}")
    return float(np.median(np.asarray(values, dtype=np.float64)))


def evaluate_gate(
    results: dict[str, object],
    validation: tuple[FeatureEpisode, ...],
    *,
    evidence_eligible: bool,
) -> dict[str, object]:
    """Apply the fixed episode-wise NLL rule without pooling correlated rows."""
    comparators = ("frequency", "action_markov", "action_gru", "physical_mlp")
    episodes = {}
    numerical_pass = True
    for episode in validation:
        candidate = {
            metric: _median_metric(
                results, "physical_gru", episode.source_id, metric
            )
            for metric in ("nll", "change_nll")
        }
        deltas = {}
        for comparator in comparators:
            deltas[comparator] = {
                metric: _median_metric(
                    results, comparator, episode.source_id, metric
                ) - candidate[metric]
                for metric in ("nll", "change_nll")
            }
            numerical_pass = numerical_pass and all(
                value > 0.0 for value in deltas[comparator].values()
            )
        episodes[episode.source_id] = {
            "physical_gru_median": candidate,
            "comparator_minus_candidate": deltas,
            "passed": all(
                value > 0.0
                for comparator in deltas.values()
                for value in comparator.values()
            ),
        }
    return {
        "criterion": (
            "on every held-out complete episode, median-seed physical_gru NLL "
            "and action-change NLL are strictly below frequency, action_markov, "
            "median-seed action_gru, and median-seed physical_mlp"
        ),
        "episodes": episodes,
        "numerical_pass": numerical_pass,
        "evidence_eligible": evidence_eligible,
        "passed": numerical_pass and evidence_eligible,
    }


def run_experiment(
    train: tuple[FeatureEpisode, ...],
    validation: tuple[FeatureEpisode, ...],
    output_dir: Path,
    *,
    seeds: tuple[int, ...],
    history: int,
    loss_chunk: int,
    hidden_size: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    control_alpha: float,
    development_smoke: bool,
    maximum_train_blocks: int | None = None,
) -> dict[str, object]:
    validate_split(train, validation, development_smoke=development_smoke)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expert replay model seeds must be finite and unique")
    if maximum_train_blocks is not None and not development_smoke:
        raise ValueError("partial training blocks are diagnostic-only")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"experiment output already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    train_blocks = sequence_blocks(train, history=history, loss_chunk=loss_chunk)
    validation_blocks = sequence_blocks(
        validation, history=history, loss_chunk=loss_chunk
    )
    frequency, markov = fitted_controls(train, control_alpha)
    results: dict[str, object] = {
        "frequency": {
            episode.source_id: probability_metrics(
                np.broadcast_to(frequency, (episode.rows, ACTION_COUNT)), episode
            )
            for episode in validation
        },
        "action_markov": {
            episode.source_id: probability_metrics(markov[episode.current_actions], episode)
            for episode in validation
        },
    }
    training_trace: dict[str, object] = {}
    model_dir = output_dir / "models"
    model_dir.mkdir()
    for model_name in MODEL_NAMES:
        model_results = {}
        model_traces = {}
        for seed in seeds:
            model, trace = train_model(
                model_name,
                train,
                train_blocks,
                seed=seed,
                hidden_size=hidden_size,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                maximum_blocks=maximum_train_blocks,
            )
            predictions = predict_model(
                model_name,
                model,
                validation,
                validation_blocks,
                batch_size=batch_size,
            )
            model_results[str(seed)] = {
                episode.source_id: probability_metrics(rows, episode)
                for rows, episode in zip(predictions, validation, strict=True)
            }
            model_traces[str(seed)] = trace
            torch.save(
                {
                    "model_name": model_name,
                    "seed": seed,
                    "feature_names": FEATURE_NAMES,
                    "hidden_size": hidden_size,
                    "state_dict": model.state_dict(),
                },
                model_dir / f"{model_name}-seed-{seed}.pt",
            )
        results[model_name] = model_results
        training_trace[model_name] = model_traces
    evidence_eligible = not development_smoke
    report = {
        "schema": EXPERIMENT_SCHEMA,
        "evidence_eligible": evidence_eligible,
        "development_smoke": development_smoke,
        "claim_on_pass": (
            "portable physical history contains cross-player expert next-action signal"
        ),
        "claims_not_authorized": [
            "causal relative action value",
            "offline policy improvement",
            "NMNB improvement",
            "online control or export",
            "safety against unobserved future births",
        ],
        "train": [_episode_declaration(row) for row in train],
        "validation": [_episode_declaration(row) for row in validation],
        "configuration": {
            "seeds": list(seeds),
            "history": history,
            "loss_chunk": loss_chunk,
            "hidden_size": hidden_size,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "control_alpha": control_alpha,
            "maximum_train_blocks": maximum_train_blocks,
            "models": ["frequency", "action_markov", *MODEL_NAMES],
            "target": "next-witnessed-executed-action",
        },
        "training_trace": training_trace,
        "results": results,
        "gate": evaluate_gate(
            results, validation, evidence_eligible=evidence_eligible
        ),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
