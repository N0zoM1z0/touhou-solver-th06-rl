"""Exact preregistration checks for the first expert-replay BC gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from .expert_replay_bc_train import FeatureEpisode


PREREGISTRATION_SCHEMA = "th06-rl-expert-replay-bc-preregistration-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_preregistration(path: Path) -> dict[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(document, dict)
        or document.get("schema") != PREREGISTRATION_SCHEMA
        or document.get("status") != "frozen-before-development-validation-capture"
    ):
        raise ValueError("expert replay BC preregistration is not frozen v1")
    return document


def _source_ids(episodes: Iterable[FeatureEpisode]) -> list[str]:
    return [episode.source_id for episode in episodes]


def validate_preregistration(
    document: dict[str, object],
    train: tuple[FeatureEpisode, ...],
    validation: tuple[FeatureEpisode, ...],
    configuration: dict[str, object],
    source_manifest: Path,
) -> None:
    split = document.get("split")
    expected = document.get("training")
    feature = document.get("feature_contract")
    acceptance = document.get("acceptance")
    if (
        not isinstance(split, dict)
        or not isinstance(expected, dict)
        or not isinstance(feature, dict)
        or not isinstance(acceptance, dict)
        or document.get("source_manifest_sha256") != sha256(source_manifest)
        or _source_ids(train) != split.get("train_source_ids")
        or _source_ids(validation) != split.get("development_validation_source_ids")
        or feature.get("artifact_schema")
        != "th06-rl-expert-replay-bc-feature-artifact-v2"
        or feature.get("feature_schema") != "th06-rl-expert-replay-bc-features-v1"
        or acceptance.get("criterion_version") != "per-episode-dual-nll-v1"
    ):
        raise ValueError("expert replay BC corpus or contract differs from preregistration")
    compared = {
        "seeds": expected.get("seeds"),
        "history": expected.get("history"),
        "loss_chunk": expected.get("loss_chunk"),
        "hidden_size": expected.get("hidden_size"),
        "epochs": expected.get("epochs"),
        "batch_size": expected.get("batch_size"),
        "learning_rate": expected.get("learning_rate"),
        "weight_decay": expected.get("weight_decay"),
        "control_alpha": expected.get("control_alpha"),
        "torch_threads": expected.get("torch_threads"),
        "maximum_train_blocks": expected.get("maximum_train_blocks"),
    }
    if configuration != compared:
        raise ValueError("expert replay BC hyperparameters differ from preregistration")
