#!/usr/bin/env python3
"""Run the finite expert-replay behavior-cloning experiment family."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import torch

from th06_rl.expert_replay_bc_train import load_feature_episodes, run_experiment
from th06_rl.expert_replay_bc_prereg import (
    load_preregistration,
    sha256,
    validate_preregistration,
)


def _seeds(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if not result:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-feature", action="append", type=Path, required=True)
    parser.add_argument("--validation-feature", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("config/th06_expert_replays.json")
    )
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=Path("config/expert_replay_bc_gate_v1.json"),
    )
    parser.add_argument("--seeds", type=_seeds, default=(17, 29, 43))
    parser.add_argument("--history", type=int, default=64)
    parser.add_argument("--loss-chunk", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--control-alpha", type=float, default=1.0)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--development-smoke", action="store_true")
    parser.add_argument("--maximum-train-blocks", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.torch_threads <= 0:
        raise ValueError("--torch-threads must be positive")
    torch.set_num_threads(args.torch_threads)
    train = load_feature_episodes(args.train_feature, args.source_manifest)
    validation = load_feature_episodes(args.validation_feature, args.source_manifest)
    repository = Path(__file__).resolve().parents[1]
    preregistration = None
    repository_commit = None
    if not args.development_smoke:
        if subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip():
            raise RuntimeError("evidence training requires a clean repository")
        repository_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        preregistration = load_preregistration(args.preregistration)
        configuration = {
            "seeds": list(args.seeds),
            "history": args.history,
            "loss_chunk": args.loss_chunk,
            "hidden_size": args.hidden_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "control_alpha": args.control_alpha,
            "torch_threads": args.torch_threads,
            "maximum_train_blocks": args.maximum_train_blocks,
        }
        validate_preregistration(
            preregistration,
            train,
            validation,
            configuration,
            args.source_manifest,
        )
    report = run_experiment(
        train,
        validation,
        args.output_dir,
        seeds=args.seeds,
        history=args.history,
        loss_chunk=args.loss_chunk,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        control_alpha=args.control_alpha,
        development_smoke=args.development_smoke,
        maximum_train_blocks=args.maximum_train_blocks,
    )
    report["repository_commit"] = repository_commit
    report["preregistration"] = (
        {
            "schema": preregistration["schema"],
            "path": str(args.preregistration),
            "sha256": sha256(args.preregistration),
            "implementation_baseline_commit": preregistration[
                "implementation_baseline_commit"
            ],
            "source_manifest_sha256": sha256(args.source_manifest),
        }
        if preregistration is not None
        else None
    )
    (args.output_dir.resolve() / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "schema": report["schema"],
        "evidence_eligible": report["evidence_eligible"],
        "output": str(args.output_dir.resolve() / "report.json"),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
