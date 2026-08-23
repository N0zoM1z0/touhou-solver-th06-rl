#!/usr/bin/env python3
"""Run the finite expert-replay behavior-cloning experiment family."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from th06_rl.expert_replay_bc_train import load_feature_episodes, run_experiment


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
    print(json.dumps({
        "schema": report["schema"],
        "evidence_eligible": report["evidence_eligible"],
        "output": str(args.output_dir.resolve() / "report.json"),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
