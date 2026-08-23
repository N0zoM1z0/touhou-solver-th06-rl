#!/usr/bin/env python3
"""Fetch or verify the tracked finite TH06 expert-replay source set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from th06_rl.replay_sources import (
    fetch_replay,
    load_replay_manifest,
    selected_sources,
)


def parse_args() -> argparse.Namespace:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repository / "config/th06_expert_replays.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repository / "reference/replays/th06",
        help="ignored destination; replay bytes are never tracked",
    )
    parser.add_argument(
        "--source-id",
        action="append",
        default=[],
        help="fetch one manifest source; repeat to select several",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args


def main() -> int:
    args = parse_args()
    manifest = load_replay_manifest(args.manifest)
    results = [
        fetch_replay(
            source,
            args.output_root,
            verify_only=args.verify_only,
            timeout=args.timeout,
        )
        for source in selected_sources(manifest, args.source_id)
    ]
    print(json.dumps({
        "schema": "th06-rl-replay-fetch-result-v1",
        "manifest": str(args.manifest),
        "output_root": str(args.output_root),
        "verified": len(results),
        "wine_verified": 0,
        "results": results,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
