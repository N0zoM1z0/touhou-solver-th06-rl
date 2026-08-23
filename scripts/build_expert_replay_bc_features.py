#!/usr/bin/env python3
"""Build one ignored causal feature artifact from an admitted replay run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from th06_rl.expert_replay_bc import write_feature_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--admission-differential", type=Path)
    parser.add_argument("--canonical-side", choices=("left", "right"), default="left")
    parser.add_argument("--development-smoke", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = write_feature_episode(
        args.run_dir,
        args.output_dir,
        admission_differential=args.admission_differential,
        canonical_side=args.canonical_side,
        development_smoke=args.development_smoke,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
