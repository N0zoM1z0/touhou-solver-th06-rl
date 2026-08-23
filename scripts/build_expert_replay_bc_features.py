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
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = write_feature_episode(args.run_dir, args.output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
