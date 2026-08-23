from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from scripts.run_wine_replay import (
    _controller_completion,
    _trace_summary,
    parse_args,
)


def test_replay_runner_needs_no_gameplay_policy() -> None:
    args = parse_args(["silentselene-th06-75508"])

    assert args.source_id == "silentselene-th06-75508"
    assert args.corpus_root.name == args.source_id
    assert not hasattr(args, "policy_plugin")
    assert not hasattr(args, "policy_state")


def test_direct_entrypoint_resolves_repository_imports(tmp_path) -> None:
    repository = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(repository / "scripts/run_wine_replay.py"), "--help"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_replay_completion_and_trace_are_machine_auditable(tmp_path) -> None:
    controller = tmp_path / "controller.log"
    controller.write_bytes(
        b"\x1b[?25lexternal replay silentselene-th06-75508: "
        b"external-replay-route-complete; physica\r\n"
        b"l_hits=0; bombs=0; corpus=Z:\\corpora\\run-1\r\n"
        b"\x1b[?25h"
    )
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "".join(
            json.dumps(
                {
                    "run_id": "run-1",
                    "stage": stage,
                    "frame": stage,
                    "reason": "external-replay-passive",
                }
            )
            + "\n"
            for stage in range(1, 7)
        ),
        encoding="utf-8",
    )

    assert _controller_completion(controller) == {
        "observed": True,
        "source_id": "silentselene-th06-75508",
        "termination_reason": "external-replay-route-complete",
        "physical_hits": 0,
        "bombs": 0,
        "corpus": "Z:\\corpora\\run-1",
    }
    assert _trace_summary(trace) == {
        "rows": 6,
        "stages": [1, 2, 3, 4, 5, 6],
        "run_ids": ["run-1"],
        "reason_counts": {"external-replay-passive": 6},
    }
