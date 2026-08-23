#!/usr/bin/env python3
"""Verify, stage, and passively capture one public replay in original TH06."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any


REPOSITORY = Path(__file__).resolve().parents[1]
for import_root in (REPOSITORY, REPOSITORY / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts.run_wine_retail import (  # noqa: E402
    FULL_UNLOCK_SCORE_SHA256,
    RETAIL_EXECUTABLE,
    RETAIL_SHA256,
    STARTUP_MARKER,
    _prefix_processes,
    _repository_commit,
    _repository_worktree_clean,
    _sha256,
    _stop_process,
    _wait_prefix_exit,
    _windows_path,
)
from th06_rl.corpus_digest import normalized_factual_digest  # noqa: E402
from th06_rl.replay_sources import (  # noqa: E402
    fetch_replay,
    load_replay_manifest,
    selected_sources,
)


_COMPLETION_RE = re.compile(
    rb"external replay ([^:]+): ([^;]+); physical_hits=(\d+); bombs=(\d+); corpus=([^\r\n]+)"
)
_ANSI_ESCAPE_RE = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")


def _trace_summary(path: Path) -> dict[str, object]:
    reasons: Counter[str] = Counter()
    stages: set[int] = set()
    run_ids: set[str] = set()
    rows = 0
    if path.is_file():
        with path.open("r", encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows += 1
                if isinstance(row.get("reason"), str):
                    reasons[row["reason"]] += 1
                if isinstance(row.get("stage"), int):
                    stages.add(row["stage"])
                if isinstance(row.get("run_id"), str):
                    run_ids.add(row["run_id"])
    return {
        "rows": rows,
        "stages": sorted(stages),
        "run_ids": sorted(run_ids),
        "reason_counts": dict(sorted(reasons.items())),
    }


def _controller_completion(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"observed": False}
    # Wine's console Python needs a PTY. The terminal may hard-wrap a single
    # machine record and decorate it with cursor-control sequences, so parse a
    # normalized logical stream rather than treating terminal rows as records.
    payload = _ANSI_ESCAPE_RE.sub(b"", path.read_bytes())
    payload = payload.replace(b"\r", b"").replace(b"\n", b"")
    matches = list(_COMPLETION_RE.finditer(payload))
    if not matches:
        return {"observed": False}
    source_id, reason, hits, bombs, corpus = matches[-1].groups()
    return {
        "observed": True,
        "source_id": source_id.decode(errors="replace"),
        "termination_reason": reason.decode(errors="replace"),
        "physical_hits": int(hits),
        "bombs": int(bombs),
        "corpus": corpus.decode(errors="replace"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_id")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPOSITORY / "config/th06_expert_replays.json",
    )
    parser.add_argument(
        "--replay-root",
        type=Path,
        default=REPOSITORY / "reference/replays/th06",
    )
    parser.add_argument(
        "--download-if-missing",
        action="store_true",
        help="download the manifest-bound HTTPS source before Wine verification",
    )
    parser.add_argument(
        "--game-dir",
        type=Path,
        default=REPOSITORY / "reference/th06-game-original/th06",
    )
    parser.add_argument(
        "--wine-prefix",
        type=Path,
        default=REPOSITORY / "reference/wine-prefixes/th06-retail",
    )
    parser.add_argument(
        "--wine", type=Path, default=Path(shutil.which("wine") or "wine")
    )
    parser.add_argument(
        "--windows-python",
        type=Path,
        default=(
            REPOSITORY / "reference/tools/windows-python-3.11.9-embed-win32/python.exe"
        ),
    )
    parser.add_argument(
        "--native-library",
        type=Path,
        default=REPOSITORY / "build/native-win32-fully-static/libth06_rl_native.dll",
    )
    parser.add_argument(
        "--score-template",
        type=Path,
        default=REPOSITORY / "reference/th06-game-original/full-unlock-score.dat",
    )
    parser.add_argument("--display", default=":97")
    parser.add_argument(
        "--corpus-root",
        type=Path,
        help="defaults to corpora/expert-replays/<source-id>",
    )
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument("--defer-corpus-compression", action="store_true")
    args = parser.parse_args(argv)
    if args.seconds < 0.0:
        parser.error("--seconds cannot be negative")
    if not args.display.startswith(":") or not args.display[1:].isdigit():
        parser.error("--display must look like :97")
    if args.corpus_root is None:
        args.corpus_root = REPOSITORY / "corpora/expert-replays" / args.source_id
    if args.artifact_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.artifact_dir = REPOSITORY / "artifacts" / f"wine-replay-{args.source_id}-{stamp}"
    args.repository = REPOSITORY
    return args


def run(args: argparse.Namespace) -> int:
    repository = args.repository.resolve()
    manifest_path = args.manifest.resolve()
    manifest = load_replay_manifest(manifest_path)
    source = selected_sources(manifest, (args.source_id,))[0]
    verified = fetch_replay(
        source,
        args.replay_root.resolve(),
        verify_only=not args.download_if_missing,
        timeout=30.0,
    )
    replay_path = Path(str(verified["path"])).resolve()
    game_dir = args.game_dir.resolve()
    prefix = args.wine_prefix.resolve()
    executable = game_dir / RETAIL_EXECUTABLE
    score = game_dir / "score.dat"
    config = game_dir / "東方紅魔郷.cfg"
    score_template = args.score_template.resolve()
    native = args.native_library.resolve()
    windows_python = args.windows_python.resolve()
    artifact_dir = args.artifact_dir.resolve()
    corpus_root = args.corpus_root.resolve()
    artifact_dir.mkdir(parents=True, exist_ok=False)
    report_path = artifact_dir / "report.json"
    trace_path = artifact_dir / "trace.jsonl"
    controller_log_path = artifact_dir / "controller.log"
    replay_slot = game_dir / "replay/th6_01.rpy"
    slot_backup = artifact_dir / "preexisting-th6_01.rpy"
    report: dict[str, Any] = {
        "schema": "th06-rl-original-wine-replay-import-v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_id": args.source_id,
        "provider": manifest["provider"],
        "provider_url": manifest["provider_url"],
        "download_url": source["download_url"],
        "page_url": source["page_url"],
        "source_claim": source["claimed_status"],
        "source_player": source["player"],
        "source_sha256": verified["sha256"],
        "source_bytes": verified["bytes"],
        "source_header": verified["header"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "artifact_dir": str(artifact_dir),
        "corpus_root": str(corpus_root),
        "wine_verification_admitted": False,
        "error": None,
    }
    host_exit_code = 78
    cleanup_errors: list[str] = []
    game_process = None
    xvfb_process = None
    prefix_owned = False
    staged = False
    controller_log = controller_log_path.open("wb")
    game_log = (artifact_dir / "game.log").open("wb")
    xvfb_log = (artifact_dir / "xvfb.log").open("wb")
    environment = os.environ.copy()
    try:
        report["repository_commit"] = _repository_commit(repository)
        report["repository_worktree_clean"] = _repository_worktree_clean(repository)
        if not report["repository_worktree_clean"]:
            raise RuntimeError("Wine replay evidence requires a clean worktree")
        for required in (
            executable,
            score_template,
            config,
            native,
            windows_python,
            replay_path,
        ):
            if not required.is_file():
                raise RuntimeError(f"required replay input is absent: {required}")
        if _sha256(executable) != RETAIL_SHA256:
            raise RuntimeError("original Japanese TH06 1.02h executable SHA mismatch")
        if _sha256(score_template) != FULL_UNLOCK_SCORE_SHA256:
            raise RuntimeError("full-unlock score template SHA mismatch")
        if _sha256(replay_path) != source["sha256"]:
            raise RuntimeError("downloaded replay changed after verification")
        report.update(
            {
                "retail_sha256": _sha256(executable),
                "score_template_sha256": _sha256(score_template),
                "native_sha256": _sha256(native),
                "windows_python_sha256": _sha256(windows_python),
            }
        )
        existing = _prefix_processes(prefix)
        if existing:
            raise RuntimeError(f"Wine prefix already has live processes: {existing}")
        prefix_owned = True
        socket = Path("/tmp/.X11-unix") / f"X{args.display[1:]}"
        if socket.exists():
            raise RuntimeError(f"X display socket already exists: {socket}")

        shutil.copy2(score_template, score)
        replay_slot.parent.mkdir(parents=True, exist_ok=True)
        if replay_slot.exists():
            shutil.copy2(replay_slot, slot_backup)
            report["preexisting_slot_sha256"] = _sha256(replay_slot)
        else:
            report["preexisting_slot_sha256"] = None
        shutil.copy2(replay_path, replay_slot)
        staged = True
        if _sha256(replay_slot) != source["sha256"]:
            raise RuntimeError("staged replay slot SHA mismatch")
        report["staged_slot"] = str(replay_slot)

        configured = subprocess.run(
            [
                sys.executable,
                str(repository / "scripts/configure_wine_retail.py"),
                str(game_dir),
                "--report",
                str(artifact_dir / "config.json"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        (artifact_dir / "config.stdout").write_text(
            configured.stdout, encoding="utf-8"
        )
        report["configured_game_config_sha256"] = _sha256(config)
        environment.update(
            {
                "WINEPREFIX": str(prefix),
                "DISPLAY": args.display,
                "LANG": "ja_JP.UTF-8",
                "LC_ALL": "ja_JP.UTF-8",
                "WINEDEBUG": "-all",
                "LP_NUM_THREADS": "1",
                "MESA_GLTHREAD": "false",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": ";".join(
                    (_windows_path(repository), _windows_path(repository / "src"))
                ),
                "WINEARCH": "win32",
                "WINEDLLOVERRIDES": "mscoree,mshtml=",
            }
        )
        version = subprocess.run(
            [str(args.wine), "--version"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        report["wine_version"] = version
        xvfb_process = subprocess.Popen(
            ["Xvfb", args.display, "-screen", "0", "1024x768x24", "-nolisten", "tcp"],
            stdin=subprocess.DEVNULL,
            stdout=xvfb_log,
            stderr=subprocess.STDOUT,
        )
        time.sleep(0.5)
        if xvfb_process.poll() is not None:
            raise RuntimeError("Xvfb exited before replay launch")
        prefix_marker = prefix / ".th06-rl-retail-ready-v1"
        if not prefix_marker.is_file():
            with (artifact_dir / "wineboot.log").open("wb") as wineboot_log:
                initialized = subprocess.run(
                    ["wineboot", "-u"],
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=wineboot_log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=180,
                )
            if initialized.returncode:
                raise RuntimeError("dedicated Wine prefix initialization failed")
            subprocess.run(
                ["wineserver", "-k"],
                env=environment,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            prefix_marker.write_text(f"{version} isolated win32 retail\n", encoding="utf-8")

        game_command = [str(args.wine), f"./{RETAIL_EXECUTABLE}"]
        report["game_host_command"] = game_command
        game_process = subprocess.Popen(
            game_command,
            cwd=game_dir,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=game_log,
            stderr=subprocess.STDOUT,
        )
        report["game_host_pid"] = game_process.pid
        time.sleep(1.0)
        gdb_result = subprocess.run(
            [
                "sudo",
                "-n",
                "gdb",
                "-q",
                "-nx",
                "-batch",
                "-p",
                str(game_process.pid),
                "-x",
                str(repository / "scripts/gdb/normalize_wine_retail_startup.py"),
            ],
            check=False,
            capture_output=True,
            timeout=60,
        )
        gdb_output = gdb_result.stdout + gdb_result.stderr
        (artifact_dir / "gdb.log").write_bytes(gdb_output)
        if STARTUP_MARKER.encode() not in gdb_output:
            raise RuntimeError(
                f"Wine startup normalization failed with GDB rc {gdb_result.returncode}"
            )
        report["gdb_normalized"] = True

        controller = [
            str(args.wine),
            _windows_path(windows_python),
            _windows_path(repository / "scripts/run_th06_replay.py"),
            "--game-dir",
            _windows_path(game_dir),
            "--game-executable-name",
            RETAIL_EXECUTABLE,
            "--native-library",
            _windows_path(native),
            "--replay-source-id",
            args.source_id,
            "--replay-sha256",
            str(source["sha256"]),
            "--expected-loadout-byte",
            str(source["header"]["shot_type_byte"]),
            "--expected-difficulty",
            str(source["header"]["difficulty_byte"]),
            "--corpus-root",
            _windows_path(corpus_root),
            "--trace",
            _windows_path(trace_path),
            "--armed",
            "--stop-game",
        ]
        if args.seconds:
            controller.extend(("--seconds", str(args.seconds)))
        if args.defer_corpus_compression:
            controller.append("--defer-corpus-compression")
        report["controller_command"] = controller
        controller_host_command = [
            sys.executable,
            str(repository / "scripts/exec_with_pty.py"),
            "--",
            *controller,
        ]
        report["controller_host_command"] = controller_host_command
        result = subprocess.run(
            controller_host_command,
            cwd=repository,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=controller_log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        report["controller_returncode"] = result.returncode
        host_exit_code = result.returncode
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        host_exit_code = 130 if isinstance(error, KeyboardInterrupt) else 78
    finally:
        try:
            _stop_process(game_process)
        except Exception as error:
            cleanup_errors.append(f"stop-game:{type(error).__name__}:{error}")
        if prefix_owned:
            environment["WINEPREFIX"] = str(prefix)
            try:
                subprocess.run(
                    ["wineserver", "-k"],
                    env=environment,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as error:
                cleanup_errors.append(
                    f"stop-wineserver:{type(error).__name__}:{error}"
                )
        try:
            _stop_process(xvfb_process)
        except Exception as error:
            cleanup_errors.append(f"stop-xvfb:{type(error).__name__}:{error}")
        if prefix_owned:
            try:
                _wait_prefix_exit(prefix)
            except Exception as error:
                cleanup_errors.append(
                    f"wait-prefix:{type(error).__name__}:{error}"
                )
        if staged:
            try:
                if slot_backup.is_file():
                    shutil.copy2(slot_backup, replay_slot)
                else:
                    replay_slot.unlink(missing_ok=True)
            except Exception as error:
                cleanup_errors.append(
                    f"restore-replay-slot:{type(error).__name__}:{error}"
                )
        controller_log.close()
        game_log.close()
        xvfb_log.close()
        completion = _controller_completion(controller_log_path)
        trace = _trace_summary(trace_path)
        audits = []
        for run_id in trace.get("run_ids", []):
            run_dir = corpus_root / run_id
            audit_path = artifact_dir / f"audit-{run_id}.json"
            entry: dict[str, Any] = {
                "run_id": run_id,
                "returncode": 2,
                "report": str(audit_path),
                "report_sha256": None,
                "error": None,
                "normalized_factual_digest": None,
            }
            try:
                audited = subprocess.run(
                    [
                        sys.executable,
                        str(repository / "scripts/audit_run.py"),
                        str(run_dir),
                        "--native-library",
                        str(native),
                        "--output",
                        str(audit_path),
                    ],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                entry["returncode"] = audited.returncode
                entry["error"] = audited.stderr[-2000:] if audited.stderr else None
                if audit_path.is_file():
                    entry["report_sha256"] = _sha256(audit_path)
                    audit_report = json.loads(audit_path.read_text(encoding="utf-8"))
                    entry["capture_mode"] = audit_report.get("capture_mode")
                    entry["physical_hits"] = audit_report.get("physical_hits")
                    entry["bomb_events"] = audit_report.get("bomb_events")
                    entry["integrity_errors"] = audit_report.get("integrity_errors")
                if audited.returncode == 0:
                    entry["normalized_factual_digest"] = normalized_factual_digest(
                        run_dir
                    )
            except Exception as error:
                entry["returncode"] = 2
                entry["error"] = f"{type(error).__name__}: {error}"
            audits.append(entry)
        report["controller_completion"] = completion
        report["trace"] = trace
        report["corpus_audits"] = audits
        report["replay_slot_staged"] = staged
        try:
            report["staged_slot_restored"] = bool(
                staged
                and (
                    _sha256(replay_slot) == report.get("preexisting_slot_sha256")
                    if replay_slot.is_file()
                    else report.get("preexisting_slot_sha256") is None
                )
            )
        except Exception as error:
            cleanup_errors.append(
                f"verify-replay-slot:{type(error).__name__}:{error}"
            )
            report["staged_slot_restored"] = False
        try:
            report["leftover_prefix_processes"] = (
                _prefix_processes(prefix) if prefix_owned else []
            )
        except Exception as error:
            cleanup_errors.append(
                f"inspect-prefix:{type(error).__name__}:{error}"
            )
            report["leftover_prefix_processes"] = ["inspection-failed"]
        report["cleanup_errors"] = cleanup_errors
        completion_run_id = str(completion.get("corpus", "")).replace(
            "\\", "/"
        ).rstrip("/").split("/")[-1]
        report["wine_verification_admitted"] = bool(
            completion.get("source_id") == args.source_id
            and completion.get("termination_reason")
            == "external-replay-route-complete"
            and completion.get("physical_hits") == 0
            and completion.get("bombs") == 0
            and trace.get("stages") == list(range(1, 7))
            and trace.get("run_ids") == [completion_run_id]
            and len(audits) == 1
            and audits[0].get("run_id") == completion_run_id
            and audits[0].get("returncode") == 0
            and audits[0].get("capture_mode") == "external-replay-passive"
            and audits[0].get("physical_hits") == 0
            and audits[0].get("bomb_events") == 0
            and audits[0].get("integrity_errors") == []
            and isinstance(audits[0].get("normalized_factual_digest"), dict)
            and report.get("controller_returncode") == 0
            and report.get("error") is None
            and report["staged_slot_restored"]
            and not report["leftover_prefix_processes"]
            and not cleanup_errors
        )
        report["authority"] = (
            "original-wine-verified-expert-occupancy"
            if report["wine_verification_admitted"]
            else "external-claim-only-or-incomplete-wine-verification"
        )
        final_exit_code = (
            0
            if report["wine_verification_admitted"]
            else host_exit_code
            if host_exit_code != 0
            else 2
        )
        report["host_exit_code"] = final_exit_code
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
    return int(report["host_exit_code"])


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
