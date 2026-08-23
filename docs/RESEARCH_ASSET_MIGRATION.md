# Research asset migration

Git preserves code, source manifests, preregistrations, decisions, and the
paper. It deliberately does not preserve proprietary game files, public replay
bytes, original-Wine measurements, corpora, logs, or fitted artifacts. This
document distinguishes what can be reconstructed from what must be copied.

## Reconstructible inputs

After cloning the repository, obtain a legal copy of original Japanese TH06
1.02h as `th06.rar` and run:

```bash
scripts/bootstrap_wine_runtime.sh --archive /path/to/legally-owned/th06.rar
.venv/bin/python scripts/fetch_th06_replays.py
.venv/bin/python scripts/fetch_th06_replays.py --verify-only
```

The project does not download or redistribute TH06. The bootstrap script
hash-checks the user-supplied executable, downloads the pinned official
32-bit Python runtime from `python.org`, creates a dedicated Wine prefix, and
builds the native recorder. The accepted game and tool hashes, default ignored
paths, override flags, and smoke test are documented in
`PORTABLE_WINE_RUNTIME.md` and `WINE_RETAIL_VALIDATION.md`.

Public expert replays are reconstructible. Their exact page URLs, HTTPS
download URLs, byte counts, checksums, and header expectations are tracked in
`config/th06_expert_replays.json`; acquisition and original-Wine use are in
`REPLAY_CORPUS.md`. Do not copy an arbitrary local `.rpy` forward and assume it
is the same source: rerun `--verify-only`.

The optional reconstructed-source checkout is read-only forensic material. It
is not needed to play a replay and cannot generate a trajectory.

## Irreplaceable measurements

The following cannot be reconstructed from a replay or Git checkout and must
be copied intact to durable storage:

```text
corpora/expert-replays/<source-id>/<run-id>/
artifacts/wine-replay-<source-id>-<timestamp>/
artifacts/replay-differential-<provider-id>.json
```

Copy both playback runs and their differential report together, whether the
pair passed or failed. A lone fitted model or `.rpy` is insufficient because
neither contains the captured physical facts, audit provenance, or the
evidence needed to reproduce the paired decision. Record failed pairs as
diagnostic measurements; do not call them admitted learner data.

The boundary-confirming `75505` v17 pair is the following irreplaceable
measurement set:

```text
corpora/expert-replays/silentselene-th06-75505/20260823T092032Z-144944000/
corpora/expert-replays/silentselene-th06-75505/20260823T100127Z-620685000/
artifacts/wine-replay-silentselene-th06-75505-20260823T092025Z/
artifacts/wine-replay-silentselene-th06-75505-20260823T100121Z/
artifacts/replay-differential-75505-v17-20260823.json
```

The two Wine report SHA-256 values are respectively `9238bd79f136c9cb1a3232425621372f96c80b504b4ea7eabe74b410e1095bf2`
and `744edef717cbc995f7404790836b6f5eaa2bc81ba0ee5112d00e73a30af10e92`;
the differential SHA-256 is
`5b28a66a9372c02fc732cdcddf84f9244dd16193ab32685334b6dd1acbbdb3c1`.

The growing machine-readable inventory
`config/expert_replay_bc_admissions_v1.json` is authoritative for every
additional admitted development pair, including its relative corpus/artifact
directories, report and audit hashes, differential summary, and reproducible
feature artifact. Copy every canonical and paired raw directory named there;
the current inventory includes admitted `75505`, `75508`, and `75506` train
sources.
After restoring the named paths, verify all small provenance hashes and the
derived feature arrays with:

```bash
.venv/bin/python scripts/verify_expert_replay_bc_admissions.py
```

The current `75507` Marisa-B work is deliberately absent from that inventory,
but its failed-safe diagnosis and complete post-fix canonical candidate are
also irreplaceable original-Wine measurements. Preserve these together if the
current checkpoint is to remain resumable without repeating the first
playback:

```text
corpora/expert-replays/silentselene-th06-75507/20260823T152535Z-135196800/
artifacts/wine-replay-silentselene-th06-75507-20260823T152528Z/
corpora/expert-replays/silentselene-th06-75507/20260823T155251Z-666373000/
artifacts/wine-replay-silentselene-th06-75507-20260823T155245Z/
```

The latter run is a complete zero-HIT/Bomb Wine-verified candidate captured at
`cc935fafc6d47efc83f9875d80e2055fe21f13fd`, but it remains non-learner data
until a same-commit second playback passes the v3 differential. Its exact
report and audit hashes are recorded in
`decisions/2026-08-23-player-laser-signed-height.md`.

BC feature and fitted-model directories under
`artifacts/expert-replay-bc-v1/` are derived products. Back them up for
convenience, but they can be rebuilt only when the canonical corpus, both Wine
reports, and the differential above are present. The tracked
`config/expert_replay_bc_gate_v1.json` preserves the exact split and fit.

The stopped h12 line is no longer needed for active learning, but exact
historical reproducibility additionally requires:

```text
corpora/l2m-stage4-intention-hazard-v1/
artifacts/l2m-stage4-intention-hazard-v1/
artifacts/l2q-history-object-centered-hazard-v2/
artifacts/l2r-factual-temporal-mediator-v1/
```

The canonical L2r result is
`artifacts/l2r-factual-temporal-mediator-v1/experiment-result.json`, SHA-256
`d36a1042d0918c9533140ea8ef194cb4d92138d0475709c765861959ae4ef3e9`.
Its accepted conclusion remains in Git even if the bulky historical corpus is
archived offline.

One non-destructive example for a mounted backup destination is:

```bash
MIGRATION_ROOT=/path/to/durable/th06-rl-measurements
mkdir -p "$MIGRATION_ROOT"
rsync -a --info=progress2 corpora/ "$MIGRATION_ROOT/corpora/"
rsync -a --info=progress2 artifacts/ "$MIGRATION_ROOT/artifacts/"
```

Do not copy an active Wine prefix while processes are running. Prefer rebuilding
the prefix; preserve the legally owned game archive separately if the target
machine will not have access to it.

## Verification after restore

From the new checkout:

```bash
.venv/bin/python scripts/fetch_th06_replays.py --verify-only
.venv/bin/python -m pytest -q
./scripts/check_paper.sh
```

For each restored expert replay run, execute:

```bash
.venv/bin/python scripts/audit_run.py \
  corpora/expert-replays/<source-id>/<run-id> \
  --native-library build/native-win32-fully-static/libth06_rl_native.dll
```

Then rerun `scripts/compare_wine_replay_runs.py` on the two restored
`report.json` files. Current learner admission requires schema v17 and the v3
portable-physical/action comparison; schema-v14 through v16 playback remains
diagnostic and must be recaptured, not relabelled. If recorded absolute corpus
roots changed, pass `--left-run-dir` and `--right-run-dir` with the two restored
run directories. Preserve the original report bytes: their SHA-256 values are
inputs to the comparison result and provenance chain. Raw snapshot mismatches
are retained as forensic diagnostics and do not replace the positive portable
physical projection.

Rebuild each canonical BC feature by supplying its restored passing
differential, then run the tracked gate:

```bash
.venv/bin/python scripts/build_expert_replay_bc_features.py \
  corpora/expert-replays/<source-id>/<earlier-run-id> \
  artifacts/expert-replay-bc-v1/features/<source-id>-<earlier-run-id> \
  --admission-differential artifacts/replay-differential-<provider-id>.json

# Repeat for the six sources, then use the exact ordered command in
# docs/REPLAY_CORPUS.md.
```

No restored corpus is admitted merely because its directory exists. Manifest
shard hashes, episode linkage, passive-capture contract, HIT/Bomb conservation,
and the two-run differential must still pass.
