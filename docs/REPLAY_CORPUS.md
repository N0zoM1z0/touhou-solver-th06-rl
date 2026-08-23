# Expert replay acquisition and Wine verification

This document makes the external expert-replay workflow reproducible after a
clone or machine migration. Replay bytes and recorded corpora remain ignored;
the repo tracks their sources, metadata, hashes, downloader, validation logic,
and original-Wine admission procedure.

## Data role

A public `.rpy` is a third-party input program plus an external claim. It is
not a trajectory, reward, NMNB result, or trusted label for this project until
original Japanese TH06 1.02h under Wine plays it to completion and the passive
recorder verifies the resulting physical facts.

An admitted replay episode may support recurrent behavior cloning, route-memory
priors, event prediction, and no-hit occupancy. It has no randomized behavior
propensity and cannot provide alternate-action outcomes, OPE, or value-learning
targets. Replay playback is not DAgger because no expert is queried on
learner-induced states.

The raw schema currently carries `behavior_probability = 1.0` because that
field is structurally required for every frame. Passive replay metadata marks
it as a schema placeholder, not a known causal propensity; learners must not
reinterpret it as randomized action support.

## Where the files come from

The initial finite source set comes from the public
[Silent Selene TH06 scoreboard](https://www.silentselene.net/replays/th06) and
its public newline-JSON index:

```text
https://www.silentselene.net/replays/th06/json
```

`config/th06_expert_replays.json` records twelve full-game Lunatic files across
at least six players and all four shot types. Each public comment explicitly
claims LNN/LNNFS or no-miss/no-bomb completion. The tracked row contains:

- provider replay ID, page URL, and direct HTTPS download URL;
- player, shot type, score, upload date, and the public claim;
- exact byte count and SHA-256 fixed on 2026-08-23;
- expected `T6RP`, retail version `0x0102`, shot-type, Lunatic, checksum, and
  six-stage header properties.

TH06 replay header byte 6 is a combined loadout value, despite the historical
`shot_type_byte` field name: `character * 2 + shot_type` maps `0..3` to
Reimu-A, Reimu-B, Marisa-A, and Marisa-B. Live capture stores the two binary
runtime fields separately and checks their recombination against the raw
header byte. The defect and its failed-safe Marisa discovery are recorded in
[`decisions/2026-08-23-replay-loadout-scope.md`](decisions/2026-08-23-replay-loadout-scope.md).

The manifest says `external-claim-only-until-original-wine-verification` on
purpose. Website comments are discovery metadata, not scientific authority.

## Download or rebuild after migration

From the repository root:

```bash
.venv/bin/python scripts/fetch_th06_replays.py
```

The default ignored destination is:

```text
reference/replays/th06/silentselene/<provider-id>.rpy
```

Verify an existing local reconstruction without network writes:

```bash
.venv/bin/python scripts/fetch_th06_replays.py --verify-only
```

Fetch or verify a finite subset:

```bash
.venv/bin/python scripts/fetch_th06_replays.py \
  --source-id silentselene-th06-62089 \
  --source-id silentselene-th06-75508
```

The fetcher downloads atomically, refuses non-HTTPS URLs, checks the tracked
byte count and SHA-256, deobfuscates only enough to validate the original TH06
container checksum and header, and rejects a non-Lunatic or non-six-stage
file. It deliberately does not turn embedded replay inputs into learner rows.

If a provider changes bytes at the same URL, verification fails. Investigate
and add a new manifest identity; never update a digest silently.

## How original TH06 sees a replay

TH06 reads numbered replay slots from its game directory:

```text
<game-dir>/replay/th6_01.rpy
...
<game-dir>/replay/th6_15.rpy
```

The automated passive runner owns one declared slot for the duration of a
trial, backs up any prior file into the ignored run artifact, copies the
hash-verified source into that slot, launches the Windows game detached from a
PTY, selects `Replay` and Stage 1 using menu-only control, records battle facts
without publishing movement, then restores the exact prior slot during
cleanup. Never leave an unknown replay overwriting a user's slot.

After the one-time setup in `docs/PORTABLE_WINE_RUNTIME.md`, verify and capture
one source at normal speed with:

```bash
.venv/bin/python scripts/run_wine_replay.py \
  silentselene-th06-75508 \
  --download-if-missing
```

Useful explicit path overrides are:

```bash
.venv/bin/python scripts/run_wine_replay.py \
  silentselene-th06-75508 \
  --game-dir /path/to/original/th06 \
  --wine-prefix /path/to/isolated/wine-prefix \
  --replay-root /path/to/reconstructed/replays \
  --corpus-root /path/to/durable/expert-corpus
```

The host script refuses a dirty worktree or shared live Wine prefix. It checks
the manifest and original executable, resets the known retail configuration,
backs up `th6_01.rpy`, launches only the game without a PTY, runs the separate
Windows passive recorder, audits the completed corpus, stops the exact process
tree, and restores or removes the temporary slot. Its ignored artifact
contains `report.json`, capture/audit reports, and logs. Admission is recorded
as `original-wine-verified-expert-occupancy` only if all six stages, zero HIT,
zero Bomb, corpus integrity, cleanup, and return-code checks pass.

Repeat the same command into a new artifact directory before learner use. Then
compare the two ignored reports mechanically:

```bash
.venv/bin/python scripts/compare_wine_replay_runs.py \
  artifacts/wine-replay-silentselene-th06-75508-<first>/report.json \
  artifacts/wine-replay-silentselene-th06-75508-<second>/report.json \
  --output artifacts/replay-differential-75508.json
```

The v16/v2 comparison failed as recorded in
`decisions/2026-08-23-v16-paired-replay-failure.md`; those episodes are
diagnostic and not learner input. The current v17/v3 comparison requires two
distinct physical episode IDs; equal replay,
manifest, code, executable, recorder, configured-game, Windows-Python, and Wine
identities; shared roots in all six stages; at least 99% shared-root coverage
relative to the smaller stream; at least 98% shared action-change coverage;
and zero portable-physical or action-witness mismatch on every shared root.
The positive physical projection contains player state, instantiated bullets,
lasers and lethal enemy bodies, player attacks, items, resources, and lifecycle
facts. Raw ECL/source records, addresses, RNG, replay identity, and capture
scheduling are never actor fields; their normalized snapshot differences are
reported separately as forensic diagnostics. Exact whole-stream digest
equality is also diagnostic because asynchronous capture can omit different
frames. An omitted frame remains a gap and is never copied from the other run.

The preregistered fresh v17 pair for `silentselene-th06-75505` passed this
unchanged gate. It shared 80,760 roots (99.9802% of the smaller stream) and
8,891 action changes (99.9663%), with zero portable-physical and zero
action-witness mismatch across all six stages. Its two forensic mismatches
were confined to `raw_enemy_records.data`. The accepted evidence hashes and
decision are in `decisions/2026-08-23-v17-paired-replay-pass.md`.

Replay learner data requires frame and transition schema v17. At every active
root,
the paused recorder follows retail `g_ReplayManager`'s current input record and
requires its gameplay bits to equal `g_CurFrameInput`; a priority-0 controller
overwrite is resumed and retried. The next-root mask is stored as
`sampled_action`; `executed_action` additionally requires a bit-exact active
player successor under that mask. Prior-mask fallback, paused/gapped links, and
unmatched motion are not causal replay action evidence.

Player-owned attack geometry remains a source fact, not a derived positive
AABB. In particular, type-3 Marisa-B laser `half_height` is signed and can
cross zero while the source slot remains fired; ordinary shot types retain the
positive-size validity check. The source diagnosis and complete post-fix Wine
result are recorded in
[`decisions/2026-08-23-player-laser-signed-height.md`](decisions/2026-08-23-player-laser-signed-height.md).

Time-stopped roots are not stored. Player and BulletManager return while time
is stopped, so the priority-11 BulletManager clock cannot distinguish a sample
taken before versus after priority-9 EnemyManager and priority-10 EffectManager.
The next active root retains the elapsed game-frame gap; no hidden root or
intermediate action is reconstructed. Schema-v14 through v16 playback
directories must be recaptured rather than relabelled offline.

Manual playback remains diagnostic only. To inspect manually, copy one
verified local file to an unused numbered slot, start original TH06 1.02h under
the ordinary Wine setup, choose Replay, choose that slot, and choose Stage 1.
Do not use thprac, REA, translated/static patches, headless execution, or a
modified executable to create evidence.

## Original-Wine admission gate

For each replay digest, the passive runner must establish:

1. exact original executable and adapter provenance;
2. source manifest identity and pre/post replay-file SHA-256;
3. in-game replay mode and Stage 1 start;
4. witnessed replay input from TH06, with no controller battle publication;
5. active completed-root capture with time-stopped intervals retained only as
   explicit observation gaps;
6. complete six-stage lifecycle and natural replay terminal;
7. zero physical HIT and zero Bomb in captured facts;
8. no capture, storage, action-authority, or cleanup failure;
9. exact restoration of the replay slot and release of all menu input;
10. a second playback passing the fixed shared-root/action-change differential
   before training use.

A desync, HIT, Bomb, version rejection, missing stage, manual intervention, or
infra failure rejects that playback. It does not justify editing the trajectory
or relabelling the public claim.

To reconstruct downloads on another machine, only the repository and network
are needed. Admitted corpora and Wine reports are original measurements and
cannot be reconstructed from `.rpy` bytes alone; copy their complete ignored
run directories to durable storage before migration. Preserve at least:

```text
corpora/expert-replays/<source-id>/<run-id>/
artifacts/wine-replay-<source-id>-<timestamp>/
```

After copying, rerun `scripts/audit_run.py` on every corpus run and compare the
source/manifest/report SHA-256 values. Never copy a lone model artifact without
its raw corpus and provenance report. The broader rebuild-versus-backup
checklist is in `RESEARCH_ASSET_MIGRATION.md`.

## Corpus grouping and splits

The raw playback episode records replay source ID and digest as provenance, not
as actor input. Derived expert splits group by complete replay digest and
player; evaluation should also hold out shot type or report it explicitly when
testing transfer. Embedded RNG may be retained for forensic grouping but is
never an actor feature.

One replay can demonstrate a route at one embedded RNG realization. It cannot
measure natural-RNG NMNB probability. Multiple players, routes, shot types, and
replay seeds are required to distinguish imitation from memorization.

## From an admitted pair to the BC gate

The remaining development sources are fixed before capture. Downloading is
cheap and reproducible; Wine measurement is serial. Run each listed source
twice, never concurrently:

```bash
.venv/bin/python scripts/fetch_th06_replays.py \
  --source-id silentselene-th06-75508 \
  --source-id silentselene-th06-75506 \
  --source-id silentselene-th06-75507 \
  --source-id silentselene-th06-62089 \
  --source-id silentselene-th06-78068

for SOURCE_ID in \
  silentselene-th06-75508 \
  silentselene-th06-75506 \
  silentselene-th06-75507 \
  silentselene-th06-62089 \
  silentselene-th06-78068
do
  .venv/bin/python scripts/run_wine_replay.py "$SOURCE_ID"
  .venv/bin/python scripts/run_wine_replay.py "$SOURCE_ID"
done
```

For each source, pass the earlier report on the left and later report on the
right to `scripts/compare_wine_replay_runs.py`. A failed pair stops that source;
do not search for a favorable pair or substitute a reserve validation replay.

The formal feature builder consumes the earlier, left-hand corpus run and the
passing differential together. It refuses a lone episode. Keep comparator
arguments in capture order, then run:

```bash
.venv/bin/python scripts/build_expert_replay_bc_features.py \
  corpora/expert-replays/<source-id>/<earlier-run-id> \
  artifacts/expert-replay-bc-v1/features/<source-id>-<earlier-run-id> \
  --admission-differential artifacts/replay-differential-<provider-id>.json \
  --canonical-side left
```

The ignored artifact contains 285 portable current-root features, the current
witnessed action, the next witnessed and physically executed action, and causal
segment IDs. It drops links across observation gaps, lifecycle changes, or
unwitnessed execution. It stores no stage, frame, ECL/source, RNG, replay/run
identity, or future fact as a model input. The second playback remains paired
admission evidence and is never added as a duplicate learner episode.

The exact source order, split, finite model family, seeds, stopping rule, and
acceptance test are tracked in `config/expert_replay_bc_gate_v1.json`. After
building all six development artifacts, run the formal fit in that order:

```bash
.venv/bin/python scripts/run_expert_replay_bc.py \
  --train-feature artifacts/expert-replay-bc-v1/features/silentselene-th06-75505-<run> \
  --train-feature artifacts/expert-replay-bc-v1/features/silentselene-th06-75508-<run> \
  --train-feature artifacts/expert-replay-bc-v1/features/silentselene-th06-75506-<run> \
  --train-feature artifacts/expert-replay-bc-v1/features/silentselene-th06-75507-<run> \
  --validation-feature artifacts/expert-replay-bc-v1/features/silentselene-th06-62089-<run> \
  --validation-feature artifacts/expert-replay-bc-v1/features/silentselene-th06-78068-<run> \
  --output-dir artifacts/expert-replay-bc-v1/development-gate
```

The runner refuses a dirty repository, an unpaired feature artifact, player or
replay leakage, a different split, or changed hyperparameters. `--development-smoke`
permits pipeline debugging but stamps the result ineligible for evidence.

`config/expert_replay_bc_admissions_v1.json` records the exact portable
inventory as collection proceeds. It currently binds the admitted `75505`
Reimu-B, `75508` Reimu-A, and `75506` Marisa-A train pairs and their derived
feature manifests. It contains relative paths only, so it doubles as the
restore checklist.

## Current acquisition checkpoint

This table is the resumable state, not an alternative admission authority:

| Source | Frozen role | Current state |
|---|---|---|
| `75505` Reimu-B | train | pair admitted; canonical feature built |
| `75508` Reimu-A | train | pair admitted; canonical feature built |
| `75506` Marisa-A | train | pair admitted; canonical feature built |
| `75507` Marisa-B | train | one complete post-fix candidate; no pair, differential, or feature |
| `62089` Reimu-B | development validation | not captured for this gate |
| `78068` Marisa-B | development validation | not captured for this gate |

The reserve confirmation sources `78561` and `78699` remain untouched. No BC
fit has started.

The `75507` candidate is
`20260823T155251Z-666373000`, captured at exact repository commit
`cc935fafc6d47efc83f9875d80e2055fe21f13fd`; its report is
`artifacts/wine-replay-silentselene-th06-75507-20260823T155245Z/report.json`.
The report and audit hashes are in the signed-height decision above. Since the
v3 comparator requires equal capture repository commits, the fastest valid
resume is a second serial playback from a clean checkout of that exact commit.
After returning to this branch, compare the candidate on the left and the new
report on the right:

```bash
.venv/bin/python scripts/compare_wine_replay_runs.py \
  artifacts/wine-replay-silentselene-th06-75507-20260823T155245Z/report.json \
  artifacts/wine-replay-silentselene-th06-75507-<second>/report.json \
  --output artifacts/replay-differential-75507-v17.json
```

If reproducing the old commit is undesirable, collect two wholly fresh runs at
one later clean commit and leave the current candidate as diagnostic evidence.
Never weaken repository-identity equality or select a favorable pair. Only
after a passing differential may the earlier run feed the feature-builder
command above and be added to the tracked admissions inventory.
