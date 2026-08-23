# Start here

This file is the shortest current checkpoint. Do not reconstruct the active
research program from old experiment names, one-off scripts, or commit order.

## Read order

1. `AGENTS.md` — environment, safety, learning, and repository invariants.
2. `docs/ONLINE_OFFLINE_SAFETY_CONTRACT.md` — component ownership and online
   claim boundary.
3. `docs/RESEARCH_PROGRAM.md` — current problem definition, research
   questions, decisions, and stop rules.
4. `docs/IMMUTABLE_WINE_DATA_PLANE.md` — raw and derived data authority.
5. `docs/REPLAY_CORPUS.md` — reproducible external-replay acquisition and
   original-Wine verification.
6. `docs/RESEARCH_ASSET_MIGRATION.md` — which ignored inputs can be rebuilt
   and which original measurements must be backed up.
7. `paper/main.tex` — concise research argument and evidence synthesis.
8. `docs/HISTORICAL_EVIDENCE.md` and `experiments/` — historical evidence and
   immutable preregistrations, not active commands.

Safety rules outrank experiment prose. A committed preregistration plus its
hash-bound result outranks retrospective numeric narration.

## Current conclusion

The recorder, observed-hazard shield, immutable factual corpus, and causal
action/propensity linkage are retained. No learned policy has run online, so
the evidence does not say that reinforcement learning failed.

The rejected assumption is that the h12 fixed-direction classifier is a
mandatory bridge to value learning. On the frozen corpus its 221 HIT positives
all follow a control dead end before the last offset, while 38,323 rows without
a dead end contain no positive. Existing models learned state danger but did
not establish episode-stable relative action value.

The h12 assignment is a randomized dynamic intention regime, not a one-frame
primitive. Action end, override, and dead end are post-assignment mediators.
The action-retained stratum is diagnostic and not a causal veto.

## Current research boundary

The preregistered factual temporal mediator experiment is complete and failed
its overall gate. Factorization improved marginal state-danger prediction, but
the relative-action comparison was not episode-stable and the probability
surface violated its frozen saturation bound. The accepted decision is to stop
h12 action ranking, not to retune it. See
`docs/decisions/2026-08-23-h12-temporal-mediator.md`.

No learned export, Wine canary, IQL, CQL, OPE, ensemble, MPC, learned dynamics,
new randomized collection, or branching is admitted by that result.

## Next data program

Verified expert replay is now the active data boundary. Public `.rpy` files are
downloaded reproducibly but are not trusted as trajectories until original
Japanese TH06 1.02h under Wine plays each file to completion while the passive
recorder verifies version, HIT, Bomb, lifecycle, and digest. The first v16 pair
passed coverage and action checks but exposed two time-stopped roots for which
the BulletManager clock could not witness calc completion. That gate is
rejected, not relabelled. Schema v17 omits such roots as explicit observation
gaps and compares a positive portable-physical projection while retaining raw
source/RNG differences as forensic diagnostics. A wholly fresh pair of
`silentselene-th06-75505` passed the unchanged replacement gate: 99.9802%
shared-root coverage, 99.9663% shared action-change coverage, and zero
portable-physical or action-witness mismatch. Its two forensic differences
were confined to raw enemy-source records and remain forbidden actor facts.

Replay supports recurrent behavior cloning and no-hit occupancy. It has no
randomized propensity and cannot provide counterfactual action effects or
offline-RL value targets. The minimal whole-episode recurrent behavior-cloning
gate is frozen in `config/expert_replay_bc_gate_v1.json`; serial acquisition of
its cross-player/all-shot episodes is now the active work. Its feature artifact
must be hash-bound to a passing two-playback differential. Parallel collection,
value learning, export, and Wine control remain blocked.

The portable admissions inventory now contains three of the four frozen SOC
training episodes: Reimu-B `75505`, Reimu-A `75508`, and Marisa-A `75506`.
All-shot acquisition then exposed a recorder fact-domain assumption rather
than a replay or learner failure: a fired Marisa-B type-3 laser can retain zero
and negative source height while its orb interpolates above the playfield. The
source-backed signed-height fix passed one complete audited `75507` playback
at capture commit `cc935fa`, including the formerly rejected state. That run is
an unpaired canonical candidate, not learner data. Resume with a second clean
playback at that exact capture commit (or replace it with a wholly fresh pair
at one later commit), then run the unchanged differential and feature gate.
The fixed BC fit remains blocked until `75507` and both declared validation
episodes are pair-admitted.

## Goal hierarchy

- hard validity: original Wine, complete route, zero Bomb, passing infra;
- engineering milestone: one independently verified NMNB route;
- scientific metric: `P(complete route with zero HIT)` on fresh predeclared
  natural-RNG episodes with uncertainty;
- early surrogate: expected complete-route physical HIT count;
- diagnostics: temporal event prediction and pre-first-HIT survival.

Expected HIT reduction is not reported as NMNB-probability improvement.

## Verification

```bash
.venv/bin/python -m pytest -q
./scripts/check_paper.sh
git status --short
```
