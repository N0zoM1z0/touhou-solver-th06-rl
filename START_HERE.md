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
6. `paper/main.tex` — concise research argument and evidence synthesis.
7. `docs/HISTORICAL_EVIDENCE.md` and `experiments/` — historical evidence and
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

## Active research boundary

Exactly one learner experiment is active: a preregistered factual temporal
mediator factorization on the existing immutable h12 corpus.

It compares:

- an identical-encoder marginal HIT-only model;
- a model with auxiliary action-end, control-dead-end, and offset-HIT hazards;
- an action-ablated state-only control.

Future realized mediators are labels only. A pass requires improved marginal
HIT proper score and episode-stable centered action increment. Auxiliary
accuracy alone is not a pass. Failure retires h12 action ranking rather than
starting another generic model sweep.

No new randomized collection, export, Wine canary, IQL, CQL, OPE, ensemble,
MPC, learned dynamics, or branching is admitted by this experiment alone.

## Next data program

After the temporal decision, verified expert replay is the next broad
learnability baseline. Public `.rpy` files are downloaded reproducibly but are
not trusted as trajectories until original Japanese TH06 1.02h under Wine
plays each file to completion while the passive recorder verifies version,
HIT, Bomb, lifecycle, and digest.

Replay supports recurrent behavior cloning and no-hit occupancy. It has no
randomized propensity and cannot provide counterfactual action effects or
offline-RL value targets.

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
