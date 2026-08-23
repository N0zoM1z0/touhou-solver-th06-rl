# Start here

This file states only the current research checkpoint. Historical experiment
detail belongs in `paper/main.tex`, immutable `experiments/*.json`, and local
artifact results; do not reconstruct the active plan from old commit messages
or work-log narration.

## Read order and authority

1. `AGENTS.md` — non-negotiable project and repository rules.
2. `docs/ONLINE_OFFLINE_SAFETY_CONTRACT.md` — ownership and safety boundary.
3. `paper/README.md` and `paper/main.tex` — research questions, full evidence
   ledger, and algorithm decisions.
4. `docs/IMMUTABLE_WINE_DATA_PLANE.md` — raw and derived data authority.
5. `docs/WINE_ONLY_AUTONOMOUS_LEARNING.md` — current learner admission ladder.
6. `docs/PORTABLE_WINE_RUNTIME.md` and `docs/WINE_RETAIL_VALIDATION.md` —
   machine setup and original-retail runner.
7. `docs/WORK_LOG.md` — local operational navigation, never claim authority.

When prose and an immutable experiment disagree, the committed
preregistration plus hash-bound result wins. When an experiment result and a
safety rule disagree, the safety rule wins.

## Frozen system boundary

The active system has exactly three owned components:

1. **Wine fact recorder** — pause the exact process, capture one coherent root,
   record publication, propensity, witnessed execution, lifecycle, HIT/Bomb,
   and the factual successor, then resume. HIT never ends collection by
   default; Bomb is forbidden.
2. **Observed-hazard shield** — bounded geometry over instantiated bullets,
   lasers, and enemy bodies. It never certifies unknown future births and a
   learner can never widen its admissible set.
3. **Offline learner/export** — consume algorithm-independent complete
   episodes, derive only causal factual views, and export an immutable bounded
   scorer only after its full promotion ladder passes.

Original Japanese TH06 1.02h under Wine is the only gameplay authority. The
reconstructed source and ECL cache are forensic references, never transition
generators or actor dependencies.

## Current checkpoint

| Boundary | Current evidence | Authority |
|---|---|---|
| Retail recorder and complete routes | Passed Practice Stages 4--6 and one six-stage route; the route retained 108 HITs and zero Bomb. | E0 in `paper/main.tex` |
| Causal learner view | Exact action/propensity linkage and complete-episode HIT conservation passed. | E2/L0 |
| Parallel Wine evidence | Rejected: individually valid workers diverged at a scheduler-sensitive observation gap. Collection remains serial. | E5 |
| Randomized action exposure | Passed with uniform h12 intentions, exact assignment/override provenance, and full action support. | L2l/L2m |
| Factual risk learnability | Passed for state danger: portable current observations, history, and observed objects contain predictive HIT signal. | L2m--L2q |
| Episode-stable relative action value | Not established. L2q-v2 had zero joint passes; action gain reversed on action-retained rows. | L2q-v2 |
| Fresh confirmation / learned export / Wine canary | Not admitted. | L2q-v2 gate |
| IQL or any value learner | Blocked before fit. | L3 admission gate |

The latest result is
`artifacts/l2q-history-object-centered-hazard-v2/experiment-result.json`,
SHA-256
`9f02b9f2aac9518e9460b0d4fd731095722c75658815623992d27bfd764b280c`.
It was produced from preregistration commit
`519b3b1f6ad80cc879f65bafa566020a285c052b` and recorded in commit
`442c5c5d6947`.

The decisive result is narrower than “RL failed”:

- all three L2q candidates improved over object-ablated scalar history in four
  of six development episodes;
- all passed boundedness, calibration, zero saturation, exact centering, and
  within-root assignment alignment;
- none produced stable action gain over object-state-only;
- 66/71 history-ready positives occurred after the assigned action ended, and
  every candidate became worse on the action-retained stratum;
- uncentered models were better because their action branch could enrich state
  danger, which is not identified relative action value.

Therefore capture, action support, current observed geometry, probability
boundedness, and one small-model capacity choice are no longer the primary
open explanations. Lifecycle-mediated temporal credit is.

## Only admissible next research boundary

No follow-up experiment is currently preregistered or running. If work resumes,
the next preregistration should test one bounded factual temporal-target
factorization on the existing immutable corpus before any new collection:

- predict discrete-time factual action-end/control-dead-end hazards for the
  chosen randomized intention;
- predict physical HIT hazard by fixed factual offset;
- retain marginal physical HIT probability as the deployable risk output;
- use realized lifecycle and HIT offsets only as auxiliary labels, never actor
  inputs, rewards, alternative-action outcomes, or online shield certificates;
- keep complete-episode splits, the portable observation contract, and factual
  chosen-action labels; do not invent successors for unexecuted actions;
- predeclare the finite model family and require episode-stable incremental
  action evidence before fresh collection, export, Wine, or value learning.

This boundary may itself fail. A failure should select a new target/causal
question, not trigger an automatic encoder or optimizer sweep.

## Explicitly not active

- no additional corpus collection or parallel Wine repair;
- no scalar calibration, history-length, token-cap, pooling, seed, or generic
  MLP/RNN/object-encoder sweep;
- no IQL, CQL, critic, OPE, ensemble, MPC, active collector, or branching;
- no Wine canary or gameplay-improvement claim;
- no stage, boss, spell, ECL, RNG, coordinate, or counterexample-specific
  gameplay rule.

## Verification commands

```bash
.venv/bin/python -m pytest -q
./scripts/check_paper.sh
git status --short
```

Runtime setup and evidence commands remain in the dedicated Wine documents.
Do not copy old experiment commands into this entry point.
