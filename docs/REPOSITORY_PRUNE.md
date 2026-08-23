# Repository retirement map

The active tree contains the three owned components: original-Wine factual
capture, the observed-hazard shield, and algorithm-independent offline episode
loading. It also contains the current replay acquisition/playback boundary.
Historical preregistrations and conclusions remain, but rejected experiment
runners are not maintained as a second roadmap.

## Removed after the h12 decision

- L1 collector-imitation and L2 through L2r one-off runners, fitted-model
  implementations, diagnostics, policy wrappers, and model-specific tests;
- the h12 fixed-action-exposure policy and configuration;
- shared-host parallel Wine worker preparation, gate, and collection commands;
- the offline-RL paper/repository cache and IQL/CQL bootstrap surface;
- obsolete numerical dependencies used only by those model sweeps.

The reasons are scientific, not cosmetic. L2r closed the h12 action-ranking
question; the parallel differential failed; and value learning is not admitted.
Keeping executable entrypoints would make rejected routes look current and
would spend test and maintenance time on hypotheses no longer being tested.

Exact implementations remain recoverable from Git history at the commits that
produced their preregistrations and results. `experiments/` preserves immutable
plans, `docs/HISTORICAL_EVIDENCE.md` preserves the compact evidence chain, and
`docs/decisions/2026-08-23-h12-temporal-mediator.md` owns the final h12
decision. Do not restore an old runner merely to make a historical JSON
executable on the current branch.

## Deliberately retained

- coherent capture, exact-PID input, lifecycle, corpus, digest, and audit code;
- observed-object geometry and the bounded native shield;
- generic decision-epoch linkage and randomized-behavior provenance;
- the simple uniform shield collector as dormant data infrastructure;
- passive replay source, playback, comparison, and migration tools;
- runtime smoke and complete-route baseline paths.

The next learner should be a small new module bound to a new preregistration,
not an extension of the deleted ladder. Delete it too if its falsifiable gate
fails; preserve the result and decision rather than its active surface.
