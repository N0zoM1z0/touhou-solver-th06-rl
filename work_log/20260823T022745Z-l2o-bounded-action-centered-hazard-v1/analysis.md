# L2o bounded action-centered hazard development result

## Immutable identity

- Repository commit: `a5f5d2eff858802dbe40cdb6be7cd2636c412fa7`
- Preregistration SHA-256:
  `ba99af14426ad4a05dca996962ba70fca443843009e5ed2e33da029167013c05`
- Experiment plan SHA-256:
  `1b7883aaf1e035871520a296eaccadaa185585a7adba5546e69c2b6383a8d9a4`
- Experiment result SHA-256:
  `cd59309a6801280666405990fa7ac563c084d4e99d1f793339f61b4747f90df8`
- Data: immutable L2m 12 complete train episodes (25,707 rows, 147
  positives) and six previously viewed development episodes (12,881 rows, 74
  positives). There was no Wine run or corpus mutation.

## Frozen question and family

L2o tested whether the h12 factual target contains a stable current-root action
deviation after removing action-independent state danger structurally:

`p(HIT_h12 | s,a) = sigmoid(v(s) + u(s,a) - mean[a' in A(s)] u(s,a'))`.

Each of eight preregistered tiny linear/ReLU-16/ReLU-32, log-score/Brier, fixed-
seed candidates fit centered, same-architecture uncentered, and state-only
variants. Only the factual uniformly assigned action received a label. Other
admissible actions supplied same-root portable features for the exact centered
mean and never a successor or outcome.

## Result

All eight centered surfaces were intrinsically bounded, had zero saturated
development rows, and passed the frozen calibration limits. Nevertheless:

- joint gate passes: **0/8**;
- candidates with the complete point/direction/randomization action-evidence
  triple: **0/8**;
- formal decision:
  `current-observation-centered-family-failed-admit-fixed-history-development`.

The closest candidates split the evidence rather than reproducing it:

- `relu16-log-s31` improved centered-minus-state Brier by
  `-4.41579e-6`, with bootstrap `[-1.95223e-5, +9.68039e-6]`, and its exact
  assignment lower-tail probability was `0.07796`; only 3/6 episode directions
  favored centered, below the frozen four-episode gate.
- `relu32-log-s31` improved the point by `-4.44020e-6` and reached 4/6 favorable
  episodes, but assignment randomization was `p=0.13343`, above the frozen
  `0.10` boundary.
- the other six candidates failed at least the centered point or assignment
  alignment boundary; four favored centered in only 2/6 episodes.

The uncentered comparator was better than centered for every candidate. Its
development Brier advantage ranged from `6.03688e-5` to `1.18414e-4`. For the
closest `relu16-log-s31` candidate, Brier was `0.00555694` uncentered,
`0.00563248` centered, and `0.00563690` state-only. This is not evidence that
the uncentered output is action value: L2n already showed that its action-
relative geometry also enriches state danger.

## Lifecycle localization

The centered nonlinear candidates repeated L2n's temporal split. For
`relu16-log-s31`, centered improved state-only by `-5.99712e-5` on the 2,578
rows where the intention ended before outcome (68/74 positives), but worsened
by `+9.48521e-6` on the 10,303 action-retained rows (6 positives). Across all
nonlinear candidates, action-retained development Brier was worse than
state-only. This is the expected signature when current-root action geometry
helps identify paths into later control dead end/HIT but does not carry a
stable immediate action deviation through the full h12 lifecycle.

## Interpretation and next boundary

L2o removes two former explanations cleanly: probability clipping and a single
underpowered architecture/loss choice. The failure is neither infrastructure,
target construction, aggregate action support, calibration, nor an unbounded
surface. It is lack of episode-stable current-observation action attribution in
this bounded finite family.

Per the preregistration, one fixed portable causal history development
experiment is now admitted. It must preserve the same factual chosen-action
h12 label and centered/uncentered/state controls, add only past captured roots
and published/executed action facts, reset at non-unit timing/lifecycle
boundaries, and remain development-only. It must not add lifecycle outcomes,
propensity, stage, boss, spell, ECL, RNG, source identity, or future facts as
features. IQL, a Wine canary, and gameplay claims remain blocked.
