# L2p fixed-history centered hazard development result

## Immutable identity

- Repository commit: `40324444598102bd2f6b9b17c170838e37767a86`
- Preregistration SHA-256:
  `a44a1010b8131625a8b13d258078197ea4e8b03cdc2e21c07a418f4967d4faa4`
- Experiment plan SHA-256:
  `b58610b55870386e6606cb64b7928e5f407b9398ec99e8c5c84c59c5ae366854`
- Experiment result SHA-256:
  `075520f099b1429dc6a3ff23ec5f2b64cad66adb27d5ed2830588590c1f9aea8`
- No Wine process ran and the L2m corpus was not mutated.

## History coverage

The unpadded 16-root contract retained 25,036/25,707 train rows with 141/147
positives and 12,571/12,881 development rows with 71/74 positives. Every
episode retained history-ready positives. Loss of support is therefore not the
cause of the result.

## Result

No flat/GRU candidate passed the joint temporal/action gate. The immutable
decision is `fixed-history-centered-family-failed-no-value-learning`; no model
was selected and no fresh confirmation, Wine canary, or value learner is
admitted.

The flat width-32 encoder clearly overfit. History-centered was worse than
same-row current-centered by `+7.22487e-4` Brier, favored history in 0/6
episodes, and saturated 21.33% of development rows. This rules out treating a
large flattened prefix as the answer.

GRU-16 was the closest and provides the useful boundary:

- history-centered minus current-centered Brier: `-3.79259e-5`, whole-episode
  interval `[-1.35761e-4, +6.09514e-5]`, 3/6 favorable episodes;
- history-centered minus history-state-only Brier: `-1.48601e-5`, interval
  `[-6.72247e-5, +3.28425e-5]`, 3/6 favorable episodes;
- exact within-root assignment randomization: observed `-1.48601e-5`, null
  mean `+4.10706e-5`, lower-tail `p=0.01999`;
- development Brier: history-centered `0.00548523`, current-centered
  `0.00552315`, history-state-only `0.00550009`, and history-uncentered
  `0.00546421`;
- boundedness and calibration passed with zero saturated rows.

Thus ordered scalar history contains real aggregate temporal and assignment
information, but it is not episode-stable. The first three development episodes
worsened temporal Brier by `+1.40310e-4`, `+4.91303e-5`, and `+2.02954e-5`;
the last three improved it by `-1.26673e-4`, `-2.25934e-4`, and
`-8.32596e-5`. This is too structured to call a mere optimization failure and
too heterogeneous to confirm.

GRU-32 did not repair the boundary. Seed 50 had exact assignment `p=0.02149`
but worsened temporal point Brier by `+4.53588e-5`; seed 51 was worse than both
same-row current-centered and history-state-only. Both were bounded and
calibrated.

## Lifecycle localization

GRU-16 repeated and strengthened L2o's lifecycle split. On the 2,556 rows whose
intention ended before outcome (66/71 positives), centered history improved
history-state-only by `-2.79885e-4`, favoring history in all 6/6 episodes. On
the 10,015 action-retained rows (5 positives), it worsened by `+5.27789e-5`,
favoring history in 0/6 episodes. Therefore history predicts the factual path
into later shield override/release/dead-end/HIT, but does not establish a stable
action deviation while the intention remains executable.

## Next representation boundary

Do not sweep more history lengths, seeds, epochs, losses, or generic recurrent
models. The scalar root retains only object counts, minimum clearance, and one
action endpoint. The next justified single representation addition is the
bounded observed-primitive set already captured by Wine: four-frame AABB/laser
kinematics encoded once per current group-start root, combined with the fixed
GRU-16 scalar history and scored through the same centered action head.

That experiment must compare object-full against same-architecture object-
ablated history, history-state-only, current-object, and uncentered controls.
Only the factual assigned action receives the h12 HIT label. The object set is
limited to instantiated hazards under the existing observed-shield primitive
contract; it is not a birth envelope or a counterfactual successor. If this
object addition also fails, the next decision should be target/mediator
factorization (for example factual shield override/control-dead-end auxiliary
prediction), not another generic encoder sweep. Value learning remains blocked.
