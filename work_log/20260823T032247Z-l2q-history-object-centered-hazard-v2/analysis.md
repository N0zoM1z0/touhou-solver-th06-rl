# L2q-v2 bounded history/object centered hazard result

## Evidence identity

- Preregistration commit: `519b3b1f6ad80cc879f65bafa566020a285c052b`
- Preregistration SHA-256:
  `e1edad0bb5640ef186f3090f528f3f89be5ccffe51b3cd59e54a424816097207`
- Result SHA-256:
  `9f02b9f2aac9518e9460b0d4fd731095722c75658815623992d27bfd764b280c`
- Corpus: the immutable L2m 12-train/6-development complete episodes; no
  Wine run or corpus mutation.
- Retained train: 25,036/25,707 rows, 141/147 positives, maximum 48 tokens.
- Retained development: 12,571/12,881 rows, 71/74 positives, maximum 52
  tokens.
- The corrected 72-token cap truncated zero learning rows.

The v1 attempt at commit `10fc72f` halted before fit because its 48-token cap
truncated source facts. Its separate analysis records the label-free all-root
audit and the v2 correction.

## Formal outcome

The immutable decision is
`history-object-centered-family-failed-no-value-learning`: zero of three
candidates passed the joint development gate. No candidate is selected for
fresh confirmation; online Wine, a canary, and value learning remain blocked.

| candidate | object delta / favorable | action delta / favorable | temporal delta / favorable | assignment p | centered Brier | uncentered Brier |
|---|---:|---:|---:|---:|---:|---:|
| object16-s70 | -4.0007e-5 / 4/6 | -2.9710e-5 / 3/6 | -3.1266e-5 / 4/6 | 0.00750 | 0.00537696 | 0.00531029 |
| object32-s70 | -3.8094e-5 / 4/6 | -5.1256e-6 / 2/6 | -1.0305e-4 / 5/6 | 0.03148 | 0.00536865 | 0.00529173 |
| object32-s71 | -2.2659e-5 / 4/6 | +7.8581e-6 / 3/6 | +8.8876e-6 / 2/6 | 0.09845 | 0.00550227 | 0.00548596 |

All three candidates passed object gain, exact assignment alignment,
calibration, intrinsic boundedness, zero saturation, and numerical centering.
All three failed the action-gain episode-direction gate. The bootstrap
intervals for both object and action deltas crossed zero. Calibration-in-the-
large ranged from -0.000788 to -0.000257, ECE from 0.00101 to 0.00177, and no
candidate saturated a development row.

## Loss and lifecycle decomposition

The object set contains learnable incremental state information: every width
and seed improved object-full over the exact object-ablated scalar-history
control in 4/6 episodes. Capacity 16 to 32 did not change that conclusion.
History was also useful for two seeds (4/6 and 5/6 temporal directions).

The centered action head did not generalize as an episode-stable action value.
On train, centered minus object-state-only Brier was approximately -2.35e-4,
-2.59e-4, and -2.67e-4 for the three candidates. On development it shrank to
-2.97e-5, -5.13e-6, and +7.86e-6. This train/development collapse is much
larger than the persistent object-ablation improvement and is consistent with
episode-specific action tie-breaking rather than missing state capacity.

Lifecycle localization repeats and strengthens L2p's boundary:

| candidate | action-ended rows / positives | ended action delta / favorable | action-retained rows / positives | retained action delta / favorable |
|---|---:|---:|---:|---:|
| object16-s70 | 2,556 / 66 | -4.9439e-4 / 6/6 | 10,015 / 5 | +8.8884e-5 / 1/6 |
| object32-s70 | 2,556 / 66 | -1.9775e-4 / 3/6 | 10,015 / 5 | +4.4035e-5 / 1/6 |
| object32-s71 | 2,556 / 66 | -1.8524e-4 / 4/6 | 10,015 / 5 | +5.7141e-5 / 1/6 |

Thus 66/71 history-ready development positives occur after the randomized
intention has already ceased to be the executed action. Every candidate loses
on the much larger action-retained stratum. The source L2m/L2n factual
diagnosis independently recorded that all 74 original development positives
occur after a control dead end, and HIT offsets span roots 3--11. Exact
assignment randomization can therefore detect aggregate action alignment even
while complete-episode action gains remain localized to a later mediator path.

The uncentered model beat the centered model for every candidate by
1.63e-5--7.69e-5 development Brier. This is not evidence that centering should
be removed: it shows that the action branch can enrich the state-danger score
when left unidentified. Centering is doing its intended job by preventing that
state gain from being mislabeled as relative action value.

## Research decision

L2q rules out the simple claim that scalar history failed only because it
lacked current instantiated geometry. The bounded object set is useful for
state danger, but current h12 chosen-action HIT attribution is dominated by
post-assignment lifecycle mediation and does not generalize across episodes.
More widths, seeds, pooling rules, token caps, generic object encoders, history
lengths, or immediate IQL are not justified.

The next experiment, if started later, should be separately preregistered as a
factual temporal-target/mediator factorization. A bounded shared encoder could
predict the factual chosen action's discrete-time action-end/control-dead-end
hazard and multi-offset physical-HIT hazard as auxiliary heads while retaining
the marginal physical HIT probability as the deployable output. Realized
future lifecycle facts must remain labels only, never actor inputs, rewards, or
online certificates. This is a recommendation only; no L2r work starts in this
session.
