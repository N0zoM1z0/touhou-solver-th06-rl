# Decision: reject the v16 paired replay gate result

Date: 2026-08-23  
Status: accepted research decision  
Component: Wine fact recorder

## Question and fixed evidence

Could two complete normal-speed playbacks of Silent Selene replay `75508` in
original Japanese TH06 1.02h under Wine pass the committed v16 shared-root
gate?

The two independently completed and audited physical episodes were
`20260823T072604Z-339251000` and `20260823T080919Z-279199200`, both recorded at
repository commit `9a1bfbcec053f9da14a7886ac3276509a4546de8`. Their ignored Wine report
SHA-256 values are respectively
`ac2d9b9356de3a6fe9853da3691720dca673789961d6c25a41b65f4690a5542a` and
`80f73af048086bf78473203c5830ebcf8972054ef8cbb539f5d67119b1091eda`.
The failed differential artifact has SHA-256
`6a9fce2cfa4bb68b8e394c2837077b5492919ecc811d22c40f4f49fac29e15b2`.

Both episodes completed all six stages with zero HIT, zero Bomb, zero audit
error, no prior-input fallback, no unwitnessed active link, and bit-exact
player-successor parity. They shared 87,211 roots, or 99.985% of the smaller
stream, and 10,017 action changes, or 99.980% of the smaller observed change
set. All shared replay action witnesses agreed. The committed gate nevertheless
failed because two shared raw snapshots differed.

## Attribution

Both counterexamples occurred while `time_stopped=true`:

- Stage 5 frame 14,262 differed only in one occupied `raw_enemy_records`
  source record. Its ANM, ECL, and movement state was one EnemyManager update
  apart; both learner-visible lethal-enemy sets were empty and every other
  compared field agreed.
- Stage 5 frame 14,519 differed only in `rng_seed` and `rng_generation`; all
  observed player, hazard, resource, and action facts agreed.

This exposes two separate mistakes in the v16/v2 boundary. First, the recorder
used BulletManager's priority-11 timer as its calc-completion witness, but
BulletManager and Player return without updating during time stop while
EnemyManager at priority 9 and EffectManager at priority 10 can still mutate
source state. A paused time-stopped sample therefore cannot distinguish the
middle from the end of that calc. Second, the comparator called the entire raw
snapshot a physical observation even though the repository contract already
classifies raw ECL/source records and RNG as optional forensic facts forbidden
to the actor.

The defect belongs to the Wine fact recorder and its admission view. It is not
replay-action nondeterminism, a shield counterexample, or learner evidence.

## Decision and next boundary

- Reject the v16/v2 result. Do not admit either episode to behavior cloning and
  do not reinterpret the failed artifact as a pass.
- Preserve both corpora and reports as diagnostic measurements.
- Omit time-stopped roots from passive replay learner episodes. Their absence
  remains an explicit factual observation gap; no intermediate transition or
  action is reconstructed.
- Replace the comparator's exclusion-by-accident with an explicit, versioned
  portable-physical projection. Report full raw-snapshot differences as
  forensic diagnostics, but never expose source/ECL/RNG fields to the actor.
- Bump the passive replay frame/transition schema and require the new handling
  contract in audit and dataset admission.
- Commit the corrected criterion before running a wholly fresh serial pair.
  The viewed `75508` pair cannot confirm its own post-diagnostic replacement.
- Keep recurrent BC, parallel replay collection, and richer learning blocked
  until the fresh pair passes without changing the criterion.
