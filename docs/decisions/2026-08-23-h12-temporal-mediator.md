# Decision: stop h12 action ranking

Date: 2026-08-23  
Status: accepted research decision  
Experiment: `l2r-factual-temporal-mediator-v1`

## Question

Could a right-censored factual factorization of action-end,
control-dead-end, and physical-HIT hazards recover an episode-stable relative
effect of the randomized h12 intention regime? Realized future events were
labels only; the actor-side inputs remained causal physical history.

The experiment was committed before fitting. Its preregistration SHA-256 is
`30112a0ca0309d5965e51682ecc76134bbc245cc5c673070d4c0cef36e29058b`.
The local hash-bound result SHA-256 is
`d36a1042d0918c9533140ea8ef194cb4d92138d0475709c765861959ae4ef3e9`.
The committed implementation is recoverable from Git commit `52f8e3c`; it was
removed from the active tree after this decision rather than maintained as a
live experiment route.

## Decision evidence

The factorized model improved marginal HIT Brier score over the otherwise
matched primary-only model by `0.00045193`; the episode bootstrap 95% interval
for candidate minus baseline was `[-0.00070579, -0.00019490]`, with five of six
development episodes favoring factorization. Temporal event structure is
therefore useful for representing state danger.

The factorized model improved the state-only control by only `0.00002030` in
Brier score. The episode bootstrap interval
`[-0.00012837, 0.00010726]` crossed zero and two of six episodes became worse.
This is not strong or independent evidence of episode-stable relative action
value. In addition, 940 of 12,571 predictions were at the preregistered
probability boundary (`7.48%` versus an allowed `0.1%`), so the bounded-output
gate failed. These six episodes had already been viewed and are development,
not confirmation, evidence.

The immutable result therefore records
`temporal-mediator-development-gate-failed-stop-h12-action-ranking`.

## Consequences

- Retire h12 fixed-direction action ranking as an active learner route.
- Retain factual lifecycle hazards as diagnostic or auxiliary state targets.
- Do not tune the probability bound, threshold, width, seed, or loss after
  seeing this result.
- Do not collect fresh confirmation, export this model, run a Wine canary, or
  admit IQL, CQL, OPE, ensembles, MPC, or branching from this evidence.
- Move the next broad learnability question to verified expert-replay
  recurrent behavior cloning, using portable physical history and
  complete-episode splits.
- Revisit the action unit only if expert imitation evidence isolates a generic
  action-horizon mismatch. Any replacement must be a small observable-event
  option, never a stage, spell, frame, coordinate, ECL, or replay-specific
  route rule.

This result rejects one representation/target/action interface. It does not
show that reinforcement learning, sequence learning, or the retained recorder
and shield are invalid.
