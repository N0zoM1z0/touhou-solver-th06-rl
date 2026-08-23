# Decision: freeze the minimal cross-player expert-replay BC gate

## Question

Does a short, bounded history of portable physical Wine facts contain enough
signal to predict an expert's next witnessed movement/focus action on complete
replays from players absent from training?

This is a representation and action-abstraction question. It is not an
offline-RL experiment and does not estimate the effect of an unexecuted action.

## Why this experiment

The h12 temporal factorization closed the old relative-action route. The fresh
v17 paired replay established that passive original-Wine playback can supply
repeatable portable physical roots and factual next actions. The fastest useful
next test is therefore supervised imitation with controls that expose the most
likely false successes: action imbalance, key persistence, action-only lease
history, and current-root physics without memory.

The feature artifact is schema v2. It accepts only a schema-v17 complete
zero-HIT/zero-Bomb episode and hash-binds it to a passing v3 two-playback
differential. The comparator's left, earlier serial capture is the one
canonical learner episode; the second playback is admission evidence, not a
duplicate training example.

## Frozen boundary

`config/expert_replay_bc_gate_v1.json` is the machine-checked
preregistration. Training uses SOC replays covering all four shot types.
Development validation holds out both replay and player: Cactu Reimu-B and
KPnyanko Marisa-B. Two other players remain untouched for a possible later
confirmation. A 64-root causal window never crosses a lifecycle or observation
gap and predicts only the next witnessed, physically executed Wine action.

The finite comparison is:

1. global action frequency;
2. smoothed current-action transition probabilities;
3. action-history GRU;
4. current-physics MLP;
5. physical-history GRU.

On every held-out complete episode, the median-seed physical-history GRU must
have strictly lower all-root NLL and action-change-only NLL than every control.
Rows are never pooled to rescue an episode failure. The fit stops at the fixed
epoch count; validation does not select a checkpoint or hyperparameter.

## Interpretation and stop rule

A pass says only that this portable representation and bounded history contain
cross-player expert next-action signal on the two declared combinations. It
does not authorize online control, export, value learning, OPE, or an NMNB
claim. One frozen candidate would next face the untouched complete-episode
confirmation sources.

A failure ends this representation/history candidate without tuning on the
held-out episodes. Markov dominance points to lease/action abstraction;
action-history dominance rejects added physical signal; current-physics
dominance rejects the history claim. An asymmetric player failure rejects the
stated cross-player claim. The next decision must address that measured
failure, not expand the model family automatically.
