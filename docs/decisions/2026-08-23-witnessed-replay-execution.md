# Witnessed replay execution decision

## Boundary exposed

The first complete passive playback reached all six stages with zero HIT,
Bomb, drop, or capture failure, but transition schema v14 was not admitted.
Its audit found ten links where `executed_action` had been copied from the
next-root input mask without a matching player displacement. Eight crossed
from a time-stopped root back to active play. Two lifecycle-boundary links
moved bit-exactly under the prior witnessed mask because TH06 updated the
next-root mask after Player movement.

The same run also showed that Wine's controller PTY can hard-wrap one
completion record. The physical episode was complete, but the host parser
failed to recognize the wrapped line.

## Decision

Transition schema v15 keeps the action facts distinct:

- `sampled_action` is the input mask witnessed at the next completed root;
- `executed_action` is named only when one contiguous, active, non-paused
  player displacement is float32-bit-exact under the next witnessed mask or,
  at the observed lifecycle boundary, the prior witnessed mask;
- paused, gapped, inactive, menu, or unmatched links record no executed
  action instead of asserting delivery.

The audit independently recomputes this witness and rejects disagreement.
The host parser removes PTY control codes and hard wraps before parsing its
machine completion record. Frame and transition schema v14 remain readable
for archaeology but replay episodes recorded under v14 are not learner input;
they must be recaptured under v15.

## Evidence state

A 30-second original-Wine v15 canary produced 1,653 eligible player links, all
bit-exact, with no counterexample or unwitnessed active link. It also parsed
the deliberately incomplete terminal record and restored the replay slot and
Wine prefix. Complete repeated-playback digest admission remains a separate
pending gate; the canary does not make the replay a training episode.
