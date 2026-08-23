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

## Superseded v15 decision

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
they were to be recaptured under v15.

## Evidence state

A 30-second original-Wine v15 canary produced 1,653 eligible player links, all
bit-exact, with no counterexample or unwitnessed active link. It also parsed
the deliberately incomplete terminal record and restored the replay slot and
Wine prefix. A complete paired-playback admission gate remained separate; the
canary did not make the replay a training episode.

## Full-playback boundary

The next independent playback exposed a narrower input-phase tear. At Stage 2
frame 11409, both runs had the same player position and dense physical state,
but one root read `g_CurFrameInput=0` and the other read `0x25`. Exact retail
disassembly explains the result:

- `Supervisor::OnUpdate` calls the controller at `0x00423361` (calc priority
  0) and overwrites `g_CurFrameInput`;
- `GameManager` has not yet advanced `gameFrames`, so the prior physical root
  and completed bullet clock still look coherent;
- replay playback at `0x0042A570` (priority 5) reloads the current replay
  record before Player consumes it at priority 7.

Thus v15 proves displacement after the fact, but it does not make every
next-root input value stable enough to be a behavior-cloning target. This is a
recorder phase defect, not replay nondeterminism and not a reason to interpret
the replay file as a transition generator.

## v16 input decision

Schema v16 established the replay-input part of the boundary. While the exact PID
is paused, the recorder reads retail `g_ReplayManager` at `0x006D3F18`, follows
its current `ReplayDataInput` pointer, and requires that record's gameplay bits
to equal `g_CurFrameInput`. A mismatch is a partial input phase: resume and
retry without recording the root. The replay frame cursor, record start frame,
and input mask are retained as forensic facts. Offline decode rechecks their
agreement.

For passive replay admission, every contiguous active player link must be
bit-exact under the next-root sampled input. Prior-root fallback and unmatched
active links now reject the run. v14 and v15 replay episodes remain historical
diagnostics only and must be recaptured; they may not be relabelled offline.

## v17 completed-root extension

The first complete v16 pair later exposed a distinct time-stop boundary. The
input witness remained exact, but BulletManager's completion clock does not
advance during time stop while EnemyManager and EffectManager source state can
still mutate. v17 therefore stores only active replay roots and conserves each
omitted time-stopped interval as an observation gap. It also requires the
tracked `time_stopped_root_handling` contract at audit and learner admission.

This supersedes v16 for replay learner data without weakening its input result.
v14--v16 corpora are diagnostic only. The failure attribution and immutable
evidence hashes are in `2026-08-23-v16-paired-replay-failure.md`.
