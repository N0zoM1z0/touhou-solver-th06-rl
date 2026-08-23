# Player-laser signed height is a factual source value

Status: recorder fact-domain defect fixed and validated by one complete
original-Wine Marisa-B playback; paired learner admission remains pending.

## Observation and attribution

The first clean original-Wine capture of `silentselene-th06-75507` stopped
fail-closed after 53,599 valid roots, during Stage 5:

- artifact: `artifacts/wine-replay-silentselene-th06-75507-20260823T152528Z`;
- run: `20260823T152535Z-135196800`;
- report SHA-256:
  `1e06640a8658a6e74685af997e8d88fa7ed987a1996539613c18993d6b7a1883`;
- audit SHA-256:
  `acba99f243a296fae197ee127eeee56e41d844635c6085e7e8e9f99e2f549582`;
- termination: eight persistent `invalid player bullet state at slot 5`
  rejections;
- zero HIT and Bomb, clean worker cleanup and replay-slot restoration;
- incomplete-route audit rejection, so the run is not learner evidence.

This belongs to the Wine fact recorder. It is not a replay-quality, learner,
shield, or gameplay failure.

## Source-backed diagnosis

The last valid roots contain the two active Marisa-B type-3 laser slots. As
the player reaches the top boundary while the orbs interpolate between focus
states, slot 5 reaches source `position_y=-1` and stored `half_height=2`.

The read-only TH06 reference explains the next boundary exactly
(`../th06/src/Player.cpp`): orb y is player y plus a focus-dependent vertical
offset; `Player::UpdatePlayerBullets` assigns a type-3 laser's position from
that orb, divides its y by two, then assigns `size.y = position.y * 2` before
applying vertical velocity. Consequently the live source size passes through
zero and becomes negative while the slot remains fired. TH06's collision code
consumes this signed size directly through `ZunVec3::SetVecCorners`.

The recorder incorrectly imposed positive AABB geometry on every player-owned
shot. This assumption had not been exercised by Reimu or Marisa-A occupancy.

## Decision

Preserve finite, bounded signed `size_y` for source bullet type 3 and serialize
its signed half-height unchanged. Continue requiring positive width for every
shot and positive height for ordinary bullet types 0--2. Do not omit the laser,
take an absolute value, or fabricate normalized collision geometry: all three
would weaken exact attack-state capture. Improve rejection diagnostics to
print the raw state, type, position, size, velocity, damage, and timers.

A focused decoder regression covers zero and negative type-3 height and proves
that an ordinary shot with negative height still fails closed.

## Post-fix original-Wine result

One clean serial playback at capture commit
`cc935fafc6d47efc83f9875d80e2055fe21f13fd` completed the entire replay and
passed the existing audit without weakening its criterion:

- artifact: `artifacts/wine-replay-silentselene-th06-75507-20260823T155245Z`;
- run: `20260823T155251Z-666373000`;
- report SHA-256:
  `b0d6dbf327f698f2ea7ad6a7a0c606a3f689e47267e490357d38d7f0f59ff4b3`;
- audit SHA-256:
  `d33df70bbbf041f27b20c3fd2a96745246aaa723384f9d70cc8ec329323b3f1d`;
- 80,794 frames and 80,793 transitions across Stages 1--6, with zero physical
  HIT, zero Bomb, and zero integrity error;
- 80,614 eligible active successor links were float32-bit-exact, with zero
  mismatch, prior-input fallback, or unwitnessed active link; 179 links were
  retained as explicit observation gaps;
- normalized factual digest:
  `02dbd596897e5dc016abeaa6a12d216fe4eb0352f52f3a1a966b8e036591206d`;
- natural `external-replay-route-complete` termination, restored replay slot,
  empty cleanup error list, and no leftover Wine-prefix process.

The saved facts directly cross the old rejection boundary. At Stage 5 frame
1674 both active type-3 slots retain signed half-height `0`; frames 1675 and
1676 retain `-2` and `-4`; the slots then naturally deactivate at frame 1677.
The complete result therefore validates the recorder-domain correction for
this playback. It does not by itself establish two-playback reproducibility.

## Remaining gate

`75507` is not in `config/expert_replay_bc_admissions_v1.json`, and no feature
artifact may be built from this run yet. Learner admission still requires a
second independent serial playback, the unchanged v3 differential, and a
canonical feature artifact bound to that passing differential.

The comparator requires equal capture repository commits. Because the next
documentation commit occurs after this measurement, a future second playback
must either use a clean checkout of the exact capture commit above or replace
this candidate with a wholly fresh two-run pair at one later clean commit.
Do not loosen repository-identity equality to save a playback.
