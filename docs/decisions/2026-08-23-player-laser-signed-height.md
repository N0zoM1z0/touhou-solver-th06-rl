# Player-laser signed height is a factual source value

Status: recorder fact-domain defect fixed; fresh complete Marisa-B pair
required.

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
that an ordinary shot with negative height still fails closed. The next
falsifier is a fresh complete serial `75507` pair under the unchanged passive
replay and v3 differential gates.
