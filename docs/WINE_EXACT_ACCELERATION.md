# Wine timing and concurrency contract

This project does not accelerate evidence by changing TH06's clock, update
count, RNG consumers, or gameplay implementation.

## Coherent-root timing

The recorder/controller may suspend the exact process to capture one coherent
root, compute the observed shield and immutable policy result, revalidate the
same epoch, publish to the exact PID, and resume. Suspension is an atomicity
mechanism, not a simulated transition and not permission to skip updates.

`Normal speed` means that every unpaused game update is produced by unmodified
original TH06 at its ordinary timing, without frame-step acceleration,
framerate-multiplier changes, clock patches, or headless substitution. Reports
must separately include wall-time suspension/latency, missed roots, and input
delivery. A policy is not claimed portable to real-time play until its complete
capture/inference/publication path passes a predeclared deadline gate.

This resolves the former ambiguous phrase `non-suspending 60 Hz`: coherent
paused roots remain mandatory under the safety contract. The required future
gate is bounded end-to-end latency and exact input delivery at normal game
speed, not removal of the atomic capture boundary by documentation.

## Parallel Wine

An earlier serial/concurrent differential found a scheduler-sensitive
observation gap. Parallel collection is therefore disabled. The former worker,
gate, and collection implementations were removed from the active tree; Git
history preserves them only as historical diagnostics.

Parallel collection may return only after a new preregistration freezes:

- identical executable, adapter, policy, natural-RNG protocol, and audit;
- serial and isolated-worker resource contracts;
- exact factual/action digest comparison;
- unchanged acceptance criteria and fail-closed cleanup.

Any mismatch keeps all concurrent episodes out of training and promotion.
Final evaluation remains one normal-speed serial original-Wine instance.

## Evidence classes

- Suspended serial collection with coherent roots may create training corpus.
- Passive replay playback at ordinary game timing may create expert corpus.
- Offline replay of stored facts is audit/learner computation only.
- Headless, source reconstruction, ECL execution, and clock-modified runs may
  not create gameplay evidence.

No timing optimization may weaken capture, input witnessing, observed-shield
geometry, HIT/Bomb accounting, lifecycle, or dataset linkage merely to finish a
route.
