# L2q v1 pre-fit admission failure

The run started from clean preregistration commit `10fc72f`. It loaded the
exact frozen 12-train/6-development episode corpus read-only and halted before
any model fit because `require_zero_token_truncation` rejected the frozen
48-token cap. No candidate artifact or development prediction/metric was
created.

A follow-up label- and prediction-free count audit scanned all 465,320 recorder
roots in those 18 episodes. Sixty roots had more than 48 four-frame observed
primitive tokens; the maximum was 68. The one-episode pre-registration probe
had a maximum of 38 and therefore could not establish the corpus-wide cap.

Decision: retain v1 as an auditable failed admission, supersede it with L2q-v2,
and change only the token cap from 48 to 72. The zero-truncation guard remains
mandatory. The learner family, target, split, seeds, fit settings, and gates do
not change. This audit did not inspect learner labels, predictions, or
development scores.
