# Start here

Read in this order:

1. `AGENTS.md` — non-negotiable project rules;
2. `paper/main.tex` — research questions, method, and experiment ledger;
3. `docs/ONLINE_OFFLINE_SAFETY_CONTRACT.md` — exact responsibility boundary;
4. `docs/IMMUTABLE_WINE_DATA_PLANE.md` — reusable factual episode contract;
5. `docs/PORTABLE_WINE_RUNTIME.md` — machine-independent Wine setup;
6. `docs/WINE_RETAIL_VALIDATION.md` — original-game runner details.
7. `docs/WORK_LOG.md` — ignored operational experiment narration.

E0 is complete at commit
`af9900524520b72934a4c55e2f44118f88094633`: Practice Stages 4--6 and one
natural-RNG six-stage Lunatic route all completed and passed their factual
audits. The full route retained 108 HITs and zero Bomb.

E2/L0 is complete at commit
`2818861f4079bebfbd8443638ed0cb34236bd5e0`: the causal decision-epoch
builder, current-observation feature parity, masked linear BC fixture, and
immutable exporter passed the repository test suite. Read-only replay of the
canonical E0 Practice Stage 4 episode conserved all 18 HITs across 24,385
decision epochs; the complete E0 route conserved all 108 HITs across 126,468
decision epochs. Excluded rows and HITs remain explicit.

Current checkpoint:

1. keep the audited E0 recorder/shield and corpus schema frozen;
2. retain the negative fixed-seed serial/parallel differential from commit
   `76782a4f37e0d12a9a2384561b53e68ceaf998ae`: every run passed its own audit,
   but exact factual/HIT equality failed, so no parallel pool is admitted;
3. retain the completed negative E3/L1 result from commit
   `559572a8f3699c06eb41080e6061e579a1156c33`: all 12 serial Stage 4 episodes
   passed on their first attempt, but the current-observation BC passed the
   held-out NLL criterion and failed the frozen calibration criterion;
4. retain the read-only L1 diagnosis: train and validation are both strongly
   under-confident, the frozen train gradient remains 19.1% of its initial
   norm, portable roots reproduce the reactive baseline exactly, and a real
   floating ECE-bin defect is far too small to change the negative decision;
5. retain the completed inconclusive offline L1b convergence follow-up from
   commit `7285ee76fe36eda1470844b3635eaddd64292d23`. It reused the exact L1
   corpus and split and improved every held-out score, but exhausted 2,000
   updates at gradient ratio 0.0196 rather than the frozen 0.01 threshold;
6. retain the completed negative offline L1c timebox extension from commit
   `171d92b95c55331ab23bec73226b6b81de6f64cf`. It changed only the maximum
   update count, reached the same train-only 0.01 gradient-ratio criterion at
   update 4,631, passed held-out NLL, and failed the unchanged calibration gate;
7. retain the completed read-only L1c residual diagnosis from commit
   `a4e8232fbae5e3c4df9ecb8d7a787c5138d54e32`. A train-only global scale
   failed the calibration limit, current features reconstructed the reactive
   collector exactly, and the frozen linear model reproduced only 66--67% of
   its choices; the selected ablation is one small current-observation MLP;
8. retain the completed negative offline L1d experiment from commit
   `c96845952572f41f4c263706fe76548b6927df7e`. The fixed 114--32--18 ReLU
   MLP converged at update 3,121 and decisively improved held-out NLL over
   converged L1c, but validation ECE 0.076007 failed the unchanged 0.028732
   bound. Its decision is `stop-l1d-small-current-observation-mlp`; no Wine
   canary or value learning is admitted. Do not post-hoc add temperature,
   history, auxiliary targets, IQL, object encoders, or Wine to this result.
9. retain the completed offline-only target-contract diagnosis from commit
   `b12efebd995832fd68669af163255419cd517dc7`. Every recorded propensity
   exactly matched the declared mixture. Sampled-label noise, 500 more hard
   updates, and use of the full propensity target did not meet their frozen
   explanatory thresholds. Current features reconstruct the collector exactly,
   but L1d reproduced only 74.9% of its validation actions and nearly failed
   the rare focused/lexical tie stages. The selected next experiment is one
   structured current-observation scorer; no history, Wine, or value learning
   is admitted.
10. retain the completed inconclusive L1e fit from commit
    `ec24e8ad05a6e25513ad0468e22bb53617ebc338`. The seven-parameter shared
    action score exhausted 10,000 updates at gradient ratio 0.011684 rather
    than 0.01. It was also worse than L1d: validation KL 0.986686, reactive
    agreement 65.5%, and zero focused/lexical final-tie agreement. Its formal
    decision is `inconclusive-l1e-shared-action-optimization-not-converged`;
    no Wine canary is admitted. Do not extend or repair it post hoc.
11. retain the completed positive offline L2 factual-probe pilot run at commit
    `2c2af520b041804cf3a4036adc4d8fd0c3fe4175`. It reused the immutable L1
    8/4 whole-episode split and ran no Wine. On 94,162 held-out roots,
    published and first executed actions agreed exactly and the executed-action
    delta-x/delta-y MSE was 0.00732 times the global comparator. HIT had
    insufficient support at 1 and 4 frames but passed the complete-episode
    Brier gate at 16 and 64 frames; observed-shield contraction passed at all
    four horizons. The decision is
    `proceed-current-observation-factual-signal`. This is predictive
    representation evidence only: it admits neither history nor a deployable
    policy, value learner, Wine canary, or gameplay claim.
12. retain the completed positive-but-weak L2b attribution run at commit
    `3e01cfd4c8cc0a255f9ff0209da32c21ae291d14`. Removing exactly the nine
    action-relative features showed incremental full-model HIT Brier signal at
    16 frames with interval `[-5.95e-5, -4.68e-7]`, but not at 64 frames, whose
    interval crossed zero. The full model was less calibrated than state-only
    at both HIT horizons. Action-relative shield-contraction signal was robust
    at all four horizons and in every validation episode. The decision is
    `proceed-action-relative-current-root-signal`, but these were reused
    validation episodes: this is attribution, not independent confirmation,
    causal action value, or permission for Wine, history, or IQL.
13. retain the completed L2c support/lifecycle diagnosis recorded at commit
    `c17839cbaed0643e567193ee8dc2e630931b70cf`. It reproduced the source
    scores exactly, localized the old h16 increment to baseline-equal rows,
    retained a favorable pre-first-HIT point direction, and froze a fresh
    confirmation. It fit no model and admitted no history or value learner.
14. retain the completed L2d fresh confirmation recorded at commit
    `c2d285a47c56e5dae0278fc837585394481f070b`. All eight new serial Stage 4
    episodes passed on attempt one,
    retained 91 physical HITs and zero Bomb, and independently reproduced the
    h16 full-versus-state Brier increment in all eight episode directions. The
    known-nonbaseline point gate passed weakly, the pre-first-HIT gate passed,
    and calibration readiness failed. Its decision is
    `confirm-predictive-signal-calibration-not-ready`.
15. retain the completed negative offline L2e calibration experiment run at
    commit `9004e387249f1a1b3a2c2c92e3da05333a470733`. A train-only
    two-parameter Platt surface converged, reproduced the L2d source scores
    exactly, and passed the frozen calibration limits, but worsened Brier
    against both uncalibrated full and state-only. It also reversed the
    nonbaseline and pre-first-HIT point deltas. Its decision is
    `reject-train-only-platt-calibration`; no fresh confirmation, policy,
    history, or value learning is admitted.
16. retain the completed negative-but-informative offline L2f experiment run at
    commit `7289949466c4ce38b3f1b43d853fa4bd72e3d02d`. The direct 64-tree,
    depth-3 action-conditioned h16 model improved reused-L2d Brier from
    `0.00551139` to `0.00480785` and beat its same-architecture state-only
    ablation at `0.00500959`; both complete-episode intervals were wholly
    favorable and calibration readiness passed. The frozen joint gate still
    rejected it: the comparator had an invalidly clipping raw surface, the
    nonbaseline interval narrowly crossed zero, and pre-first-HIT directions
    were heterogeneous. No fresh confirmation or Wine run occurred.
17. retain the completed negative offline L2g experiment run at commit
    `adb355875a0c008fc057881bad2c7f99e08e4302`. Exact bounded
    uniform-shield target weighting passed its recorder contract but did not
    improve target-weighted Brier over frozen L2f and did not stabilize the
    overall, low-propensity, nonbaseline, or pre-first-HIT action increments.
    The full raw surface also clipped 13.53% of evaluation rows. Its decision is
    `reject-weighted-h16-hazard`; action-measure mismatch is rejected as the
    primary L2f root cause. No fresh confirmation or Wine run occurred.
18. retain the completed negative offline L2h experiment run at commit
    `bbf6e81a3203fb00443060a215949a37fdb13352`. Its exact unit-frame 16-root
    portable history improved reused-L2d point Brier to `0.00479407` from
    same-row current-only `0.00483026`, and current action fields beat their
    history-preserving ablation in all eight episode directions. The temporal
    interval crossed zero with only five favorable episodes, however, while
    low-propensity, nonbaseline, and pre-first-HIT action intervals also crossed
    zero and the full raw surface clipped 2.43% of rows. Its decision is
    `reject-fixed-history-h16-hazard`; no fresh confirmation or Wine run
    occurred.
19. retain the completed negative L2i experiment run at commit
    `b8344f60e3d0d654e1bc23b2108cf4ea7231cd9a`. Its cap-48 primitive
    contract, zero truncation, 8,929-parameter export bound, 0.388 ms scorer
    p99, and overall action ablation passed. Object-full evaluation Brier
    `0.00473906` was worse than scalar-only `0.00468783`; the object interval
    crossed zero with five favorable episodes. Low-propensity, nonbaseline,
    and pre-first-HIT action deltas reversed with only two favorable episodes.
    The full sigmoid surface saturated 65.05% of rows and underpredicted event
    rate by `0.003094`. Its decision is
    `reject-observed-primitive-set-h16-hazard`; no fresh confirmation, Wine,
    policy, or value fit occurred.
20. retain the completed negative-but-diagnostic L2j experiment run at commit
    `90d3988f565c9d3972b433a392f4f0b7ca17e11a`. It retained the exact L2i
    data, tokens, architecture, initialization, minibatch order, optimizer,
    epochs, comparators, and evaluation gates, changing only direct sigmoid
    Brier to unweighted BCE-with-logits. Object-full Brier improved from frozen
    L2i `0.00473906` to `0.00464423`, but only five episode directions were
    favorable; object-full remained worse than scalar-only at `0.00463179`.
    Low-propensity, nonbaseline, pre-first-HIT, calibration, and raw-saturation
    gates failed. Its immutable decision is
    `reject-logscore-observed-primitive-h16-hazard`; no fresh confirmation,
    Wine, policy, or value fit occurred. BCE nevertheless reduced saturated
    positives from 89 to one, confirming vanishing rare-positive gradients as
    a real but partial L2i failure mechanism.
21. retain the read-only L2j action/target-alignment diagnosis. On 188,791
    reused evaluation rows, the current action had median run length one frame
    and changed on frame two in 74.46% of rows, while first h16 HIT had median
    offset 11. Of 1,085 positive rows, 1,079 (99.45%) hit only after the
    initial action stopped. For low-propensity rows the action changed on frame
    two in 91.97% and 157/158 positives hit after it stopped; known-nonbaseline
    was 91.71% and 170/172. The old h16 target is therefore a valid factual
    behavior-continuation risk label but not a supported current-action value.
    Stop architecture, loss, calibration, history, and weighting sweeps on this
    action-conditioned label. The next research boundary is a separately
    preregistered fixed-short-exposure collection feasibility test that keeps
    rechecking the observed shield and records exact conditional propensities
    and overrides; it is not yet authorized until that contract is frozen.
22. retain the completed L2k collection-only experiment in
    `experiments/l2k-stage4-action-exposure-v1.json`. A read-only sizing audit
    on all eight L2d episodes found action-weighted factual-mask persistence of
    97.57%, 93.62%, and 87.43% over 2, 4, and 8 policy roots respectively, so
    L2k fixes the smallest material intervention at four roots. At each group
    start it samples uniformly over the current observed-shield set; later
    roots retain that intention only while it remains currently admissible,
    otherwise publishing the current reactive baseline. The controller still
    recomputes and replays the shield every root. An unsafe input already in
    the bounded pickup lease remains a fail-closed control dead-end, never a
    claimed override. Frame/transition v14 records group, step, intended
    action, initial assignment propensity/distribution, and override reason;
    the loader retains exact v13 compatibility. Two fixed serial complete
    Stage 4 episodes finished on attempt one with 18 and 12 physical HITs and
    zero Bomb. Both passed infrastructure admission. The frozen as-run result
    rejected only because its auditor misclassified five declared control-
    dead-end lifecycle interruptions as unexplained; that result remains
    immutable. A separately stored bounded erratum changed no threshold or
    factual metric and made all seven gates pass: 12,936 eligible groups,
    645--815 assignments per action, 93.68% no-override and four-action
    execution, 0.217% control dead ends, and 92 h16-positive starts. This
    admits pilot-train use and selects only a separately frozen stateful
    serial-versus-parallel differential; it does not select a model, value
    learner, learned policy, or gameplay claim.
23. retain the read-only E5/L2k boundary diagnosis and the completed L2l pilot
    in `experiments/l2l-stage4-action-exposure-v1.json`. The old E5
    serial/concurrent traces first differ at a schedule-dependent two-frame
    observation gap after 1,011/1,017 exact transitions; the controller's
    frame-poll-to-`NtSuspendProcess` window has no root handshake. Parallel
    collection remains rejected, and L2l stays serial. The four-root L2k
    intention-to-treat target has only 4 positives among 12,948 accepted
    examples; strict complete-execution HIT support is zero. Read-only upper-
    bound event counts at 4/8/12/16 roots were 4/17/21/22, while 12/16-root
    factual shield-mask persistence was 82.42%/78.13%. L2l changed
    only exposure and target horizon to 12 roots, retaining the same shield,
    assignment, override, lifecycle, recorder, and two-episode serial pilot.
    Its label is physical HIT within 12 unit-frame transitions and before a
    new randomized assignment. Both serial episodes completed on attempt one
    with 19 and 23 HITs and zero Bomb. All seven gates passed: 4,227 eligible
    complete groups, 207--266 assignments per action, 80.65% no-override and
    full 12-root execution, 0.338% control dead ends, and 31 accepted h12 HIT
    positives. All positives followed a recorded control dead-end mediator;
    this is valid intention-to-treat support, not proof of direct action-value
    discrimination. No model ran. The result selects only a separately frozen
    serial training collection with a complete-episode split.
24. retain the completed frozen L2m collection/fit in
    `experiments/l2m-stage4-intention-hazard-v1.json`. It collects sixteen new
    serial complete Stage 4 episodes with ten train and six untouched
    validation slots; the two L2l pilots join train only. The sole learner is a
    paired depth-3, 64-round direct-Brier regressor over the same portable
    group-start features, once with randomized-action geometry and once with
    only the six state features. There is no class weighting, fit sweep,
    history, object encoder, calibration transform, or validation-driven
    change. Collection support must pass before the single fit; the fit is
    serialized before validation learner rows are loaded. Selection requires
    complete-episode Brier intervals against both state-only and the train-
    prevalence constant, at least five of six favorable action-ablation episode
    directions, fixed calibration/raw-bound gates, and the frozen split support.
    All sixteen new episodes completed on attempt one with 293 total physical
    HITs, zero Bomb, and zero infrastructure failure. Collection and every
    split-support gate passed: the final 12/6 train/validation inventory has
    25,707/12,881 rows and 147/74 positives. The full model beat the frozen
    train-prevalence constant on held-out Brier with episode-bootstrap interval
    `[-0.00045904, -0.00011629]`, confirming learnable factual h12 HIT risk.
    It did not establish incremental action value: full-minus-state-only Brier
    was `-0.00005011` with interval `[-0.00012341, +0.00001216]`, and only
    three of six episodes favored full. Its raw surface also clipped 13.94% of
    validation rows against the frozen 0.1% limit. The immutable decision is
    `reject-h12-action-intention-hazard`; no export, Wine canary, value learner,
    or gameplay claim is admitted. The next boundary is read-only conditional
    action-support/lifecycle/loss decomposition on this inventory, not IQL.
25. run only the frozen post-hoc L2n diagnosis in
    `experiments/l2n-intention-boundary-diagnosis-v1.json`. It reuses the
    immutable L2m 12/6 train/validation inventories and frozen fit without a
    new model or Wine run. Its three outputs are exact admissible-set support,
    factual action-release/override/control-dead-end/HIT timing with frozen
    full-minus-state loss, and 5,000 held-out action reassignments drawn
    uniformly from each row's recorded observed-shield set. Alternative
    actions are evaluated only as portable current-root features; no successor
    is generated. Because L2m validation is already unblinded, L2n is
    descriptive and cannot promote a candidate. Source reproduction at
    `1e-12` is mandatory; otherwise it stops without interpretation. L2n
    completed with zero reproduction error. Multi-action support covered
    12,872/12,881 validation rows and all 74 positives, so singleton support is
    not the cause. Clipping changed the action delta by only `-3.33e-7`.
    Instead, 68/74 positives occurred after the intended action ended and
    57/74 occurred four or five roots after control dead end. Uniform exact-set
    reassignment placed the realized action delta at descriptive lower-tail
    `p=0.06179`: weak alignment, not stable evidence. The result selects only a
    separately frozen bounded action-centered hazard hypothesis that separates
    state risk from mean-zero admissible-set action deviation. It does not
    admit IQL, history, export, a Wine canary, or a gameplay claim.
26. run the finite offline L2o development family frozen in
    `experiments/l2o-bounded-action-centered-hazard-v1.json`. It reuses the
    immutable L2m train split and treats the already viewed six validation
    episodes explicitly as development, never confirmation. Every candidate
    fits the same three intrinsically bounded sigmoid variants: state danger
    `v(s)`, uncentered `v(s)+u(s,a)`, and centered
    `v(s)+u(s,a)-mean_{a' in A(s)}u(s,a')`. Only the factual uniformly assigned
    action receives the h12 physical-HIT label. Other actions in the exact
    recorded shield set contribute portable same-root features to the centered
    mean and never receive a successor, reward, or label. The finite family is
    eight tiny linear/ReLU-16/ReLU-32, log-score/Brier, paired-seed candidates;
    there is no validation early stopping or open-ended sweep. A joint pass may
    only freeze one complete learner specification for fresh complete-episode
    confirmation. Action evidence with failed probability gates retains the
    current-observation hypothesis; absence of action evidence across the
    frozen family admits one fixed-history development experiment. L2o never
    runs Wine and cannot admit export, a canary, IQL, value learning, or a
    gameplay claim. L2o completed at commit
    `a5f5d2eff858802dbe40cdb6be7cd2636c412fa7`. All eight surfaces were
    bounded, unsaturated, and within the calibration limits, but no candidate
    passed the joint action-evidence gate. The closest log-score candidates
    split the evidence: ReLU-16 seed 31 had point delta `-4.42e-6` and
    randomization `p=0.07796` but only 3/6 favorable episodes; ReLU-32 seed 31
    reached 4/6 with point `-4.44e-6` but `p=0.13343`. Every uncentered
    comparator beat its centered pair, consistent with L2n's state-enrichment
    confound rather than stable action value. Centered gains remained localized
    to action-ended rows and reversed on action-retained rows. The immutable
    decision admits one fixed portable-history development experiment, not a
    ninth current-observation model, Wine canary, or value learner.
27. run the finite L2p history development family frozen in
    `experiments/l2p-fixed-history-centered-hazard-v1.json`. It adds exactly
    sixteen factual portable decision roots before each randomized h12 group
    start. A prefix is unpadded and admitted only when every root is consecutive,
    learning-eligible, one game frame, HIT-free, and its published input equals
    witnessed execution; otherwise the target row is dropped. The current
    label and action surface are unchanged from L2o. The four candidates are a
    flat width-32 encoder, GRU-16, and GRU-32 at two seeds, all unweighted log-
    score and at most 12,000 parameters. Every candidate pairs history-centered,
    history-uncentered, history-state-only, current-centered, and current-state-
    only controls. Selection requires both temporal gain over same-row current
    centered and action gain over history-state-only, at least four of six
    favorable complete episodes for each, exact assignment randomization
    `p<=0.10`, and the prior calibration/boundedness gates. The already viewed
    six episodes remain development-only. A pass can freeze one candidate for
    fresh confirmation; failure blocks value learning and does not authorize a
    post-hoc history-length sweep. L2p completed at commit
    `40324444598102bd2f6b9b17c170838e37767a86` with zero joint passes. GRU-16
    was the closest: temporal/action point deltas were `-3.79e-5`/`-1.49e-5`
    and exact assignment `p=0.01999`, but each comparison favored history in
    only 3/6 episodes. Its gain was `-2.80e-4` on action-ended rows in all six
    episodes and reversed to `+5.28e-5` on action-retained rows in 0/6. The
    flat encoder saturated 21.33% and was temporally worse in 0/6; both GRU-32
    candidates also failed. The immutable decision is
    `fixed-history-centered-family-failed-no-value-learning`. More scalar-
    history/seed/loss sweeps are stopped. The next justified representation
    addition is the bounded current-root observed-primitive set paired with the
    fixed GRU-16 history and exact object-ablated controls.
28. run the finite L2q representation family frozen in
    `experiments/l2q-history-object-centered-hazard-v2.json`. It retains L2p's
    exact unpadded 16-root GRU-16 history and factual h12 label, then adds only
    the current paused root's already-instantiated four-frame AABB/laser
    projections. A shared ReLU token MLP followed by masked mean, max, and log-
    count pooling produces one action-independent bounded context; each current
    admissible action is then scored and exactly mean-centered. The initial v1
    preregistration halted before fitting because its 48-token cap truncated
    source facts: an all-root read-only audit found 60/465,320 roots above 48
    and a maximum of 68. V2 changes only the cap to 72; it must truncate zero
    source facts. Three candidates test object widths 16
    and 32 plus a second width-32 seed, all at most 20,000 parameters. Every
    candidate shares initialization and minibatch order across history-object-
    centered, object-ablated scalar-history, object-state-only, current-object,
    and uncentered controls. Selection requires object gain and action gain in
    at least 4/6 complete development episodes, exact assignment randomization
    `p<=0.10`, and unchanged calibration, saturation, and centering limits.
    Synthetic held-out recovery and one real-episode loader probe passed before
    preregistration; they establish implementation sanity only. The six reused
    episodes remain unblinded development. A pass can only freeze a candidate
    for fresh confirmation. Failure stops generic representation sweeps and
    points to a separately preregistered factual target/mediator test; neither
    outcome admits Wine or value learning directly. L2q-v2 completed from
    preregistration commit `519b3b1f6ad80cc879f65bafa566020a285c052b`
    with zero joint passes and immutable result SHA-256
    `9f02b9f2aac9518e9460b0d4fd731095722c75658815623992d27bfd764b280c`.
    All three candidates passed object gain at 4/6 episode directions, exact
    assignment alignment (`p=0.00750`, `0.03148`, `0.09845`), calibration,
    boundedness, and zero saturation. All failed episode-stable action gain
    (3/6, 2/6, 3/6). For object16, action gain was `-4.94e-4` on 2,556 action-
    ended rows with 66/71 positives and 6/6 favorable, but reversed to
    `+8.89e-5` on 10,015 action-retained rows with only five positives and 1/6
    favorable. Both object32 seeds repeated the retained-row reversal.
    Uncentered comparators also beat every centered pair, showing that objects
    primarily enrich state danger rather than stable relative action value.
    The formal decision is
    `history-object-centered-family-failed-no-value-learning`. More generic
    representation sweeps are stopped; the next justified hypothesis is a
    separately preregistered factual discrete-time action-end/control-dead-end
    and HIT-offset target factorization, with realized lifecycle facts kept as
    training labels only. No such follow-up is active yet.

Multiple preregistered research fits have completed, but none passed its
promotion gate or is an authorized learned candidate. No learned policy has
been run online. A complete route with many HITs is still a successful
infrastructure baseline when the factual and control contracts pass.

The research goal is complete-route Lunatic NMNB probability. The first value
optimization target is expected undiscounted physical HIT count over complete
episodes; it is a dense surrogate and is not claimed equivalent to the goal
metric. The completed current-observation BC improved held-out action NLL over
action frequency but failed calibration. The bounded diagnosis attributes the
first unresolved boundary to optimization convergence rather than missing
capture or validation drift. L1b then improved validation NLL from 2.014976 to
1.720755 and ECE from 0.124251 to 0.055148, but its gradient ratio 0.0196 did
not reach the frozen 0.01 convergence requirement. The result is inconclusive;
L1c then reached that train-only criterion at update 4,631 and improved
validation NLL to 1.691664, but its ECE was 0.059713 against the unchanged
0.028732 limit. Insufficient optimization time is no longer a sufficient
explanation. The linear current-observation candidate is rejected under the
joint gate; short history and offline value learning remain blocked pending a
single-variable representation experiment. The read-only residual diagnosis
then rejected a global scale as sufficient on train, proved that current
features exactly determine the reactive collector, and selected one small
current-observation MLP. No scaled validation distribution was inspected.
L1d then showed that the fixed nonlinear representation materially improves
held-out NLL, accuracy, and Brier over converged L1c, but its train and
validation ECE remained high and the joint supervised gate failed. This exact
MLP is rejected as an online candidate; the result neither demonstrates a
need for history nor admits a Wine canary or value learning. The subsequent
target-contract diagnosis verified every captured behavior distribution
exactly. Against that exact distribution L1d still had validation KL 0.563604
and calibration error 0.077039. Five hundred more hard-target updates reduced
train KL by only 0.009951, while the paired full-propensity target gained only
0.001338 nat over the hard target. The frozen selection rule therefore assigns
the failure to the flat model's inductive bias and selects a shared
action-conditioned current-observation scorer. Future probability gates should
use the captured full distribution and a proper score directly; this
prospective correction does not revise any negative L1--L1d decision.
The frozen L1e ablation was the smallest test of this attribution: one shared
linear scorer sees only seven action-relative facts already derivable from the
114-vector. It has no hidden layer, history, auxiliary head, value target, or
new data. It did not converge and missed every representation gate, performing
worse than L1d on train and validation. Its negative stationary, focused, and
lexical weights expose the deeper mismatch: a global additive score cannot
apply lower lexicographic priorities only inside their rare higher-field tie
strata. The behavior distribution and reactive winner are already exactly
known from capture and portable current features. They should remain data-plane
controls rather than forcing a sequence of larger BC models. The next bounded
question is factual action/execution and HIT-risk learnability, not another
collector-imitation architecture.
The completed factual-probe pilot is the smallest executable form of that
question. Its immediate movement label comes from the first contiguous raw
Wine transition and its witnessed `executed_action`, not from an aggregated
decision interval. Its risk labels use fixed game-frame windows and factual
`life_lost` outcomes only. The successful current-root probe shows that a
portable transparent vector contains held-out factual risk signal. It does not
show that current observation is sufficient for optimal control or that the
action features, rather than state features, cause the improvement. The next
bounded work should decompose calibration, lifecycle/support, and incremental
action signal before selecting one confirmatory risk model. History, an object
encoder, IQL, and Wine evaluation remain unadmitted.
That decomposition and fresh confirmation are now complete. Fresh episodes
confirmed the h16 incremental predictive signal, including the frozen weak
nonbaseline point and pre-first-HIT boundaries, but failed calibration
readiness. The first train-only probability-surface test then showed that a
global monotone Platt mapping can repair calibration-in-the-large and ECE while
simultaneously destroying the Brier advantage. Scalar calibration of the
frozen ridge score is therefore rejected. The first aligned direct probability
model established that the nonlinear hazard family is learnable: it strongly
improved Brier, ranking, calibration, and the overall action-relative ablation.
Its formal gate nevertheless failed on the low-propensity/nonbaseline and
pre-first-HIT boundaries. Propensity stratification localized the missing
action increment to the bulk of randomized actions below behavior probability
0.025, while baseline-heavy rows improved in all eight episodes. The bounded
propensity-corrected test then passed its exact weight and calibration contracts
but failed its own target-score, exploration-action, lifecycle, and candidate-
surface gates. It worsened uniform-target Brier versus frozen L2f and retained
the baseline-equal signal pattern. Logged action measure is therefore not the
primary root cause. The subsequent exact 16-frame scalar history used temporal
facts and improved its point score, but temporal gain was episode-heterogeneous
and its action increment again vanished on exploratory and pre-first-HIT rows.
That scalar-history candidate is rejected. The subsequent bounded current-root
instantiated-object set improved ranking and the aggregate action ablation, but
failed object gain, exploration/lifecycle action, calibration, and saturation
gates. Direct sigmoid Brier drove 65.05% of evaluation rows below probability
`1e-7` and underpredicted the event rate by `0.003094`. The loss-only L2j
follow-up confirmed that this optimizer surface was one real failure
mechanism: BCE-with-logits improved Brier and reduced saturated positives from
89 to one. It still failed object gain, episode-stable loss improvement,
exploratory-action, lifecycle, calibration, and raw-saturation gates. A
read-only factual audit then exposed the more fundamental target boundary:
99.45% of h16 positives occurred after the initially published action had
stopped, rising to 99.37% in low-propensity rows. The label measures behavior-
continuation risk, not the causal effect of a one-frame action. Further learner
sweeps on that action-conditioned target are stopped. The next bounded work
tested a safe short-action-exposure collection contract before defining a new
action-risk target. L2k completed that minimal boundary with uniform four-root
intentions, per-root observed-shield revalidation, explicit assignment and
override provenance, lifecycle interruption, and two serial complete Stage 4
pilot-train episodes. The immutable as-run audit rejected on a checker
omission; a separately hashed erratum recognized the preregistered factual
control-dead-end boundary and passed every gate without changing data or
thresholds. This is collector Wine, not a learned-policy canary. Read-only
first-divergence analysis then found that the old exact parallel gate fails at
a scheduling gap inside the frame-poll-to-process-suspend window, so parallel
remains disabled without a native root handshake. More importantly, four-root
ITT HIT support is only 4/12,948 accepted examples. L2l then passed the serial
12-root pilot boundary with 31/4,262 accepted h12 positives and all seven
collection gates. Every positive followed the declared control-dead-end
mediator, so this establishes feasible randomized-intention data rather than
learned action value. A separately preregistered serial training collection is
now admitted; value learning and Wine policy evaluation remain blocked until
their own gates.
Survival critics, IQL/CQL sweeps, recurrent encoders, ensembles, active
collection, learned MPC, and Wine branching are not starting points.

The first training inventory was collected serially with
unchanged retail clock/update semantics, coherent capture suspension, the
frozen declared 20% uniform observed-shield mixture, and complete-episode
admission. Its episode count, seeds, stopping rule, and whole-episode splits
were frozen before collection or fitting. This initial inventory was not
uncertainty-guided or adaptive collection.

Before reconsidering parallel or exact-prefix branch collection, investigate
and pass the generic coherent-root/action-delivery determinism boundary. Do not
relax exact equality or edit gameplay logic in response to a failure location.
