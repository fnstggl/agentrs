# Which clock to trust and when to stop

Freeze after pilots 2 and 3. Evaluate histories 300–395 in [the same two worlds](transit_plan.md). No reuse of the first evaluation for confirmation. Linked and independent are paired variants within one history. The solver gets no variant, generator, clock or grade. Unrelated clocks are equally frequent. Each history gets eight previous programs with 2,144 observations. Both recipients require a fresh 256 observations of their component operations, 8 settled measurements, then at most four purchases.

## Two decisions

1. Weight two transition languages by their marginal likelihood under equal prior odds. The larger one uses compressed search with a five-error pruning window, integrating unused transitions before sampling. Compare on linked histories with each language alone and no memory. Retain 15% fallback mass in both. Require lower early loss (mean of stages 8 through 10) by the paired rule below against all three. Report harm on unrelated clocks. Failure means no evidence for universal preference over both constituent solvers.
2. After computing a proposal and its forecasts, call a learned stopping rule before revealing any measured response. It can end research immediately. A true stop exports that prefix's graph. A fresh affine fit uses exactly those measurements. A separate diagnostic refits the identical structure on 32 labels. Every policy uses the same posterior and information-based question selector. This tests stopping only.

## Learning the decision

The earlier 96 histories are now development data. For each variant, collect proposals at 0 to 4 purchases. Fit their graph outputs separately and score all five on the same remaining 20 offers. Pay for all 24 offers in practice. No grading questions are used to train the policy. These offers come from a different distribution than the independent graded questions. Learn a depth-two tree by backward induction with .01 squared error charged per purchase. Scores and intermediate features are in pursue_practice.jsonl. Numbered features are step, posterior peak, information, variance, similarity, mean variance, log evidence ratio to no memory, probability of general clock, training residual and normalized last surprise.

Compare to the same algorithm with 24 histories, scrambled trajectory returns, fitted information-only stumps, constant stopping learned on all practice, and every fixed count 0 to 4. Charge failed attempts too. Promotion requires lower mean loss plus .01 per purchase, pairing conditions within history, over all controls. Also require saving at least one purchase on average against four with the lower bound for four minus tree loss above −.005. Report raw quality and coverage at .01 MSE separately. The price is a research preference, with no interpretation as physical compute.

For both tests require positive means in both clock regimes, positive after removing the largest benefit and positive lower endpoint in the stratified paired 10,000-bootstrap 95% interval. Report individual contrasts without claiming multiplicity correction. No recursive or human claim.

## Reproduction

Node 24 from evidence. Use node pursue_train.cjs with indices 0 to 95 into the transit study, in order, redirect to pursue_practice.jsonl. Run node pursue_fit.cjs into pursue_rules.json. For j from 0 through 23 run node pursue_panel.cjs with four successive IDs beginning at 300+4j into pursue_j.jsonl (replace j by the integer). Run node pursue_read.cjs into pursue_results.json.
