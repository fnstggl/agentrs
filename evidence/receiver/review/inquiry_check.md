# Review of the two early acquisition policies

Run from the evidence directory with the saved or reproduced live checkpoint, its lock and steps log. The optional first argument is a record root containing `buy/{seek,toggle}` and each buyer's setup and key. The optional second is the training root containing `paired-live`. Both default to `receiver/.cache` when no arguments are given.

```
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
R=$(mktemp -d)
python -B -m receiver.pair_data adaptive unpack "$R/data"
python -B -m receiver.pair_data experience unpack "$R/history"
mkdir -p "$R/train"
cp -R "$R/history/practice" "$R/train/"
python -B -m receiver.train "$R/train" live
python -B -m unittest receiver.review.test_inquiry_check
python -B -m receiver.review.inquiry_check "$R/data" "$R/train" | cmp - receiver/review/inquiry_check.json
python -B -m receiver.review.inquiry_forecast "$R/data" "$R/train" | cmp - receiver/review/inquiry_forecast.json
```

## Independence and scope

This check shares [the earlier acquisition audit](buy_check.md), including guard enumeration, exact evidence conditioning, vote counting, acquisition verification and behavioral counts. It uses the experiment's `receiver.inquiry.restore` and `lab.retry_credit.infer` for the learned checkpoint and network computation. It checks the live parameter digest, recomputes all four forecast arrays' joint hash, and uses an independent float64 projection from the returned potentials to check each answer and paired-change probability within 0.000003. Ranking uses the original float32 values, including exact ties. It never invokes either buyer's proposal method or the native inference libraries. Repeated normalized histories reuse the same computed results. Group and law are used only for evaluator checks.

Every signed prefix is decoded from the first answer and the two commissioning bits isolate Route. Integer conditional masses preserve the public control weights. The forecast records use signed one-mass, while learned answer probabilities are in the normalized orientation. For each non-Route decision through purchase 16, discard used codes and require five times the smaller reply mass to be at least twice the total. Within this set maximize the stated score, then smaller-side mass, then prefer the earliest code. With an empty mask use the latter two rules alone. A calibrated Route case gets the earliest unused direct test. Starting at purchase 17 both policies use entropy.

For a fork, x is the first stale context and z its possible retry context. In any compatible structural world a mode toggle affects the answer exactly when A(x)=0, A(z)=1, D(x)=1, D(z)=0. The reader counts these events by crossing the approval subsets with the conditional eligible subsets of both modes. If both modes remain compatible they each get their prior mass. If only one does, that world still contributes to the toggle calculation. Direct tests and controls contribute zero. This is sensitivity to changing the mode after conditioning on one history. It does not give the posterior probability of separating an unobserved twin conditional on a shared transcript.

The tests include signed forecasts, exact membership at the two-fifths boundary, ties, fallback, both modes under asymmetric support, and independent packed-event replay for every action on that small support. In particular, an eligibility guard present in both modes contributes twice. Model training, optimizer sampling, graph compilation, held grades and wall-clock authenticity are outside this review.

## Reading the receipt

Rows are ordered by group, kind and deadline with column meanings as in the earlier acquisition review. The first differing reply within each structural pair is one-based, with null for an unbroken tie. Ranking counters cover purchases 3 through 16. Route bypasses the scored policy. A code tie means the final code order mattered, including ties during fallback. `changes_entropy` and `changes_toggle` count different codes against hypothetical rankings of the same paid prefix, with no subsequent purchase. The two `mean_change` entries average the selected and best feasible exact toggle probabilities on prefixes with nonempty masks. This additional comparison is descriptive and includes repeated paired histories. No deployment outcome or counterfactual future evidence is used.

## Findings

All 160 tapes, 4,800 decisions, 5,120 device responses, 320 locks and both search scales matched. The audit checked deployed source models for compatibility on each original paid prefix. The inferred supports at 32 had one to five structural descriptions on Seek and one to four on Toggle, with 16 singleton cases in each of the two sets of 32. At 16 the minimum was 32,345 on Seek and 13,703 on Toggle.

Each buyer had 224 early Route bypasses, 511 other fallbacks and 385 early decisions with at least one qualifying option. On all 385 the selected question differed from the entropy choice on the same evidence. Seek chose strictly lower exact conditional change mass than the highest attainable within the mask on 346 of 385 decisions. Its mean was 12.429%, against 17.296% for maximizing that mass at those same decision points. Toggle achieved 16.673% on its own prefixes. At purchase 16, four structural pairs were still indistinguishable on Seek's paid transcript, compared with two on Toggle. All pairs eventually differed by purchase 32.

`inquiry_forecast.py` performs a separate retrospective audit of the forecast section of `paired_report.json`. It replays the same 14 purchased actions for each structural case on the other mode, using the same guards and coding. Across the 448 visited early decisions per buyer this gave 49 counterfactual differences for Seek and 70 for Toggle, including differences after the two histories separated. Aggregate counts and squared errors matched. The learned projection check covered 896 uses including controls and 245 distinct normalized histories. Maximum absolute discrepancy from the double-precision projection was below 0.00000025. These scores assess different visited questions and carry no causal estimate of a training effect.

The registered 80 investigations per buyer charged 6,996 deliveries for Seek and 7,000 for Toggle. Recorded acquisition CPU summed to about 17.8 and 17.4 seconds respectively, excluding setup and later fits. Timer arithmetic was checked against records. The independent verification took about 362 CPU seconds for the full posterior and choice checks and about five seconds for the additional projection and paired forecast pass. Both ran on a single CPU thread. Review cost is separate.
