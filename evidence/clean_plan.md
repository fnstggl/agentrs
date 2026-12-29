# Corrected test of learning from contradictions

## Invalid original challenge

The original run at afab2d13 is preserved in reliability_0.jsonl through reliability_15.jsonl, [aggregate](reliability_results.json) and [cold replay](reliability_replay.json). Discard the pooled and corner conclusions, including any promotion verdict. The unaffected arc half is historical development data only. The original run used 64 histories and 128 recipients with 10 decision paths per recipient and two extra restart decisions. Sum of panel durations was 649.995 seconds, counting shared computation once per panel. This includes competing methods, excludes practice and verification, and confers no speed credit.

In reliability_exam.cjs the corner recipient used the opposite sign for the change of law. Let B be the base signal and C the intended signal before scale, bias and noise. The recipient saw 2B−C instead of C while its earlier component observations described C. Cold replay with the same host cannot catch this. [Independent checks](law_check.cjs) using the same additive noise and a separately implemented switching test verify that old and corrected labels sum to twice the base label. In the original 32 corner histories, 29 had discrepancies, on 100 prefix, 333 offer and 1,357 grading rows counting both twins. See [audit](law_audit.json), excluding the first practice history 104203.

## Replacement declared before evaluating

Use [the original decision rule](reliability_plan.md) in full with fresh histories 105600 through 105663, same parity, trained weights, controls, paired resampling seed and acceptance criteria. No further fitting. The corner family is now a known development design. The fresh recipients are unseen. [Direct generation](clean_exam.cjs) evaluates the target graph on the changed law once. Verify the zero-change identity, the component and recipient laws and all deployed scores. No policy may use these checks for inference.

Run node evidence/clean_exam.cjs with each consecutive group of four IDs and store stdout as evidence/clean_0.jsonl through evidence/clean_15.jsonl in order. Run node evidence/clean_check.cjs and node evidence/clean_read.cjs. Retain the first failed screen and all practice costs. The question is whether the learned rule improves deployment beyond ordinary inference and its controls at both refits.
