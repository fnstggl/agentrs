# Does experience teach the investigator which program to keep?

This is a new test in the JS investigator using tied.cjs and revision.cjs at 909d99c. It is separate from the Python protected solver. Both have the same causal question. Can a learned rule improve what survives the last refresh, or what gets exported, at fixed candidate count?

Practice on histories 300 through 315, four recipients each. Pilot only 201 and 202. Use no family or graph identifiers as features. Learn a shared linear score on log diagnostics by predicting differences of log future MSE between freshly refitted candidates. Train at 11 and 12 rows with the fixed procedure making practice decisions. Score near competitors plus a regular sample of the rest. The wider training alternative uses all candidates. This is supervised meta-learning from simulated outcomes, including counterfactual refits of rejected candidates. The practice grader uses the same 96 future measurements per task across alternatives.

Lock before evaluating histories 500 through 523. Two pairs per history, every task starts with eight rows and buys four using predicted disagreement. Even histories are two parallel subexpressions composed at the root. Odd histories nest three operations in a chain never used as a practice target. Coefficients and inputs are new, the two operation families and supplied grammar persist. The three conditions are stable, shifted threshold and rotated boundary. No claim of transfer to arbitrary domains.

Primary endpoint is paired 96-query MSE, fixed minus both learned decisions. Require a 95% paired bootstrap lower bound above zero over histories, positive average on held-out nesting, and no degradation versus cheaper hold or restart in the pooled mean. Other contrasts are explanatory. Preserve failures. Equal candidate counts do not establish equal compute. Count practice, discarded options, fits and purchased rows. Treat the best MSE available in the fixed shortlist as a retrospective diagnostic only.

Execute with Node in evidence/

    node survival.cjs practice > practice.json
    node survival.cjs evaluate practice.json {500..523} > trials.jsonl
    node survival.cjs audit practice.json trials.jsonl

The V8 run uses the same module functions directly. The learned score can change which wiring survives at 11 rows and which program is returned at 12. It cannot change the purchases here. Compare fixed, a restart, holding all initial options, analytic leave-one-out scoring, freezing the initial graph, and changing each decision alone. Each exported program gets a fresh ridge readout on the acquired labels.
