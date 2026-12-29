# Can better component experiments fix downstream structural errors?

Lock before 101400 through 101495. All 96 independent histories, both recipients. Selected failure pilots 100223, 100209, 100218 and 100259 excluded. Use lag_plan.md's same three-step task. Keep the bounded disagreement buyer, single program and refits at own 12 and common 32. No extra component labels. The earlier observation stage now requires query access to component responses within the original input range.

Each policy spends 128 observations per component. Uniform is the previous 128-row estimator. Adaptive and batch use the first 96 uniform examples to infer a candidate surface. If no split is inferred, spend the rest uniformly and use the original fit. Otherwise choose four cross sections with predicted large jumps and separated locations. Each section has eight measurements. Batch places them evenly. Adaptive narrows an interval according to which fitted response better predicted the last observation. Fit one line to estimated crossings, then refit coefficients. If crossings are unusable, keep the 96-row model. Preserve failures. All three use the same additive noise sequence. Only the host sees ground truth.

Primary test is downstream MSE on 96 independent questions after each method selects four transient inputs, compared against BOTH uniform and batch at BOTH refits. Also require the gain against uniform at both refits with the four purchases fixed to uniform's IDs to credit the representation. Mean over the two recipients per history before 10,000 paired percentile bootstraps of histories, NumPy default_rng(70821) reset per contrast. Require positive lower 95% bounds and positive means after omitting the best history. Report direct component error on 1024 independent inputs, full curves, exact binding counts, harms, failed fits and cost separately. No generality claim, the environment has straight boundaries. A direct component gain alone does not earn promotion.

```bash
for k in {0..7}
do
  node evidence/sections.cjs $(seq $((101400+12*k)) $((101411+12*k))) > evidence/sections_$k.jsonl
done
```
