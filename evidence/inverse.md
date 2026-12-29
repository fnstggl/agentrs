# Inferring internal decisions from final outcomes

The learner reached .01407 error at 12 observations versus .01952 for the earlier procedure. It won in 20 of 24 independent histories. That result **fails the locked test** because two severe errors in one history make the size and even the sign of the average advantage uncertain. More practice improved bent problems in particular. No credit for additional passes.

[Precommit](https://github.com/fnstggl/agentrs/blob/1a6209ceb2b98a5956e84a0b13919aa00c64c7d0/evidence/inverse_plan.md) · [Full paired summaries](inverse_results.json) · [Runner](inverse_trial.cjs) · [Failure interventions](trace_inverse.jsonl)

| Mean squared prediction error | 8 | 12 | 32 | Comparator minus live at 12, paired 95% interval |
|---|---:|---:|---:|---:|
| Inferred surface, three passes | .02108 | .01407 | .01095 | |
| Earlier carry | .02421 | .01952 | .01271 | .00545 [−.00618, .01477] |
| Repeat first practice problem | .03064 | .01916 | .01725 | .00508 [−.00516, .01381] |
| Swap learned surfaces | .04673 | .03374 | .02353 | .01967 [.00709, .03661] |
| Empty prior | .04666 | .03671 | .02423 | .02264 [.00782, .03762] |
| Quadratic only | .02757 | .02756 | .01902 | .01348 [.00016, .03018] |
| One pass | .02143 | .01371 | .01096 | −.00037 [−.00210, .00114] |
| Freeze eight-row programs and refit | .02108 | .02093 | .01892 | .00685 [.00160, .01608] |

Seventy-two recipients, with the three worlds paired within each history. More rows helped on average. Error rose in 16 of 72 from 8 to 12 and 18 of 72 from 12 to 32. The change in lead over carry between eight and 32 was −.00137 [−.00799, .00451]. On straight, bent and rippled worlds respectively the 12-row errors were .01198, .01067, .01957 versus .00987, .02366, .02395 for repeats. The bent difference was .01299 [.00411, .02382]. Subgroups and component tests are exploratory.

## Mechanism

[The learner](inverse.cjs) first fits two operations from 128 direct measurements each. In four new 32-example practice problems their composition is hidden and their decision surface has changed. Rather than discard trees based on a possibly wrong boundary, enumerate both branches of each latent decision and recompute everything downstream. For each of 192 trees per problem alternate fitting a scalar affine readout with choosing latent paths. Start with inherited, positive and negative readouts. Fit a common surface across problems from the most plausible paths and revisit the assignments.

For learned normal (u,v), offset h and internal inputs (a,b), let d = ua + vb − h and z = va − ub. Take the right branch when d exceeds f(z). Each inferred sign s supplies a soft constraint with loss log(1 + exp(−s(d − f(z))/.028)). Weight it by how much worse the best path with the opposite decision fits. Fit a quadratic plus up to nine Gaussian bumps with centers selected from the constraints. Generate alternatives from a local Gaussian approximation with scale .65. This is a designed inference rule. The noise scales, expression family and search procedure are supplied.

Each new recipient sees 576 deeper trees crossed with 81 surfaces. Refit the readout on all available observations for every candidate. Export 16 weighted draws as executable trees with fitted operations and surfaces, then serialize, reload, independently fit the readouts and average predictions on 96 grading inputs. One word may occur at several levels. Errors in one word can therefore affect multiple internal decisions. The earlier method screens trees with straight splits before trying richer surfaces. Several things changed in that comparison. Use the matched component arms to reason about the mechanism.

## Where it breaks

[Diagnostic code](trace_inverse.cjs) examines the three worst regressions against carry after outcomes were known. Privileged replacements are explanatory only.

| History and world | Actual | Force true tree and redo inference | Supply true polynomial coefficients | Refit with uncertain assignments |
|---|---:|---:|---:|---:|
| 94612 ripple | .18559 | .18441 | .00163 | .00540 |
| 94612 straight | .14746 | .14925 | .00495 | .00357 |
| 94604 bend | .06727 | .06727 | .06955 | .06718 |

In 94612 only one of 128 direct split assignments differed from truth. Fifteen of the sixteen deployed programs already used the true tree. The fitted response on one side had an input coefficient of −.676 versus −.500, for example. Giving more chances to select the right tree cannot fix those coefficients. [Refitting](uncertain.cjs) makes assignments depend on how well each branch predicts the direct observation, as well as its location. It uses no hidden labels. The third failure persists even with true coefficients. The [next test](uncertain_plan.md) uses fresh histories.

## Cost, checks and reproduction

Summed elapsed time across runs was 211.78 seconds including 106.23 seconds for the whole carry comparison. The three training arms used 5,971,968 affine fits. The six new evaluation arms used 60,466,176 candidate fits and 41,472 fresh readouts including locked controls. Carry adds 16,422,912 training fits, 19,035,648 candidate fits and 24,192 fresh readouts, including its other controls. The live training and evaluation sections alone took 19.72 and 8.34 seconds. Components, setup, path enumeration and surface optimization add work beyond the affine counts. Each world uses 128 distinct practice outcomes versus 32 unique outcomes with repeated practice, after the shared 256 component observations. These are research costs. No equal wall-time or break-even claim. Timings exclude pilots, verification and retrospective substitutions.

Run the six commands in the plan, then

```bash
node evidence/test_inverse.cjs
python evidence/audit_inverse.py > evidence/inverse_results.json
python evidence/verify_inverse.py
node evidence/trace_inverse.cjs
```

[Fast evaluation](inverse_fast.cjs) matched literal execution for 559,872 candidate values on three development cases. Tests checked exact exported sets, the close-call fallback and normal-equation refits. The second reader recovered all paired means within 1.4e−17 and rejected eight corruptions. Internal checks share code. [Raw 0](inverse_0.jsonl) · [1](inverse_1.jsonl) · [2](inverse_2.jsonl) · [3](inverse_3.jsonl) · [4](inverse_4.jsonl) · [5](inverse_5.jsonl)
