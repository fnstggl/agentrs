# Distinct practice helps in one world. The transfer test fails overall.

The learner can infer when a more expressive computation is useful in this experiment. After four practice problems, average probability on the nonlinear half of its candidate bank was .211 on straight boundaries, .891 on bent ones and .642 on ripples. The probability was higher on bent than straight problems in 22 of 24 matched histories. On ripples it was higher in 21. Recognizing complexity alone did not make it good at learning the missing function.

| Mean recipient error | 8 labels | 12 labels | 32 labels |
|---|---:|---:|---:|
| Four different practice tasks | .026504 | .022252 | .017201 |
| Four repeats of one | .032068 | .022182 | .017135 |
| No memory | .046861 | .027192 | .018472 |
| Other world's memory | .048834 | .029409 | .019431 |
| Remember only complexity probability | .045785 | .025355 | .018189 |
| Lose fine detail in curved settings | .035632 | .023995 | .017559 |
| Nearly straight prior | .046319 | .029657 | .019049 |

At the locked 12-label endpoint, diverse experience improved MSE by .004940 [.000860, .009418] over no memory and by .007157 [.002943, .013136] over the swapped memory. It beat type-only memory by .003102 [.000092, .005866]. Against replay the gain was −.000071 [−.004634, .004164]. It won only 12 of 24 histories. **Do not credit general benefit from diversity or finer memory.** Its lead over forgetting shrank by .01909 [.00921, .03490] between eight and 32. This is predominantly a stronger start.

| At 12 labels | Distinct | Repeated | Forget | Distinct gain over replay, paired 95% interval |
|---|---:|---:|---:|---:|
| Straight | .005872 | .007193 | .012335 | .001321 [.000294, .002389] |
| Bend | .032739 | .031005 | .041374 | −.001735 [−.015642, .011050] |
| Ripple | .028146 | .028347 | .027866 | .000201 [−.003361, .004815] |

These are 24-history bootstrap intervals. Subgroups are descriptive. Experience helps when the family matches closely. The ripple generator is an example where carrying a more confident approximation fails to provide a reliable advantage.

## Where more evidence made things worse

[Two largest bend increases from 8 to 12](trace_carry.jsonl) · [Privileged diagnostic](trace_carry.cjs). Selected after grading. Each diagnostic changes one additional ingredient, with a new affine readout. A rank of −1 means a missed shortlist.

| History at 12 | Actual | Supply wiring | Also supply boundary | Also supply coefficients |
|---|---:|---:|---:|---:|
| 93511 | .41889 | .08191 | .02788 | .00083 |
| 93504 | .11462 | .11462 | .00194 | .00096 |

In 93511 the straight screening model discarded the correct graph at eight and twelve. It recovered it at 32, when even the right graph gave .08985. In 93504 the right graph ranked first throughout. The same split is used three times. Error rose from .03267 to .11462 and then .15728. A posterior that is confident in curvature can still place the boundary badly. The immediate research problem is to let contradictions change the operation before pruning its possible uses, then preserve alternatives supported across tasks. Measuring only whether the learner prefers curvature hides both failures.

One history, 93503, fitted two smooth components and no gate. Its nominal bank probabilities still describe two sets of indices, but no executable quadratic term exists. The original reader assumed the probability implied a corresponding number of nonlinear exports. I corrected the reader to check the [actual component fits](carry_splits.json) and retained all histories. The diagnostic originally used the opposite random sign convention for the shift. Its corrected code matches all six archived endpoints exactly. No primary outcomes changed.

Summed panel time was 127.051 seconds. Internal arithmetic agreed within 1.4e-17. Interpreting the result as a human comparison or an improvement in a descendant research procedure would go beyond this experiment.

## What the learner receives

[Lock](https://github.com/fnstggl/agentrs/blob/85c4eb99edaf4ce5bb8ccc32c0160b2c6f7ff01b/evidence/carry_plan.md) · [Implementation](carry.cjs) · [Results](carry_results.json) · [Analysis](audit_carry.py) · [Tests](test_carry.cjs) · [Verification](verify_carry.py) · [Checks](carry_checks.json) · Histories [0](carry_0.jsonl) [1](carry_1.jsonl) [2](carry_2.jsonl)

Each independent history supplies noisy observations of two elementary computations. Four additional practice tasks combine three of four inputs using the same pair of computations. A final recipient uses all four inputs in a new composition. Within a history, input and noise draws, transformation, readout and wiring are paired across three worlds. Only the boundary form changes. Its identity is hidden. The sine deformation is outside the learner's exact family.

After screening the structures, the algorithm multiplies each boundary probability by the sum of its likelihoods across surviving structures and normalizes. It keeps 92% of that distribution and reserves 8% for alternatives. The only lasting memory is this vector over 1,296 linear and 1,296 quadratic choices, plus the shared fitted components. It can favor an executable nonlinear calculation that works across tasks. The basis, candidates, update formula and probability floor are fixed. It cannot invent a new basis or improve its update procedure. This experiment isolates retention under passive observations. It does not test a buyer.

The fine-detail control averages the curved probabilities across each group of 16 fine settings of a coarse cell. This preserves every straight probability, the total probability of curvature and coarse location. The type control keeps only the odds of curvature. The wrong-memory arm starts the straight problem with practice on the bend, and the other two with straight practice. A wrong prior can itself cause damage. A win over that arm alone establishes dependence on experience and is insufficient for positive transfer.

## Cost and reconstruction

The study shares 256 initial component observations within each history. Each world provides 128 further practice labels, then 32 nested recipient labels and 96 independent grading queries. Replaying one practice task reuses 32 unique labels. Practice used 16,422,912 candidate fits. Recipient evaluation used 19,035,648 fits shared across arms plus 24,192 fresh readouts. Replay used cached evidence. Forgetting can skip practice in deployment. The straight comparator shares the full computation but assigns only .0005 initial probability to quadratic gates. A truly restricted solver could cost less. Counts exclude component regression, unused host draws, the pilot and verification. No all-in efficiency claim.

Node 24.24.0 reproduced the first history exactly excluding timing. Additional tests checked isolation of practice queries, equivalence to repeated practice, mass conservation, future masking and independence from grading labels. A separate arithmetic check rebuilt all paired means and rejected six corrupted copies. These are internal checks.

```sh
for k in {0..2}; do
  node evidence/carry.cjs $(seq $((93500+8*k)) $((93507+8*k))) > evidence/carry_$k.jsonl
done
node evidence/test_carry.cjs
python evidence/audit_carry.py > evidence/carry_results.json
python evidence/verify_carry.py
```
