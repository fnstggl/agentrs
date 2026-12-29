# What happens if the learner can abandon a learned restriction?

[Prospective design](https://github.com/fnstggl/agentrs/blob/5567d3e7624fd1f572baa79c1f8f90f9355ea0c1/evidence/refine_plan.md) | [Investigator](../swm/src/swm2/v3gpu/refine.py) | [Driver](refine_study.py) | [Summary](refine_panel.json) | [Audit](refine_audit.json)

The original [history study](edit.md) showed harmful transfer when the relevant direction of change rotated. We gave the investigator a way out. It screens a broad family of trees, refines 32 signed wirings with 125 candidate changes each, then exports a single tree. The final affine weights are refit from the purchased examples. All five methods get an equal candidate-fit budget and the same 48 possible offers. Each makes its own purchases.

In the mixed search, 70% prior mass lies on 25 points along a direction inferred from 16 previous tasks. The other 30% covers 100 points across the disk. For each candidate i with penalized loss L_i, the selection weights are proportional to prior_i times exp(-L_i/T), with T estimated from the current best fit. Disagreement over predicted outcomes selects an offer. A final risk calculation balances residual fit with proximity to the ensemble prediction on unpurchased offers. The search family, screening rule, empirical temperature and mixture fraction are supplied.

| 32-row MSE | Related | Changed | Pooled |
| --- | ---: | ---: | ---: |
| Learned direction only | .02460 | .14760 | .08610 |
| Learned direction plus alternatives | .03032 | .03598 | .03315 |
| Uniform disk, no direction learning | .03871 | .02505 | .03188 |
| Mixed search trained on replay | .02671 | .03598 | .03135 |
| Mixed search with initial offer ranking | .03152 | .03657 | .03405 |

Twelve independent histories, each with two recipients and their changed twins. The mixed method cut error on changed recipients by .11162 [.08267, .14275] against a narrow search. All 12 histories improved. At the last purchase, average weight on the learned direction was .031 when it was wrong and .816 when it was relevant. This is an internal statistic, not a calibrated probability. On related tasks the narrow minus mixed difference was -.00572 [-.02256, .01400]. This fails the predeclared lower bound of -.01.

**Keep the uniform search as the simpler baseline.** Its difference from mixed was -.00127 [-.01172, .01146] pooled. Replacing distinct practice with replay changed loss by -.00180 [-.00733, .00163]. Fixing purchase order at the outset cost .00090 [-.00298, .00499]. None establishes a pooled benefit at 32. These are paired percentile intervals over histories. The experiment cannot rule out smaller effects.

| Observations | 8 | 12 | 16 | 24 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | .14029 | .14462 | .06994 | .03466 | .03315 |
| Uniform | .13578 | .15790 | .04521 | .03173 | .03188 |
| Initial offer ranking | .14029 | .14538 | .11902 | .04286 | .03405 |

At 16, adaptive replanning saved .04908 [.01507, .08808] against initial ranking. This secondary result disappears by 32 and uniform search was stronger on average at 16. The mixed investigator changed its tree in 12 of 48 problems and the gate parameters in 44. Keeping the eight-row program while refitting its readout on 32 increased pooled MSE by .09491 [.06484, .13468]. Fresh refit here concerns the output weights only. The learned operations are part of the deployed program.

The rise at 12 warrants investigation. In history 3, changed recipient 0, the errors at 8, 12 and 16 were .0275, .8299 and .0276. Four replies trigger a new coarse screening. A good fine-grained solution may disappear if its seven rough approximations all fit poorly. The alternative is that the right solution survives but loses the final vote. The archive does not by itself distinguish these.

## Cost and verification

The panel took 314.31 process CPU seconds including 69.32 for operation practice and 2.00 for both direction histories. Per history the shared base consumes 1,376 practice labels and learning a direction adds 768. Uniform avoids that latter cost. The mixed arm used 45.69 CPU seconds after practice. Total across all arms was 127,488,000 candidate fits. Each recipient gets 531,200 fits, 8 initial observations, 24 purchased responses and 96 grading rows. The fit count is a search budget, not a FLOP measurement. No reduction in total cost to quality is established. The pilot adds 28.56 CPU seconds.

```sh
python evidence/refine_study.py read evidence/refined_?.jsonl
python evidence/audit_panels.py refine evidence/refined_?.jsonl
```

The separate standard-library reader recomputes means and paired differences and checks purchase budgets. The .05 and .1 tail counts in the audit are exploratory.
