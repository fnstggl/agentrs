# A relationship learned from earlier computations transfers, and sometimes hurts

[Locked plan](https://github.com/fnstggl/agentrs/blob/f5f7e4b6a299f9a19fb55ffd9b4aea936255826d/evidence/path_plan.md) | [Algorithm](paths.cjs) | [Environment and live evaluation](path_panel.cjs) | [All contrasts](path_results.json) | [Checks](path_audit.json)

**Transfer passed on the engineered shared relationship.** Forgetting to discard that relationship caused a measurable failure on independent problems. This separates useful retention from the still open problem of deciding when it is warranted.

A sensor might need its previous reading when it feeds the left input of a particular calculation, and its current reading when it feeds the right input. Across one history we randomize which two attributes govern that rule and what it does. The physical functions, sensor assignments and computation change across investigations. Memory gets only each previous exported tree. It recovers a statistical relation between structural features of the tree and time. It is never handed the true tree, rule, correct delays or grading answers. The experimenter supplied a feature language that can express the relation. There are 29 candidate partitions. This is a constrained discovery.

## New computation with a persistent rule

Mean squared error for 96 new recipients. Early averages 8, 9 and 10. At 32 the program chosen at 12 is frozen and only the affine readout is refit.

| Memory | Early | 8 | 9 | 10 | 12 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| None | .1858 | .2960 | .1808 | .0806 | .0321 | .0294 |
| Delay frequencies | .1365 | .2432 | .1149 | .0513 | .0254 | .0241 |
| Per sensor | .1481 | .2644 | .1325 | .0474 | .0382 | .0360 |
| Two past programs | .0797 | .1466 | .0556 | .0370 | .0240 | .0230 |
| Eight past programs | .0364 | .0566 | .0176 | .0352 | .0239 | .0230 |
| Eight with no-memory purchases | .0397 | .0566 | .0298 | .0328 | .0258 | .0239 |
| Single highest evidence partition | .0331 | .0529 | .0236 | .0229 | .0233 | .0225 |

The eight-history method cut early MSE by 80.4%, a reduction of .1494 [.1268, .1733]. The reduction versus two histories was .0433 [.0262, .0603]. At nine it beat the empty learner at ten by .0630 [.0374, .0915]. At eight, all four delays were correct on 77/96 versus 1/96. Error at or below .01 occurred on 60/96 versus 2/96. The effect persisted at identical purchases, .1461 [.1251, .1685] early. It also survived both required memory disruptions. A single highest-evidence partition was competitive. There is no credit for a superior way to learn this relation compared with that simpler selection. More labels were not consistently helpful: mean error rose from nine to ten.

## Same underlying signals with independent delays

The linked world permutes each sensor's exchangeable time slots to implement the role rule. Its independent partner retains the original random assignment. The inputs used by the true calculation and all responses remain equal. Settled rows are identical. The visible pool of prospective inputs is also permuted. It affects which representative program gets deployed on the settled rows. The initial exports agreed across partners in 74 of 96 cases. Comparisons of methods use the same visible pool within each condition.

With independent delays, early MSE was .1921 with memory versus .1775 without. The estimated harm of .0147 is uncertain [−.0119, .0405]. At 12, error was .0417 versus .0242, harm .01743 [.00429, .03428]. At 32 it was .0360 versus .0238, harm .01223 [.00262, .02483]. The linked minus independent difference in early benefits was .1640 [.1317, .1978]. These paired contrasts use 10,000 history-level resamples. No broad generality follows from a test built around one reusable law.

## Cost and audit

Each of the 768 earlier problems used 256 component measurements, eight settled observations and four purchases. That is 2,144 observations of prior work per history. Each ninth problem also used 256 observations to estimate new components. Counts of eight through 12 refer only to the new composition. Its two versions shared component estimation. The comparison includes the same archive for every method. A from-scratch learner can skip the older work. There is no demonstration of lower all-in cost.

Including cached branches, the live run required 311,421,888 graph scores, 960 prefix fits of 576 each and 6,663 further searches of 46,656 each. Also count the acquisition forecasts, 16-way selection, partition fits, cold refits and underlying component reconstruction. Panel times sum to 807.493 seconds across parallel processes before verification and pilots. No runtime speedup claimed.

Reproduce using the plan, then run node evidence/path_check.cjs with the 24 raw files in numeric order and save stdout in evidence/path_check.jsonl. Run python evidence/audit_paths.py. The [checker](path_check.cjs) replayed one donor in each history, verified target transformations, all selected observations and refit losses, and reconstructed both first exports. The [independent aggregation](audit_paths.py) verified the paired intervals and distinct source IDs. 17,664 numerical checks had maximum disagreement under 1.5e-15. Both share the component fitter. No matched human test or change to the research procedure was measured.
