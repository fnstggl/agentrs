# Learn what one observation implies about another

[Prospective lock](https://github.com/fnstggl/agentrs/blob/0f19e7d8ae4d24770475fe3f0c0818c56aeed703/evidence/polarity_plan.md) · [All estimates](polarity_results.json) · [Paired analysis](polarity_read.py) · [Direct checks](polarity_verify.jsonl) · [Follow-up](polarity_rival_results.json)

**After equal initial forecasts, the value of the first two new readings depended strongly on prior experience.** In 96 new simulated histories the system recovered a control relationship from earlier experiments and used it deep inside another device. On related recipients it cut mean squared error by 83.5% versus equal amounts of unrelated practice at 16 total readings. At 32 the cut was 84.6%. The result is specific to a planted binary structure and matched practice distribution. No test of humans or recursive improvement was performed here.

## What changed

In the [previous test](joint.md) the learned vocabulary could be replaced by a fixed one with identical wiring decisions. Here each lab has an unknown response circuit f that maps 12 switch bits to ±1. Its practice devices obey y = a f(x) + noise with an independent, randomly signed gain a for each device. In isolation a label is directionally useless. Within the same device the expected product of two readings is proportional to f(x) f(x′). An algorithm can recover those relationships without knowing any device’s orientation. The 1,024 reserved settings never appear in the practice records.

The [learning algorithm](polarity.cjs) turns same-device products into a spectrum of candidate switch subsets. For each of eight starting subsets it predicts one end of a pair from the other and uses a Walsh transform to search all 4,096 possible subsets. It iterates four times and keeps the highest pair agreement minus a size penalty. Its exported computation is a signed threshold on 4–32 weighted parities. This search, input representation and threshold family were designed by the author. The actual subsets, weights and number of terms come from measurements.

The [recipient](polarity_device.cjs) has different dynamics. A sensor changes timing and a signed control effect enters one unknown node of a nonlinear tree. A control setting x changes the intermediate result z to z + θ u f(x), with u an observed intensity. The [investigator](polarity_graph.cjs) uses the previously inferred sensor model and searches 21 local rewires. Each permits no insertion or one of three sites with ten signed gains. It forecasts the candidate observations, asks for the highest-variance response, and updates after each answer. It gets eight steady calibration rows and buys eight distinct additional readings. [The transfer decision](polarity_trust.cjs) compares a persistent rule with independent orientations, summing all 256 assignments of the eight signs. The latter model marginalizes both signs for future inputs. No source identity or relevance flag goes into the choice.

The exported graph is serialized and freshly calibrated at 16 rows and again on all 32. Source operations and the learned switch program remain, while the target slope, intercept and amplitude are recomputed. The 32-row score keeps the 16-row wiring and site. The restart is allowed to search again. This tests reuse of a learned subroutine inside an engineered graph grammar. The deployment is in-process with a serialization boundary.

## Does practice make one observation more useful?

Fixed first offers, held-out error on the same 16 later offers before any of them are used. Each arm already has eight steady calibration readings. These diagnostics are forecasts from a distribution of candidates, separate from the single-graph scores below.

| Practice | 0 informative | 1 | 2 |
|---|---:|---:|---:|
| Mixed 256 | .13944 | .15209 | .15217 |
| Related 16 | .13944 | .14884 | .15331 |
| Related 64 | .13944 | .11191 | .08282 |
| Related 256 | .13944 | .10009 | .06139 |
| Conventional spectral 256 | .13944 | .10266 | .07506 |

The sign symmetry makes the first forecast distribution invariant to which switch rule was learned. Initial means and variances agreed within 1e−10 for every offered row. The advantage over mixed after one informative example was .05201 [.03252, .07300] and after two it was .09077 [.06466, .12006]. A bad rule can make new evidence harmful. The blind fallback is evaluated at the final handoff, not in this diagnostic.

## One deployed graph

| Same 8 + 8 purchase budget | 16 fresh | 32 fresh |
|---|---:|---:|
| 4 related practice devices | .07761 | .07739 |
| 16 | .07750 | .07713 |
| 64 | .03426 | .03245 |
| 256 | **.01280** | **.01188** |
| Mixed 256 | .07743 | .07695 |
| Independent signs on the very same purchases | .07703 | .07764 |
| Spectral 256, 16 components | .02370 | .02239 |
| One expansion | .01466 | .01375 |
| Same learner, fixed first eight | .01149 | .01106 |
| Same learner, eight chosen up front by variance | .01471 | .01425 |
| Active, clock sibling replies during selection only | .10477 | .09613 |
| Repeat steady rows for selection, true rows for fit | .11600 | .10782 |
| Full 32-row restart with shared rule enforced | — | .00947 |

The main advantage over mixed was .06463 [.05119, .07844] at 16 and .06507 [.05240, .07847] at 32. Growth from 4 to 16 is inconclusive. The gains from 16 to 64 and 64 to 256 cleared zero at both fits. Against the spectral control at 32 the advantage was .01051 [.00669, .01483]. Against one expansion it was .00187 [.00072, .00335]. **Both advantages are entirely from the hierarchical vote family.** All estimates are pointwise 95% paired percentile intervals stratified by four generator types. The generator type and source nonlinearity are partially confounded by ID. Do not attribute family differences to circuit depth alone.

**Active acquisition failed its criterion.** Fixed purchases were slightly better on average. At 32 the active advantage over fixed was −.00082 [−.00382, .00172]. Crossing the replies changed the wiring. The higher error survived fresh calibration. Exact restoration passed for all 96 primary active trajectories and unconditional deployment scores. That shows the investigator uses the answers. It does not demonstrate better selection of the questions. The 32-row restart was numerically better than freezing at 16, with an inconclusive paired interval.

**Rejection worked within the stated tolerance.** The system accepted the rule for 92/96 related recipients and rejected it for 92/96 unrelated siblings. On unrelated siblings, 32-row error dropped from .10006 with forced reuse to .07476 with selection. Always ignoring shared signs on these same purchases was still slightly better at .07421. The harm upper bound was .00117 at 32 and .00271 at 16, both below .01. These are independent replacements, not gradual drift.

## Try to explain away the advantage

After reading the result I tested [larger spectral controls](polarity_rivals.cjs) on the same panel. Keeping 32 or 64 terms instead of 16 gave .02258 and .02788 at 32. Sparse power iteration with the same eight seeds, four rounds and a 32-term cap gave .01844. Our .01188 was lower by .00656 [.00430, .00910]. The sparse control is competitive on the hierarchy but less accurate on simpler circuits. The one-expansion ablation at .01375 is closer still. These are posthoc comparisons, not a second independent confirmation. In particular, sparse power iteration and the proposed learner share both Walsh features and the orientation symmetry. We have not beaten all conventional methods.

Where does loss remain? Six wrong wirings contribute 40.2% of total 32-row error. Giving the forced-reuse learner the actual wiring and insertion site reduces loss from .01198 to .00741. Finer coefficient refitting on those supplied graphs takes it to .00564. These are privileged diagnostics. The gate itself can fail even with perfect switch recovery. On [9102](polrival_0.jsonl), the revised source operation produced .16807 with the true wiring, site and fine refit. Reverting that source operation gave .00157. On [9106](polrival_1.jsonl) the clock mistake mattered more. Giving correct structure under the original gain grid cut .20158 to .01432.

## Costs and checks

Each main learner at 256 has 1,536 additional practice observations per history plus the inherited [sensor learning work](confirm.md), previously counted at 2,289 measurements. Each active search evaluates 651 gain and graph combinations nine times, before the separate orientation test over 21 wirings × (one null + 15 site/magnitude pairs) × 256 assignments. Practice ranks all eight starts and four updates, including rejects. The mixed control performs the same searches with different practice. Spectral and single-pass controls have different practice costs. The reported exercise charges every offer one observation. It does not establish equal measured processor cost or recover training expense at fixed quality.

The sum of recorded per-history elapsed times for the main panel, all controls included, was 390.546 seconds and the later rival panel added 378.147 seconds. These are sums from concurrent CPU processes. They exclude pilot work, independent checking and earlier sensor generation. No end-to-end speed claim follows. [Verification](polarity_verify.cjs) recomputed sign parity by counting bits, both model evidences by direct sign enumeration, the selected live graph, and two refits on 12 histories. Maximum absolute log odds discrepancy was 1.06e−13 and loss discrepancy below 3.2e−17. It shares the generator and sensor representation. The practice labels and target settings are disjoint. Simulator internals and held-out truth exist inside the host process for grading, so this is an interface boundary, not a security sandbox.

### Can the learner test the inherited sensor model?

In a [development replay](polarity_reopen.json), carrying both the original and revised source transformations through all the candidates increased 32-row error from .01188 to .01283 on identical purchases. Letting this larger search choose its own purchases gave .01229. Using fixed purchases with both gave .01007. None of those contrasts reliably improved the mean. Keeping both hypotheses is insufficient when the investigator never sees a distinguishing outcome.

[Case 9102](polarity_trace.json) explains why. On the eight purchases the largest discrepancy between candidate outputs after calibration was .00375. Four of the 96 withheld questions separated the predictions by over .1, with maximum gap 2.11. None of the 24 available offers separated them by .1. Changing which row was bought happened to reverse the decision in one replay but did not produce a large diagnostic signal.

I therefore gave the learner a [new action](polarity_design.cjs) in an exploratory extension. It can specify a fresh steady measurement. Equalizing all three times and disabling the switch isolates the source transformation. It compares forecasts under its inherited wiring at 2,048 generated settings and picks maximum disagreement. This uses extra simulated reasoning. It replaces the eighth ordinary purchase, leaving the same 16 and 32 total readings. The comparison gets an uninformed steady measurement, the same seven dynamic purchases, the same noise and the same joint search.

On [9102](polprobe_0.jsonl) the old model predicted −1.280, the revised +1.007. The device returned −1.261. The exported learner reverted the revision. At 32, error fell from .16600 to .00168. With a random steady measurement it was .16666. This case motivated the intervention, so it cannot confirm it.

[Across the 96 histories](polarity_intervene.json), designing a probe gave .01081 at 16 and .01005 at 32, against .01384 and .01298 for a random steady reading. The paired 32-row advantage was .00293 [−.00007, .00725]. Using just the comparison on the single probe to decide the sensor version gave exactly the same scores as the two-source search. Compared to keeping all eight dynamic purchases in the original study, 44 improved and 52 worsened. Removing 9102 reduced this latter 32-row advantage from .001835 to .000124. The original fixed-order two-source search achieved .01007 with no new probe. Do not credit general experiment design. The follow-up replay and measurement study cost another 380.692 and 318.185 summed seconds respectively, excluding the detailed trace. These posthoc analyses reuse the inspected sample.

## Decision

Carry forward the paired representation learner and the explicit test for discarding it. Keep fixed acquisition as the benchmark. A large predicted disagreement by itself is a poor objective for an experiment. The outstanding question is whether the learner can learn which disagreement will affect future decisions enough to justify giving up another measurement. Do not infer a better research procedure from recovery of a switch circuit.

## Reproduction

Use Node 24, Python 3 and NumPy in a disposable copy of evidence. The earlier scripts generating contextbase inputs are unchanged. Inputs are archived as contextbase_0.jsonl through contextbase_23.jsonl. The first two development pilots (pilotpol and trustpilot) predate the final panel driver. The final four-history development smoke check is finalpol_dev.jsonl. The primary frozen study and each subsequent analysis have their own outputs.

```sh
for j in $(seq 0 23); do
  i=$((9100+4*j))
  node challenge_history.cjs $(seq "$i" "$((i+3))") > contextbase_$j.jsonl
  node polarity_panel.cjs contextbase_$j.jsonl > polarity_$j.jsonl
  node polarity_rivals.cjs "$j" > polrival_$j.jsonl
  node polarity_reopen.cjs "$j" > polopen_$j.jsonl
  node polarity_intervene.cjs "$j" > polprobe_$j.jsonl
done
python3 polarity_read.py > polarity_results.json
node polarity_verify.cjs 0 1 2 3 8 9 10 11 16 17 18 19 > polarity_verify.jsonl
python3 polarity_rivals.py > polarity_rival_results.json
python3 polarity_reopen.py > polarity_reopen.json
node polarity_trace.cjs > polarity_trace.json
python3 polarity_intervene.py > polarity_intervene.json
```
