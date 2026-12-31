# Geometry, exposure and a reduced exact reference

These are mathematical and synthetic checks. They use disjoint random streams and two small hand-checkable pairs. The reduced calculation is a diagnostic on an explicitly restricted support. It is unsuitable as a score or ceiling for the full surface distribution.

## Shortest distinctions

Let N(q) be the static nearest handle, with ties going to smaller position. From state h a sample either retains h or goes to N(q). Retention holds when the pair (squared distance to h minus credit, position of h) is at most the unmodified nearest pair in lexicographic order. The review computes the two integer ranks as 256 times distance plus position. This permits an exact product-state breadth-first check using at most 64 reached pairs of states. Each visit checks all 256 samples. Reaching a different color yields a shortest distinguishing word, and exhausting the queue proves equality at all lengths.

Every handle in a full Capture draw can be prepared in one sample. Aiming at the handle works except for the two allowed sites at squared radius 16 where the origin wins the tie. Aim one cell farther out there. The minimum spacing excludes a competing nearest handle. A horizontal or vertical edge joining nearest cells of different colors must exist because each handle owns its center and the surface is connected. Across such an edge the two cross-distance gaps sum to twice the difference in one coordinate of the centers, at most 30. At least one gap is at most 15. Prepare the opposing winner and aim at that endpoint to retain it. Preparing the static winner instead gives a different bit at the same endpoint. Thus a two-sample context always suffices to rule out a memoryless response, when the geometry is given. Discovering the context from noisy observations is another question.

For each pair below, the first four sites have color zero and the remaining four color one before sorting by position.

* With common sites `0 98 208 144 135 155 174`, place the last handle at 238 or 254. Every word through length three agrees. The legal order `12 221 10 7` gives 1111 and 1110. Thus even the fourth reading can matter.
* With common sites `0 64 112 160 51 54 58`, final sites 62 and 63 are behaviorally equivalent for every horizon. Exact location recovery can be impossible while perfect prediction is possible.

These certificates do not establish that four samples separate every inequivalent pair. They were selected by synthetic layout search. Their verification does not depend on the search.

## Exact recovery under arbitrary adaptive purchases

Even granting the changed law and polarity, any one unordered colored arrangement has mass at most

```
p = 7! / (35 × product over j=0..6 of (241 − 25j)).
```

The origin permits 241 sites, and each further exclusion removes at most 25. Sum over at most 7! acceptance orders and use the equiprobable 35 colorings. The openings carry no further information after conditioning on these gifts. Fix their noise and all policy randomness. With n further bits, the decoder guesses at most one target per visible transcript. For a fixed target each noise string determines the transcript uniquely, even under feedback. A particular noise string therefore contributes at most its own probability in successful mass across transcripts, and all noise strings together have at most 2^n p units of prior weight. Fill those units in decreasing noise probability, allowing fractional last weight. At 16 orders n is 56 and maximum exact success is at most .486220. At 32 the same calculation gives .99999958, nearly vacuous. Neither is a bound on highlight accuracy.

## Genie and posterior checks

On 512 full-distribution fixtures, revealing everything except which of two equiprobable laws operates leaves a binary decision. For a fixed schedule only its d differing readings matter. The Bayes error is the upper half-tail of Binomial(d,.05) with half weight on ties. If the true clean goal words differ on fraction u, the expected accuracy ceiling is 1 minus that error times u. With arbitrary later sign calibration on an early feature, replace u by min(u,1−u) by the triangle inequality on Hamming distance modulo sign. These are exact conditional bounds averaged over the sampled layouts on one synthetic goal panel. They do not constrain all purchase policies.

At 16, dispersed commands give 1.97 differing bits on average and .1051 classification risk. Local trajectories give 5.36 and .0144. The corresponding accuracy ceilings .9918 and .9990 are loose. Law disagreement averages .0565 on jumps and .1160 on walks. Locality can clarify the law while hurting localization.

For a small exact reference, `reduced.py` retains seven nonhome handles and restricts proposals to 11 sites. Uniform sequential acceptance yields 113 legal sets of masses 1/330, 1/99 or 7/1320. All 35 colorings and both laws are retained. Include the three controls and give each family prior .2, pooling the two literal polarities at threshold 8. This gives 15,838 signed hypotheses. Likelihoods and projection use float64 over complete support with first-index ties within 2e-13. The prediction actions are restricted to these templates with the prescribed paid majority sign. The unrestricted upper score picks each tick independently. Projection maximizes expected agreement on a fixed 3,072-tick synthetic measure. A separate disjoint panel supplies the columns ending in `fresh`, including path-specific accuracy. For the chosen 16-order template, summing two binomials integrates all possible late outcomes for the refit sign. The selected cold point uses the realized 32-order transcript.

| Schedule | Changed law | Fresh at 16 | Frozen at 32 | Cold at 32 | Exact signed template at 16 |
|---|---|---:|---:|---:|---:|
| Dispersed | Nearest | .98358 | .98358 | .99742 | 54.72% |
| Dispersed | Capture | .97142 | .97142 | .99514 | 40.00% |
| Local | Nearest | .96671 | .96671 | .99568 | 37.74% |
| Local | Capture | .94799 | .94799 | .99132 | 27.27% |

These are 240 synthetic mixture draws, including 53 Nearest and 55 Capture. Both schedules use the same underlying mixture draws and noise. Grouping by true class is evaluator-only. The figures describe this reduced prior. Full latent uncertainty and useful accuracy can coexist.

## Reproduction

Use the evidence root, the project Python environment with NumPy and assertions enabled. The geometry pass took .52 CPU seconds and the reduced pass 4.01 CPU seconds, peaking at 471,688 KiB. Timings and high-water measurements vary. No fitting, paid orders or compiled deployment from the study are imported.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest snap.review.test_geometry
python -B -m snap.review.geometry
python -B -m snap.review.reduced
```
