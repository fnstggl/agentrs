# Separate what changed from whether old knowledge applies

[First plan](https://github.com/fnstggl/agentrs/blob/d857bdb4b3d0646ff7d7d4e60368e488296aa795/evidence/design_plan.md) · [Replication plan](https://github.com/fnstggl/agentrs/blob/2f8de86f7dc040262c91677f33f550baaa483a97/evidence/repeat_plan.md) · [First results](design_results.json) · [Replication](repeat_results.json) · [Replay checks](design_check.jsonl)

**Keep the ability to reconsider both sensor wiring and where a new effect enters. The case for a superior experiment designer is weaker.** Two purchased measurements can guide a useful edit. One very cheap physical idea, switch off the extra input during the first measurement, captured much of the benefit. With more measurements, ordinary passive collection and fresh graph search are competitive. There is no demonstrated improvement of the investigator through additional practice here.

## What the investigator does

The [host](design_host.cjs) has four sensors, each seen at three possible times. A nonlinear circuit maps the four readings to a scalar. A change can move which time matters and add a signed effect at an internal site. The old switch program can be useful or unrelated. Eight steady observations hide timing and turn off this effect. The investigator sees the estimated prior, public settings and replies. The evaluator holds the true circuit, interventions' outcomes and test answers.

The [designer](design.cjs) can set 12 sensor coordinates and one strength between −1 and 1, with an assigned switch setting at each purchase. It records predicted ranges and means before buying. It starts with 24 settings and searches 96 local perturbations. It uses 32 particles from the conditional model, including amplitude, wiring and site. The acquisition model presumes a shared switch rule. The deployed [reader](orientation.cjs) can back away from that presumption.

* Impact rewards separating hypotheses whose other predictions differ greatly.
* Wire maximizes the log fraction of compatible particle mass that shares the same wiring, summed over particles. Compatibility is Gaussian overlap in predicted response. Particles are grouped by their temporal tree, marginalizing the site. Both policies use impact after observing the first outcome. This is a deliberately designed inference rule.
* Zero runs impact with first strength forced to zero. Upfront computes impact twice with different search draws without seeing the first outcome. Blind uses the previously trained [input-only weights](value_weights.json). The prior training used finite pools so blind is being transferred to a different design interface. It has no access to observed replies for choosing settings.

The reader exports a single graph after two purchases. Fit from scratch using the ten observations, then fit that identical graph on all 32 with 22 new shared readings. The fresh fit receives neither fitted parameters nor search history. Throughout, the candidate language is limited to mutations of a prior tree and a site. The earlier learner inferred sensor operations and switch relationships from prior simulated tasks. It did not invent this search algorithm.

## Locked outcomes

Each panel uses 96 fresh source histories, each with a related and unrelated recipient. A is 14100–14195. B is 15100–15195. Mean squared prediction error on 96 held-out questions, lower is better. All comparisons pair by history. Pointwise 95% intervals use 10,000 stratified bootstrap samples.

| Policy | A at 10 | A refit 32 | B at 10 | B refit 32 |
|---|---:|---:|---:|---:|
| Trained blind | .12841 | .11670 | .15585 | .14401 |
| Upfront impact | .12430 | .11166 | .11648 | .10661 |
| Conditional impact | .10158 | .08717 | .09900 | .08577 |
| Zero first | .07981 | .06483 | .09446 | .08040 |
| Wire first | .07656 | .06039 | .08373 | .06893 |
| Wire with first forecast substituted for reply during design | | | .10133 | .08869 |
| Wire with twin reply during design | | | .08560 | .07184 |

**A passed the registered test. B failed it.** Average refit error fell by .02678 [.01529, .03900] and .01684 [.00031, .03582] against conditional impact. In B, related recipients went from .04511 to .05182 at 10 and .03806 to .03827 at refit. The harm upper bounds .02459 and .01806 exceed .01. Unrelated recipients improved from .13348 to .09959 at refit. This is a meaningful difference between the two use cases. The observed wiring match grew from 58.3% to 82.3% in A and 64.1% to 78.1% in B. Site accuracy fell from 60.4% to 58.3% and 66.1% to 58.3%.

The main alternative is a simple way to turn off a confounder. Wire chose exactly zero first intensity on 73/96 and 77/96 histories. With only one remaining informative signed response, its two transfer explanations then have exactly equal likelihood by symmetry. The [diagnostic](design_revision.cjs) checks this identity. Mean estimated probabilities on related versus unrelated cases were .509 and .507 in A, .506 and .502 in B. Wire's B refit gain over zero was .01147 [−.00710, .03867], falling to .00041 without the largest gain. There is no convincing win over that simpler policy.

Feedback matters more clearly for reading than for choosing. In related cases with wire, crossing the two replies during graph selection raised refit error by .12563 [.10108, .15104] and .12567 [.09183, .16383]. In B, crossing only the first response supplied to the designer, then fitting on the two actual responses, raised related refit error just .00177 [−.01077, .01487]. Restoring the response restored the trace and scores. Using the forecast mean changed the second action on 190/192 recipients but the immediate gain of seeing the true outcome was inconclusive. The separate impact comparison beat upfront and blind at both fits in A, but its immediate B gain over upfront had interval [−.00061, .03893]. Do not credit a replicated adaptive buying advantage. Crossed diagnostic calls are additional simulated work.

## What fixed the biggest errors?

The next analyses were chosen after opening both panels. [Structural revision](design_revision_results.json) uses the same two wire probes and six additional observations. Hold all 32 final fitting rows fixed. Allow the investigator to revisit the location of the signed effect, sensor wiring, both, or neither. Every arm can recompute the same graph scores. Changing both uses a fresh batch search on all 16 available rows.

| What can change at 16 | A refit 32 | B refit 32 |
|---|---:|---:|
| Neither, refit coefficients only | .06039 | .06893 |
| Effect site only | .05440 | .06285 |
| Wiring only | .05423 | .05456 |
| Both | **.04341** | **.04337** |

The joint improvement was .01697 [.01060, .02444] and .02557 [.01543, .03761]. It was already visible with no extra refitting rows at 16, .06190 to .04507 and .07021 to .04348. A new observation can overturn both a timing assumption and the site that looked plausible under that timing. Fixing either part too early limits the alternatives. There is no independent confirmation of this exploratory contrast.

[Evidence controls](design_evidence_results.json) use the same 32 final rows. Repeating the two probe rows three times each as if independent gave .06197 and .07182, worse than ignoring repeats. The stronger no-new-data control keeps the graph at 10. Reordering the same eight real responses gave identical mean scores. A cheaper batch search on eight passive readings instead of two designed and six passive readings gave .04462 and .04525 after the 32-row refit. The advantages of active acquisition were .00121 [−.00055, .00346] and .00188 [−.00071, .00519]. Reopening everything at 32 gave .04846 and .04299. These data show that actual observations can repair a structural error. They do not establish that the retained state beats a restart, that designing the probes repays its cost, or that a learner improves its own learning procedure.

## Audit, cost and reproduction

[Replay](design_check.cjs) used just the two recorded settings, with the 22 future inputs withheld from selection, regenerated their outcomes, and refit serialized graphs. All 2,880 immediate and final score pairs matched exactly. This checks the recording and data boundaries with the same simulator. It is not independent evidence about other worlds. The original B results reader still listed two A-only controls and stopped before returning results. Its comparison list was corrected to omit those absent arms. No outcome, threshold or tested policy changed.

The full design policies score 120 settings per purchase. The pool control scores 24. The blind and zero controls run the same scoring loop as wire, even where values can be ignored. The cost of learning the switch program, recovering the sensors and training the prior blind policy counts too. Summed concurrent job durations across A/B were 367.945/342.189 seconds for histories, 240.642/225.771 for source estimates and 168.918/211.017 for the multi-policy tests. Added replay, revision and evidence panels cost 67.904, 70.224 and 79.518 summed seconds. These are incomplete lifetime costs. No wall-clock or cost-to-quality win is claimed.

From a disposable evidence directory use Node 24. The archived inputs can be regenerated with challenge_history.cjs on sequential blocks of four IDs, then value_source.cjs. Use experimentbase and design_src for A, repeatbase and repeat_src for B. Timings vary.

```sh
for i in $(seq 0 23); do
  node design_panel.cjs design_src_$i.jsonl > design_raw_$i.jsonl
  node repeat_panel.cjs repeat_src_$i.jsonl > repeat_raw_$i.jsonl
done
node design_read.cjs > design_results.json
node repeat_read.cjs > repeat_results.json
node design_check.cjs $(seq 0 47) > design_check.jsonl
node design_revision.cjs $(seq 0 47) > design_revision.jsonl
node design_revision_read.cjs > design_revision_results.json
node design_evidence.cjs $(seq 0 47) > design_evidence.jsonl
node design_evidence_read.cjs > design_evidence_results.json
```
