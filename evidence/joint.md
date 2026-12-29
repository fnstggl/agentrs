# Fit the response change before blaming the wiring

[Prospective test](https://github.com/fnstggl/agentrs/blob/75053ab4b24c190017bb14f40b98f2fca73db786/evidence/joint_plan.md) · [Ranker](joint.cjs) · [Experiment](joint_panel.cjs) · [Paired estimates](joint_results.json) · [Direct checks](joint_verify.jsonl)

**Joint diagnosis reduced mean squared error by 33.0% at 32 observations relative to ordinary reopening.** 96 fresh simulated histories with three related recipients each. All 288 graphs face the same observation budgets across methods. The gain is concentrated in 20 changed decisions. Nineteen improved, one worsened. One history (8123) accounts for about 56% of the net improvement. With the largest winning history removed, the mean gain is still .001351.

| Wiring decision | Exact / 288 | MSE at 24 | MSE at 32 |
|---|---:|---:|---:|
| Ordinary at 16 | 244 | .014766 | .013719 |
| Ordinary reopened at 24 | 259 | .009655 | .009239 |
| Joint at 16 | 268 | .007302 | .007031 |
| Joint with first purchases repeated | 266 | .008244 | .007835 |
| Joint with next replies from a sibling | 119 | .062758 | .057960 |
| Joint with displaced syntax weights | 266 | .008963 | .008653 |
| Joint at 24 | 277 | .006324 | .006191 |
| Mean of joint and ordinary predictions | — | .006997 | .006769 |

At 32, paired gains against ordinary reopening, displaced expressions and replay were respectively .003048 [.000734, .006905], .002461 [.000261, .006216] and .001644 [.000319, .003182]. All planned overall comparisons passed at both horizons. On the shifted-only subset, the 32-row advantage over the initial joint decision was just .000039 [−.000623, .000570]. Most of the improvement from later observations over that initial decision came from avoiding false edits on unchanged wiring. Nine recipients lacked the correct graph among the candidates. They contributed 27.7% of the joint error.

**Example.** In [8173, first recipient](joint_18.jsonl), ordinary reopening switched input 0 to 8, which reads the same sensor two time slots away. Joint inference with the later real observations retained the correct input. Repeating the first purchases instead selected candidate 16. With identical real measurements in the final fit, errors were .084955 for ordinary, .011152 for joint and .109927 for replay. This example was picked after analysis.

The locked comparisons establish that the learned expressions help against the displaced set. They do not distinguish a useful learned vocabulary from the same vocabulary specified by an engineer in advance.

## What changed

The old investigator first scored each candidate wiring without the new internal response, then let the winner acquire an internal correction. That order forces the wiring to explain both failures. Here each of the 21 possible wirings is paired with two estimates of the source operation. Each pair may use no edit, or any of 12 high-prior expressions, each at ten amplitudes. The expressions are ranked by weights learned on earlier problems. They can modify the root or an internal node. The tree language, sensor groupings, edit grammar, amplitude grid and budget are supplied.

For each wiring sum the evidence of these programs. Each likelihood integrates over possible unreliable readings and fits a slope and intercept. Select one wiring by this sum. Discard the fitted parameters. Use the same full internal program search for every selected wiring on the recipient's 24 real measurements. Freeze the returned roster. Fit its readouts afresh at 24 and 32. The last eight measurements change only the fit. The roster still averages competing internal corrections and two estimates of the source response. Exact recovery refers only to the base wiring.

The single-change hypothesis is strong. Four known signals each have three time positions. The shared initial eight readings repeat each signal over time, so they cannot identify its delay. The simulator changes one delay in two of the three recipients. In all three a node changes its response. The first 16 purchases are fixed. This tests revision and gives no credit for active choice. Histories are independent units for the paired comparisons conditional on the common priors. No new environment family or human data were used.

## Costs and checks

A joint score at 24 evaluates 5,082 program and amplitude combinations per recipient, with 301 reliability patterns each. Ordinary reopening needs only 42 base combinations. The displaced syntax prior, exchanged replies and replay use the full search sizes. All arms then incur the same internal search procedure, though the size of the frozen roster can differ. The study shares identical calculations between arms. Input history generation, earlier training, failed work, verification and recovery are outside row timing. Earlier practice costs apply as in [the preceding study](confirm.md). No end-to-end cost win follows.

[Independent refitting](joint_verify.cjs) recomputes marginal scores by directly solving weighted regressions for each reliability pattern. It shares the source reconstruction and graph evaluator. The [Python reader](joint_read.py) checks the recorded decisions, equal predictions by loss for shared decisions and paired intervals. The decision code also checks ordinary rankings against the earlier scorer and exact restoration when the original readings are supplied again.

## A stronger challenge to the interpretation

After the test, I inspected both priors. [Twelve practice histories and 96](motif_train.cjs) had selected exactly the same 12 internal expressions. The [additional test](joint_controls.cjs) used each prior and then a hand-built alternative with the same expressions, uniform mass, and a sampled tanh curve. All three rankers considered the same number of paths. This is a privileged control selected after measurement. It tests whether the learned weights are necessary once the family is known. It cannot tell us whether a designer could have anticipated the right family. The final internal search still uses the shared learned model in every case.

| Ranker | Different wirings from full | Exact / 288 | MSE at 32 |
|---|---:|---:|---:|
| Prior learned on 96 | 0 | 277 | .006191 |
| Prior learned on 12 | 1 | 277 | .006038 |
| Hand-specified prior | 0 | 277 | .006191 |

[Results](joint_control_results.json) · [Reader](joint_controls.py). Identical choices reuse the identical deployment score. The early ranker differs only for 8129. The hand-built ranker matched every decision. Keep the joint search. Withhold credit for better wiring from longer practice in this test. A harder question is whether a learner can identify which response vocabulary to use across changing environments without being handed a near-perfect vocabulary for all of them.

## Reproduction

Use Node 24.24.0, Python 3 and NumPy in a disposable copy of evidence. The inputs were generated with challenge_history.cjs on contiguous four-ID blocks from 8100 through 8195 and archived as jointbase_0.jsonl through jointbase_23.jsonl. No recovery-runtime data were used here.

```sh
for i in $(seq 0 23); do
  node joint_panel.cjs jointbase_$i.jsonl > joint_$i.jsonl
  node joint_controls.cjs joint_$i.jsonl > jointctrl_$i.jsonl
done
python3 joint_read.py > joint_results.json
python3 joint_controls.py > joint_control_results.json
node joint_verify.cjs $(printf 'joint_%s.jsonl ' 0 3 6 9 2 5 8 11) > joint_verify.jsonl
```

Eight sampled histories checked 504 wiring scores to recover the top two and 48 deployed losses. Maximum top-two log evidence difference was below 2.5e−13. Maximum loss difference was below 6.3e−16. The verification reuses the same simulator. This establishes agreement between two computations on those samples.
