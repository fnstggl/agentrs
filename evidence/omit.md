# What changed when the learner assigned observations differently?

[Locked parent experiment](alternatives.md) · [Post hoc calculations](omit_results.json) · [Controls](omit.cjs) · [Crossed execution](cross_omit.cjs) · [Reader](audit_omit.py)

This is a diagnosis on the same 96 paired histories. It adds no independent confirmation. The original buyer supplies the same four IDs and true replies to all arms. Each receives the same 8 settled rows and the same 32 rows for the final cold output fit. The selected tree stays fixed across both fits.

## Where the gain came from

The original rule fits each response curve with every observation on its estimated side. The repaired rule weights those observations by how well their outcomes agree with the curves. Both use identical component data and the same geometric boundary. Cross the rule that selected the tree with the rule that estimated its running components.

| Selection | Execution | 12 examples | 32 examples |
|---|---|---:|---:|
| Original | Original | .024593 | .022143 |
| Original | Repaired | .023413 | .021312 |
| Repaired | Original | .018380 | .017121 |
| Repaired | Repaired | .016745 | .015576 |

With the original components, changing **only which program was chosen** lowers 32-row MSE by .00502 [.00137, .00957]. With repaired components it lowers MSE by .00574 [.00136, .01149]. The interaction interval includes zero. With the original choice, repairing execution alone reduces error by .00083 [−.00007, .00192]. The reward depends strongly on how estimates shape the next decision.

Only 19 of 192 programs change. Eleven change only the time indices they read, seven also change the operation tree or its input wiring, one changes only the latter. Nine go from incorrect to exact delays and one loses exact delays. With original execution, the changed decisions help 10 histories and hurt three at each fit. Most histories are ties. These are selections inside a supplied bounded program language.

## Why the rule was vulnerable

[Simulator-only diagnosis](attribution.cjs) after each estimate compares assignments with the generating branch. Align the left/right names by boundary normal. In 91 histories with a detected split, the estimated boundary misassigns 236 of the initial 8,736 observations (2.7%) and 378 of the 2,912 actively targeted observations (13.0%). The learner deliberately probes the region where the side is uncertain. A useful measurement for finding the boundary can contaminate the fit of the response on either side.

After the six updates, recomputing the most likely side using the response gives 142 and 148 mismatches respectively. This measures in-sample assignment after fitting. It does not recover a hidden label at deployment. The remaining five histories use the fallback and stay in the loss comparisons.

## Simpler explanations

Every arm keeps all 32 targeted probes for estimating the switch when it detects one. Only the response fit changes.

| Response fitting rule | 12 | 32 |
|---|---:|---:|
| Keep the old coefficients from before active probing | .052658 | .021663 |
| Hard refit on the first 96 | .021950 | .019411 |
| Soft refit on the first 96 | .018238 | .016841 |
| Hard refit excluding observations within .04 of the estimated boundary | .017528 | .016162 |
| Soft refit on all observations | .016745 | .015576 |

The simple exclusion rule recovers about 91% of the mean 32-example gain. The remaining difference is .00059 [−.00042, .00167]. Soft refitting on only the first 96 also leaves an uncertain gap. The evidence supports addressing unreliable assignments and reselecting the computation. It does not establish that the six-step update is needed, that probes are unnecessary for estimating the switch, or that a learned research procedure improved itself.

## Reproduction and cost

Use the archived parent records. The diagnostic evaluates only the final search on fixed purchases. Each of six variants scores 46,656 programs per recipient (53,747,712 final candidate fits in all), screens 576 compositions per history per variant, fits 16 proposals for selection, and scores refits on both its own tree and the original tree. Crossed execution adds a separate recursive evaluator for all four cells. Component fitting effort differs. The paired intervals use the same 10,000 history draws as the parent. Model choices and intervals here are exploratory.

```bash
cd evidence
for k in {0..5}
do
  node omit.cjs $(seq $((104200+16*k)) $((104215+16*k))) > omit_$k.jsonl
done
node attribution.cjs > attribution.jsonl
node cross_omit.cjs > cross_omit.jsonl
python audit_omit.py
```
