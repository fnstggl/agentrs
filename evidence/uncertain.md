# Which part of experience helped?

[Locked protocol](uncertain_plan.md) at f5546e0d781ed534ade026f0f5698d9af86c510e. All 96 fresh histories, three matched boundary types per history. Lower mean squared error on 96 fresh questions is better. The graph has one more input than in practice. Columns are nested prefixes of the same recipient.

| Inference | 8 | 12 | 32 |
|---|---:|---:|---:|
| No subsequent practice | .054725 | .042507 | .028021 |
| Same 32 rows repeated four times | .033110 | .023663 | .018648 |
| Four practice tasks, original components | .018916 | .010836 | .008902 |
| Four practice tasks, soft component assignments | .018519 | .010745 | .008929 |

**Practice passed against both controls.** At 12 examples the refined learner reduced loss by .012917 relative to repeating the first block (paired 95% interval .007938 to .018697, 83/96 wins), and by .031762 against no further practice (.021713 to .043488). Removing the most favorable history still gives .011459 and .028889 respectively. Four tasks supply four times as many distinct observations as repetition. [The next comparison](diversity_plan.md) holds that count constant.

**The proposed repair failed.** A misassigned point can distort a whole polynomial. The repair estimates the probability of either side using distance to the old split and the two squared prediction errors, then refits both regressions with these probabilities for six iterations. At 12 examples the improvement was .000091 (−.000097 to .000291), 52/96 wins. At 32 the sign reversed. In 76 histories no direct observation of the second component was misassigned. In 17 there was at least one error and the repair averaged +.000401, with five regressions. In three histories no split was recovered and reweighting could not create one. These subgroups were graded with simulator information after inference. Treat them as diagnostic.

The advantage over repetition fell from .014591 to .009719 between 8 and 32. More evidence raised refined loss in 80/288 cases from 8 to 12 and 100/288 from 12 to 32. This supports useful prior experience in a shared simulator. It does not establish an improved learning rate, an efficient buyer or general transfer.

## Work and reproduction

Each history starts with 128 direct examples for each of two components. Three of four arms per world pay 9,216 affine fits for practice. Across all arms there are 7,962,624 practice fits, 161,243,136 recipient candidate fits and 55,296 fresh exported readouts, plus initial component learning, the soft fits, boundary inference and scoring. The 16 exported programs are averaged. All costs count even where a method failed.

A disconnect interrupted the Node run after 45 histories (122.64 summed seconds). All 96 were rerun from the same frozen JS sources in V8 (1,853.169 summed history seconds across overlapping groups). For the 1,620 overlapping losses, largest absolute difference was below 6e-16 and diagnostic counts agreed. Only the complete run enters the estimate. Timings are environment dependent and exclude setup and design experiments.

Follow the [protocol](uncertain_plan.md) for regeneration in a separate checkout. For a fresh check of the committed rows run `node evidence/audit_learning.cjs` and `python evidence/verify_learning.py` with NumPy. See [full contrasts](uncertain_results.json) and [source](uncertain_trial.cjs).
