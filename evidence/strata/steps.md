# Most of the practice gain can be reproduced by extra optimization

[Initial validation](course.md) · [Matched design](diversity.md) ·
[Full conditional scoring](review/full_reward.md) · [Results](diversity.json)

The initial study compared 100 lessons and 40 updates with 1,000 lessons
and 400 updates. That changed both the data and optimization. Here every
arm after the first row continues from the same early weights and optimizer
state, using identical minibatch order by position.

| Training after the first 100 lessons | Total steps | Immediate | Given a companion |
|---|---:|---:|---:|
| Stop | 40 | 19.405 | 19.298 |
| Repeat identical inputs and returns | 400 | 19.706 | 19.551 |
| Same inputs with newly measured returns | 400 | 19.708 | 19.602 |
| Draw fresh openings, offers and returns | 400 | 19.758 | 19.562 |

Entries give percentage-point gains in predicted exact agreement for
selected questions on 800 exposed validation openings. Each uses the
full conditional practice support on its 16 fixed assessment goals.
The score is computed after selection. It does not score the two-band
deployment. The single-question and companion policies can choose
different words in the same lesson.

Repetition alone achieves 85.2% and 96.0% of the observed improvement
from the first to the last row. The first ratio is (19.7061 − 19.4046)
divided by (19.7585 − 19.4046). New openings beat repetition on six of
eight histories immediately and five of eight with a companion. The
companion estimate favors remeasuring the same offers over drawing
new openings by 0.040 points. These small descriptive differences do
not establish that the diversity of experience materially improves
efficiency. All three mixtures come from the same simulator.

Fresh returns used another 63,464,832 readings and 2,266,804,224
pulses. Repeated returns used no new replies. The diagnostic used
35.62 CPU seconds to reconstruct the initial designs and refresh
their outcomes, 57.60 to fit the three continuations including a
reconstruction of the original updates, and 20.59 for validation.
The 8,640 updates include 2,880 in that reconstruction. All loss
and gradient norm traces and weight fingerprints matched the original
new-opening continuation. These are additional research costs.

The [join check](check_diversity.py) verifies commitments and these
comparisons against the independent ledger for all original actions
and checks the rewards of matching new choices. It reuses the prior
review's sampling implementation. The two newly trained controls
have no separate independent training replay. The analysis is post hoc.

```sh
sha256sum -c strata/diversity.sha256
python -m strata.diversity summary | cmp - strata/diversity.json
python -m strata.check_diversity | cmp - strata/diversity_check.json
```

To rerun from the original local lesson arrays and optimizer files,
use a separate copy with the [course](course.md) outputs and the
compiled value library but without the new diversity archives.

```sh
python -m strata.diversity 0 1 2 3 4 5 6 7
```
