# Independent recipient and service replay

Run from the evidence directory, using the original CPU software versions.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m allot.review.recipient_check allot
python -m allot.review.service_check allot
python -m unittest allot.review.test_field_check
```

The first two commands each reconstruct the final trained network from
the public practice data. For faster replay, append `work/.cache/allot`
to use an existing weights-only checkpoint. Both routes check its full
double-precision digest against [the training replay](ep_replay.json).
The receipts here used the local weights and a single CPU thread.
The checks reuse that separate learner implementation, the earlier
practice feature reader, the profile and order reviewers, and the
independent aliases D01 interpreter. They use the shared emitters to
reproduce bytes, then compare actual terminal counts against bit-set
matching and fit the display with a rational arithmetic cross-check.
The reviewer also wrote the original challenge buyer. This replay takes
its archived queries as given and checks their readings, costs and use.
It does not independently validate how those queries were chosen.

## What actually transferred

[Recipient checks](recipient_check.json) cover all 16 changed installations,
144 decisions and 18,432 scored predictions. All donor learned projections
replay at 16, including retained states. All nine packet constructions,
attribute maps, 8-reading local projections, candidate squared errors,
acceptance decisions, exact accept-or-fallback choices and locked grades
match. No donor readings enter a recipient calibration. Each comparison
uses the same eight recipient readings. The 1,024 new goal lists are unique
across groups and disjoint from all original goal lists. Twins share lists.

| Path | Queue hits | Flexible hits |
|---|---:|---:|
| Local or deleted | 392 | 262 |
| Intact or restored | 460 | 262 |
| Progress equation only | 392 | 319 |
| Projection only | 460 | 264 |
| Post hoc donor with own eight-reading refit | 385 | 143 |
| Post hoc donor with the executed recipient head | 636 | 618 |

Each column has 1,024 goals. The intact donor changed the graph in two
Queue groups (+28 and +40) and zero Flexible groups. The two Queue gains
also occur with the projection alone. The local rule there already matched
the transferred one. Both the reversed weights and the next group's packet
were always rejected, so their lack of harm is due to fallback. Empty
deletion and no-packet branches both send the serialized empty object.
Restoration repeats the original packet. These comparisons verify
reproducibility and effects of omission, without establishing erasure
from a running system.

The two post hoc rows bypass rejection and use the same unaltered donor
graph mapped to the new attributes. The first fits the graph to the eight
readings. The second applies exactly the two coefficients of the actually
selected model to the donor counts. Those coefficients equal the local
model's coefficients in all 16 installations, including both acceptances.
The 14 rejected donor fits had different coefficients, always preserving
sign. This isolates a material dependence on the fitted display. Keeping
the local head still requires the local computation. Neither alternative
was a committed transfer decision.

Donor prefixes cost 256 readings and 2,976 actions total, compared with
128 readings and 1,312 actions at recipients. Donor collection times
cover the whole 32-reading source tapes. The stored donor fit bill covers
its suite of models. The first intact recipient bill alone includes
5.94 CPU seconds, so warm and cold costs are not interchangeable. No
recorded cap was breached.

## Repeated service

[Service checks](service_check.json) cover all 1,200 decisions, 153,600
goal predictions and 438 distinct program evaluations counted within
cases. Prefixes alone reproduce rule choices, likelihoods, guard outputs,
integer weights, retained-state bytes and digests, rule switches, serialized
models and heads. The incremental ridge comparator also agrees with
full normal-equation reconstruction. Rotated execution orders, stored
costs, eligibility and all grade digests match. None forfeited credit.
The shared acquisition cost was 1,280 readings and 15,760 actions over 40
cases. Recorded inference CPU seconds exclude this common work, readout
and the separately recorded model setup.

| Four requests | Hits at 4 | At 8 | At 16 | At 32 | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Retain three learned sweeps | 3,002 | 3,826 | 4,232 | 4,963 | 4.031 |
| Reset three | 3,002 | 3,869 | 4,198 | 4,694 | 3.910 |
| Reset six | 3,006 | 3,854 | 4,344 | 4,917 | 4.128 |
| Retain three analytical sweeps | 2,957 | 3,828 | 4,178 | 4,944 | 3.807 |

Retained three used a previous state 117 times. In 46 of those calls
the induced program was deployed. The remaining calls deployed static
controls. Three rule changes forced resets. Compared with resetting each
time, carrying state changed 45 programs and 35 hit totals. The one-call
controls both scored 4,694 with identical grade records and no state reuse.

Retained three fell 98 hits behind fresh six on Queue at 16, and 32 behind
on Flexible at 8, each over 1,024 goals. Both exceed the two-point loss
limit. It used 3.10% more CPU than matched reset and saved 2.35% against
fresh six. The registered 20% criterion fails on these recorded totals.
Only fresh six meets the comparable-quality rule at every deadline.

The receipts include all other methods and group-level scores. Under the
screen formula, the 72 recipient and 495 service same-cap score contrasts
have radii 1.411 and 1.573 in fractional units, respectively. All their
clipped intervals include zero. The two post hoc calibration checks are
descriptive. Timings and peak memory are recorded charges. This review
cannot authenticate wall clocks, startup isolation, or physical erasure.
It makes no claim about transfer outside the permutation experiment,
unseen assessments or a scientific gate.
