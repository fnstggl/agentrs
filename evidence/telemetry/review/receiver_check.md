# Replacement logger replay

This [reader](receiver_check.py) checks the [transfer diagnostic](../transfer.md)
against the public receiver archives. I authored the conventional search.
Its proposed cold graphs, large-family evidence estimates and active
orders are inputs. The reader does not run or certify that search. It
uses the separate [source arithmetic](telemetry_source.py),
[VM reader](telemetry_vm.py) and [score checker](telemetry_check.py).
From the evidence root, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest telemetry.review.test_receiver_check
python -B -m telemetry.review.receiver_check
```

The second command prints the [receipt](receiver_check.json). It includes
archive digests, scores by source case, all forced arms, costs and harm
counts. The six [synthetic tests](test_receiver_check.py) exercise
malformed fragments, altered orders, vote thresholds, sensor integration,
the physical reset and transmission billing.

## What the checks establish

* Each receiver uses the donor 1,000 indices earlier with the same case
  name. The peak bytes match the source's graded 16-trace artifact.
  An independent D01 dataflow reader recovers the ordered slot arguments.
  Rebuilding packet bytes and all seeded replacements gives the logged
  packets. The physical channel permutation and nonzero reference produce
  the same display probabilities as normalized execution with rotated
  rates, inverted display and changed clock. The physical simulation
  reproduces all 80 purchase histories and all 40 goal records.
* Active orders include 160 pre-reply commitments on 124 distinct
  prefixes. Every repeated history has the same decision digest.
  These internal links cannot authenticate chronology or exclude
  unobserved information. In the acquisition code the active proposal
  takes only the two prefix lists. The donor supplies the other schedule.
* For a table of observation counts a,b,c,d at event and reply
  combinations 00,01,10,11, the marginal numerator is the sum over all
  18 percentage level pairs u,v of
  `(100-u)^a u^b (100-v)^c v^d`. Divide by `18 × 100^(a+b+c+d)`.
  This gives exact integer comparisons of the two clock likelihoods.
  The no-packet denominator uses weight .4 on pair 3, .2 spread over
  the other 119, and .2 each on the two recorded estimates for larger
  graphs after the specified correction. The largest absolute log
  discrepancy is below 2.85e−14. All choices agree, including forced,
  deleted and restored releases. **Pair 3 can never clear the threshold.**
  Its denominator includes .4 times the same likelihood, bounding the
  ratio by 2.5. Admission remains a heuristic for larger graphs. These
  estimates supply no exact null error guarantee.
* The reader checks all 680 released programs and their 32,640 paid and
  2,088,960 goal outputs by typed integer execution and direct graph
  semantics. Calibration and losses use rational arithmetic. All byte
  and prediction digests agree, with peak Q error under 8.55e−15.
  The largest program used 200 nodes, 17 cells and 6,888 charged entries.
  The billed paths all met the caps.

## Findings

Each row averages eight paired groups. Case labels are those of the
donor. The receiver uses the opposite clock on the last two rows.
The first three columns of scores use donor-independent active orders.
The last three use orders carrying information about the donor.

| Source | Active cold | Intact | Near | Offer cold | Decoded | Offered |
|---|---:|---:|---:|---:|---:|---:|
| Plain | .99913 | .99913 | .99913 | .99920 | .99920 | .99920 |
| Reverse | .99952 | .99952 | .99952 | .99862 | .99862 | .99862 |
| Rewire | .99913 | .99913 | .99913 | .50547 | .99876 | .99876 |
| Adjacent | .80254 | .98923 | .92968 | .84984 | .89507 | .98875 |
| Posted | .82782 | .93875 | .92204 | .89290 | .90835 | .95849 |

Intact improved 15 changed cases and tied one, averaging +.148803
over active cold. Ten donors matched the installed pairs exactly.
Of six incorrect donors five improved, one tied. Neither wrong nor
unrelated fragments were admitted. Fourteen of sixteen near packets on
changed cases were admitted. One reduced Q by .005208 at 361504,
source Posted. Forced independent wrong packets reduced Q by over
.02 on 14 of 16 changed cases and all 24 simple controls.

The offer order disclosed all 24 singleton identities. For larger
graphs it disclosed twelve exact members and excluded every unshown
pair through their last rank r. The first-four completion missed 51
transmitted pairs in 16 cases. The count of possible completions is
`C(120-r,4)` with one-based rank. These are support counts, with no
assumption that fitted donor packets are uniform. Pair resets and the
final clock probe give the same clean signal under each completion
with a common clock, if the installed graph equals that completion.
Decoding reduced Q relative to offer cold at source Posted 361505 and
361507 by .036787 and .007640. Full packets improved over decoding in
all 16 changed cases by .071909 on average. This comparison measures
the additional packet against one particular completion. The large
Rewire gain against offer cold is entirely reproduced by decoding.

Each schedule cost 6,240 actions and used 280 actual packet bytes.
Active and offer recorded 56.032 and 30.972 CPU seconds respectively
including extraction, purchase, shared fits once, treatment extras
and grades. Peak billed fit paths were 1.460 and 1.336 seconds.
Goal generation used another 1.104 seconds. Prior peak paths total
31.602 seconds across 40 source fits, counted once if included. These
figures check recorded accounting only. They exclude historical acquisition,
unmetered orchestration and setup. The decoded comparator consumes
donor-dependent orders, even when its fit omits the packet fee.
Eight development groups and shared twins support no independent
population, safety or learning claim.
