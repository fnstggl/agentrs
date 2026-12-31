# Information in short commissioning runs

These are prescreen calculations under the [normalized public protocol](../plan.md).
They use no installation records, pilot or practice draws. The random engineering
check has its own seed. Run from the evidence root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest telemetry.review.test_ident
python -B -m telemetry.review.ident
python -B -m telemetry.review.ident_draws
```

The last two print [finite calculations](ident.json) and
[engineering measurements](ident_draws.json). No timings or historical
implementation approvals follow from these calculations.

## Exact experiments without noise

From zero, the two frames [S,0] return the same clean bit twice and
restore zero under both rules. On a miss Posted never changed state.
On a hit the return frame triggers the same hit. This pair technique
by itself cannot reveal the write rule, even with infinitely many
repetitions. Alternating the singleton endpoints of a known edge
gives seven hits after one quiet frame on Adjacent and none on Posted.
One frame is necessarily insufficient. Over all 120 three-edge
graphs on five channels, exhaustive length-one and length-two inputs
give respectively 120 and 240 response classes across both policies.

To check a 16-edge proposal exactly, use two reset traces with frames
the cumulative XOR of eight claimed pair masks apiece. All sixteen
bits must be one. At the first absent pair all earlier hits advanced
both possible policies, so its bit must be zero. Equal cardinality
then proves equality when all bits are one. A third trace identifies
the policy. The reduced check exercises all 28,800 ordered combinations
of installed graph, mode and claimed graph. With noise every finite
answer sequence has positive probability even for false candidates.

To identify the graph without a packet, label the first fifteen channels
by 1 through 15. Each pair lies in exactly one of the 35 triples
{i,j,i XOR j}. Add the fifteen pairs incident to channel 16. Test
these fifty masks, then all constituent pairs of positive triples.
At most sixteen triples can be positive. Thus four [S,0] checks per
trace need at most 13+12 traces. Two openings and one final mode
test give 28 traces, 728 actions. With known Adjacent use eight
cumulative XOR checks per trace and omit the mode test. Then 15
traces suffice including openings. These are noiseless constructions.

## How much does the verifier see?

[filter_policy.py](filter_policy.py) sorts 16 distinct masks in endpoint
order. After both anchors it buys three traces of [pair,0] checks for
the first twelve pairs and one alternating-singleton trace on the first
pair. The bill is six resets, 48 replies, 768 fields and 156 actions.
It flips iff over eight anchor bits differ from the clean anchors,
accepts at least 15 of 24 corrected pair votes and calls Adjacent at
least four of seven corrected mode votes. Only use that mode diagnostic
when the proposal is accepted. An invalid packet raises an error.

**The order itself carries donor information.** It spells out twelve
edges and excludes all other masks up to the last revealed rank. A
solver stripped of the packet on this tape still receives that evidence.
For a correct uniform packet, if the last revealed one-based rank is r,
there are C(120−r,4) equiprobable completions. The probability of this
rank is C(r−1,11) C(120−r,4) / C(120,16). Average residual entropy is
15.181 bits. The schedule has already transmitted 49.570 bits. Keeping
the twelve and filling four legal slots misses only 3.467 pairs on
average. On a match the paid bits depend on mode and noise but reveal
nothing more about those four slots. This calculation assumes a correct
uniform packet. Inference errors in the packet can change these numbers.

For any true 16-edge match the sign error probability is at most
P(Bin(16,.10) ≥ 8), including the complement tie. After correct sign
a rejection requires at least ten errors among 24, and a policy error
at least four among seven. For an independent wrong graph the number
j of installed tested pairs has probability C(12,j) C(108,16−j) / C(120,16).
An upper tail for acceptance uses 2j independent votes with probability
.98 and the rest .10. Adding sign error gives the following uniform
bounds across rates and signs.

| Event | Probability bound |
|---|---:|
| Reject a match | ≤ .000114 |
| Reject or misclassify a match | ≤ .002842 |
| Accept an independent graph | ≤ .000319 |
| Accept a uniform one-swap near miss | ≥ .999266 |

In the last row the old and new graphs are uniform neighbors. With
probability 1/4 all twelve tests hit, otherwise eleven hit. Even the
22 correct positive votes alone suffice with high probability. This
filter is appropriate for distant replacements only. These probabilities
do not control damage from an accepted graph relative to cold selection.

## Limits without donor influence

These bounds require **no packet and no donor dependence in the
purchase policy**. Grant the write rule, rates and sign. Openings
supply zero graph bits. With n remaining replies, even full feedback
cannot recover a uniform 16-edge graph with probability exceeding
2ⁿ / N for N=C(120,16). This is 1.384e−10 at six traces.

For the sharper calculation replace the known sensor by a symmetric
channel at error t=min(f,m)/(1−|f−m|), with rates as fractions.
The original sensor can be simulated by further randomizing that bit.
For d or fewer missing pairs an output can cover at most
B=Σ(j=0..d) C(16,j) C(104,j) graphs. Fix all internal randomness.
For each graph every length-n channel error string corresponds to
one transcript, invertibly, even with feedback. Across all graphs
at most B·2ⁿ error-string entries can yield success. Sum that many
largest weights tʰ(1−t)ⁿ⁻ʰ, multiplicity N·C(n,h), then divide by N.
Sum the resulting lower tails of missing pairs over d=0..15.

| Total traces | Exact success upper, mean over rates | Upper at 10% symmetric | Mean missing lower, averaged |
|---|---:|---:|---:|
| 6 | 4.801e−11 | 4.751e−12 | 5.1694 |
| 16 | .93010 | .45380 | .09015 |
| 32 | .999999989 | .999999894 | 1.18e−8 |

The near-one bounds at 32 convey little. Exact recovery is stronger
than good prediction. The following weaker but architecture-independent
price bound grants arbitrary real forecasts. Draw a second graph G
independently from the posterior of H. For a test mask S the minimum
expected squared error equals (1−f−m)² times the probability H is
quiet and G fires, averaged over all evidence. This follows by
conditional variance and symmetry of the two posterior draws.

For a missing pair e of H, let b other vertices touch its endpoints
through u installed edges. Conditional on e missing, counts of such
graphs are C(14,b) C(b,u−b) 2^(2b−u) C(91,16−u). Among k-sets
containing e, at least C(14−b,k−2) − (16−u) C(12−b,k−4) remain quiet,
by avoiding those b vertices and union-bounding all internal edges.
Clamp at zero and divide by C(14,k−2). The second posterior draw is
itself a legal randomized decoder. Its expected number of missing pairs
is at least D from the tail calculation. Lower-bound
the sum of quiet fractions over G minus H by allocating D errors to
the lowest fractions in the expected histogram of all 104 nonedges.
A random k-set includes a given pair with probability C(k,2)/120.
At most C(k,2) counted pairs occur together. The directed probability
is therefore at least the allocated sum divided by 120.

For Adjacent, the tested difference has uniform size 2..5 with weight
25/48, otherwise the size of the symmetric difference of two independent
sparse frames. For Posted use only the first of 24 frames. At six
traces the resulting mean loss floors are .008989 and .000594,
respectively, to nearest .000001. Neither rules out .97 quality.

## A hard near decision

Consider Adjacent with two disjoint complete components on four and
five channels, seven isolates, and f=m=.10. Replace a uniform edge by
a uniform one of the twenty cross-component pairs. There are 320
alternatives. A positive test can change only if it hits just the
removed pair. A quiet test contains at most one cross pair. Thus every
difference mask changes at most 1/16 of alternatives. The checker
exhausts all 512 relevant masks.

Under the matched graph the likelihood ratio of each alternative is
9 raised to an integer exponent. An informative bit increments it
by +1 on a sensor error and −1 otherwise. Even granting adaptive
per-bit queries, the average exponent z after 32 bits lies in [−2,2]
with expectation at least −.8·32/16. For integer exponents the
secant through −2 and −1 is below the exponential at every possible
value. Taking means gives the mixture likelihood ratio at least
(1+8(z+2))/81. This line stays below one on the stated interval.
Half the expectation of the likelihood ratio clipped at one is
balanced Bayes error. It is at least **.025926** to six decimals.
Under uniform replacement among all 104 missing pairs, the same
argument retains a factor 20/104, giving only .004986 for this graph.

This lower bound concerns decisions. In the conditional 320-case
family the minimum clean population disagreement from the matched
graph is .025673. The posterior variance includes the product of
matched and alternative posterior masses times minimum squared
separation. This product is at least half the smaller mass.
Thus the balanced prediction loss floor from this argument is only
.000213. There is no two-point impossibility claim for transfer Q.

## Wrong graph with correct update rule

For Adjacent and size k, put h=C(k,2), q=C(120−h,16)/N. Under
uniform one-swap replacement, directional disagreement is qh/104.
For independent replacement it is q(1−q). Double by symmetry and
average over the difference-size distribution above. With true sensor
calibration this costs 2.652 and 25.346 Q points in expectation.

A separate engineering check uses 131,072 independent draws. Each
contains a fresh graph and its near and far alternatives, one 24-frame
walk and one independent sparse recording. It measures clean disagreement
and also fits a free oracle head on the same 48 target frames for
each incorrect graph. This gives a lower bound in expectation for
any fixed readout on that graph since the oracle can imitate it.
The squared price scale averages (1−f−m)² exactly over the nine rates.

| Change | Adjacent loss in Q points | Posted loss in Q points |
|---|---:|---:|
| One swap, true rates | 2.65 | 4.10 |
| Independent, true rates | 25.36 | 27.27 |
| One swap, 48-frame oracle | 2.43 | 3.59 |
| Independent, 48-frame oracle | 16.02 | 16.06 |

Simultaneous two-sided 95% Hoeffding radii over eight estimates are
.470 percentage points for raw disagreement and .093 Q points for
the oracle loss. The latter uses the bounded within-bin binary variance
of at most 1/4. Even after this allowance, direct use of the one-swap
graph under Posted falls short of .97 on average. This concerns absolute
quality of that fixed representation. A solver can repair, reject or
ignore the graph. The figures give no guarantee about those choices,
the sampled pilot, or benefit over a particular receiver.
