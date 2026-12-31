# Constructive conventional ceiling

The conventional routine uses the registered purchases in `rival.md`. From the evidence root use

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest pyramid.test_rival
python -B -m pyramid.rival_proof
```

These commands assume all modules are installed under `pyramid`. The code also runs beside its tests in another package via relative imports. The dependencies are the standard library and NumPy. The proof uses independent fixtures and a direct thirteen-remainder simulator. No panel readings or targets enter the buyer, reconstruction or checks.

## Probes

Let F be the tree of integer floors on one vector, extended to arbitrary nonnegative integers. Increasing every leaf by an integer c increases F by c. Over t frames, the cumulative Carry output is F applied to the cumulative leaf vector. At each node, three times the sum of its quotients plus its last remainder equals the sum of all its inputs, by telescoping from reset. Applying that identity from the leaves to the root proves the claim.

For a coarse test, start at a spatial constant and subtract 3 at one reference while adding 3 at one or two other wires. At the bottom level each perturbation divides exactly. The total perturbations in the affected groups of nine are one negative unit and up to two positives. The next division gives a decrement only if both positives miss the reference group, or the one positive misses it. No positive group can gain a whole output unit. The root therefore decreases by one precisely on a miss. Replacing 3 by 1 instead tests membership in the same bottom triple. In that case the first division already gives either a zero vector of changes or a single decrement, which reaches the root.

Let v be this vector of signed perturbations. Buy 3+v on Drop. On Carry buy 3+v−u, where u is the previous perturbation and starts at zero. The cumulative readings become 3t+v, so subtracting 3t from the cumulative answer gives exactly the same binary test. No coarse wire changes directly from positive to negative or vice versa within a batch. The two possible coarse anchors and positive sets in a confirmation batch also respect this rule. Fine differences require at most two units. Pad with a zero perturbation. Every physical field is in 0 through 7. All four choices are fixed before seeing the corresponding four answers.

The first display calibrates reversal. Start purchase three with constant 3 and a unit deficit at wire zero, then a unit surplus there. Tap gives (3,3), Carry gives (2,4), and Flat or Drop gives (2,3). To identify the tapped wire, for each of five binary digits distribute 26 units among the positive wire indices with that bit, giving each selected index at least one. The displayed quotient after decoding is that bit. The remaining two frames of purchase three test coarse membership of wires 1 and 2 relative to zero. On Carry their second cumulative comparison asks whether both belong, because the single negative magnitude doubles. Use its individual answer only if the first comparison succeeded.

## Worst case

Each group-of-nine reference search maintains individually known answers, untested singles and disjoint pairs known to contain at least one match. If n singles, m positive pairs and r members remain, the completion count is the sum over t of

```
C(m,t) 2^(m-t) C(n,r-m-t).
```

Here t positive pairs contain two matches. Choose marginal tests closest to a half split among available singles, fresh pairs and members of unresolved pairs. Tests in a batch address disjoint unknowns except where both members of an existing positive pair can be finished. Apply known group size after the batch. The first reference's search reserves enough remaining capacity for direct singleton tests even if a new OR discovers no individual membership.

The finite check in `rival_proof.py` enumerates 5,956 answer transitions of the first reference search. It retains one example per batch number and count state (n,m,r). Target identities do not influence the test types, overlap pattern or count transitions. Pending pairs are exchangeable, and any separately queried second members are matched to the first at the same queue position. The check tries every bit pattern including impossible ones and retains every consistent successor. For every unfinished successor, n+2m is at most 32 minus the frames already spent after the prelude. Every feasible first group closes within eight purchases.

Use one reference from the 18 nonmembers to classify the remaining 17 wires directly, with the third group fixed by complement. Flat always gives high comparisons. If the first group is internally impossible with all high responses, select Flat. Otherwise, when no measured miss has yet occurred, spend one additional frame in this second search checking a known nonmember against the original reference. A high result there identifies Flat. The second search costs at most five purchases. Thus the two openings, one prelude, eight first batches and five second batches suffice by 16.

Each known group of nine has 280 unlabeled partitions into triples. The finer comparisons now affect only one local partition. Maintain all compatible partitions per group. Until the twentieth completed purchase, favor a group with a large unresolved set and greedily split as many currently unresolved hypothesis pairs as possible within each batch. From the next purchase onward, use all still-ambiguous direct comparisons of the first uncertain reference, up to four at once. Resolving a reference fixes an entire triple. One anchor needs at most eight tests and the next needs at most five, with the third triple then forced. Thus four full purchases per group always suffice, even if previous questions provided no help. A spare partial batch can only advance the following group. Twelve purchases from 20 through 32 suffice for all three. The reduced test confirms all 280 local partitions resolve in two or three direct batches starting from full uncertainty. Additional measurements after recovery are legal fixed diagnostic inputs. Recovered structures are checked against all purchased answers.

## Remaining ambiguity and early selection

Both kinds of pairwise membership can be tested, so any distinct hierarchy has a distinguishing recording. There are 27! / 6^13 = 833,712,928,048,000,000 equally likely hierarchies under uniform shuffling. Conditional on either tree mode and orientation, this protocol obtains at most 54 informative binary observations by 16. Later diagnostic frames after exact identification are already determined. Hence exact identification by this buyer has probability at most 2^54 divided by the hierarchy count, about 2.161%. This is specific to these binary probes and exact behavioral recovery. It does not bound the average fraction of correct frames or another buyer using other measurements.

All compatible local partitions have equal prior weight. For an unresolved fit, take the product of local alternatives or sample 3,072 without replacement if larger. Project to an actual candidate maximizing agreement with this set on 192 synthetic 12-frame recordings from the public mixture, generated with a fixed independent seed. Ties use the first candidate. This approximate decision need not maximize population quality. The work record gives charges at the prefix, logical comparison counts following the prelude, surviving support, numbers of synthetic frames and model evaluations when needed, and verified frames. The fitting routine specializes to this buyer and may reject different schedules. Replaying prior choices in the buyer consumes CPU but no additional observations.

The 24 invented permutations per law in the fixture receipt were all recovered exactly between purchases 17 and 20. The mean early fractions correct were 0.91075 on Drop and 0.83803 on Carry. The largest observed CPU times were 0.299 seconds per full trajectory and 0.235 per fit, excluding graph export. Peak process memory was 60,700 KiB. Clocks and high-water marks are machine-dependent. These are internal construction checks on synthetic fixtures. The conventional ceiling at 32 follows from the controlled tests independently of those estimates.
