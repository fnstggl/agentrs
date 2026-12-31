# Independent flood challenge

The buyer uses a known two-tray flow model, conditional capacity fits, graph proposals and a conventional placement rule. It gets a function that answers paid input words. It has no access to source identifiers, seeds, true means, goal labels, capacities, links or state. The auxiliary words come from fixed independent randomness and the published input law. This is a development falsifier for the practical score, with no representation-learning or promotion claim.

## Exact result without noise

Use the required two openings. At each site i apply six maximum inputs, with drying on every tick, on a separate reset. Divide noiseless measurements by the common signed gain. A sink of capacity b gives 43−b. A source of capacity a feeding capacity b gives 38−a−b on Direct and 32−a−b on Transit. Indeed, the source retains a and loses five via evaporation. Its first overflow is at least two, and each subsequent overflow is seven. The receiving sink retains b and loses five via evaporation on Direct. On Transit it loses only four, but the final seven have yet to arrive.

All eight values are equal on the controls. Mass has a nonzero first opening and Local has zero. For structural cases the four smallest magnitudes identify sources, whose counts range from 20 through 34. Sinks range from 37 through 41. One source to sink ratio identifies the integer counts and hence the gain. Two distinct sink denominators in this range are coprime except 38 and 40. Equal ratios with coprime denominators would force a source count at least 37. The exceptional reduced ratio 19 to 20 also has no multiple fitting both source counts. The 75 possible ratios are checked exactly.

This recovers every sink capacity. If source i gave count m_i, the inferred pair capacity E_i is 38−6ℓ−m_i for delay ℓ in {0,1}. Subtract the sum of sink capacities from the sum of E_i. This must lie in [8,24], so only one timing can work, since changing ℓ changes the sum by 24.

Now test a candidate link i to j by alternating i,j,i,j,i,j, all maximum volume with drying. The true paired case gives 39+ℓ−E_i. An unrelated sink j gives 36−E_i−c_j. The source alone loses a+4 by its last input. On an unmatched query its sink loses b+4, since the deliveries occur at 1,3,5 or 2,4,6. Its first overflow is at least two so even the two intervening dry operations are charged in full. The separate sink loses c_j+4. On a matched query the receiving sink instead loses b+5−ℓ with last input at six. This gives a matched bonus of 3+ℓ+c_j. Eliminate one sink after each source, choosing the last by exclusion. At most 3+2+1 further measurements identify all links. Then a_i = E_i−c_j for the chosen j. The total is at most 16. The proof covers all legal capacities. The executable check covers all 3,360 graph/timing combinations at equal capacities, all 1,000 local count identities indexed by two timings, three capacities and four words, plus invented unequal-capacity examples.

## Exact identification with noise

Any two finite adaptive transcripts under a common policy have overlapping support in the Gaussian model. More sharply, grant all parameters except one sink with equally likely capacity 5 or 6. The source never depends on the sink, so the two versions receive identical supplies. The difference in storage starts at zero and never exceeds one. An extra unit of collected water from the smaller sink leaves both full. Erasing that unit of storage difference requires six subsequent dry ticks, so a word of length at most six can produce at most one extra unit. The finite check enumerates all reachable joint states and count differences. Inflows of at least six can be collapsed to six for this check because both sinks become full and the spill difference is unchanged.

Set σ = 1.25. The mandatory openings convey no information about this bit. Each later observation has mean separation at most g, the gain magnitude. To simulate any such conditional measurement, start with an independent normal observation of means ±g/2 and variance σ². Multiply by the signed separation divided by g, add the two means' midpoint and independent normal noise to restore variance σ². This works sequentially given the already simulated history. Thus the best possible equal-prior error after n purchases is at least Φ(−g√(n−2)/(2σ)). Repeated single maximum inputs into that sink attain equality. At g = 0.85 this is 10.17% at 16 and 3.13% at 32. The bound concerns exact capacity recovery in the stated subproblem. A two-unit tolerance can hide many such errors.

## Noisy measurement and selection

The fixed solver digest is in flood_plan.md. The first ten purchases match the noiseless experiment. Estimate sign from the sum of the eight floods. Conditional on this sign and 48 interior gain midpoints, enumerate both timings and all directed matchings. For each link average its two Gaussian likelihoods' product over all 25 capacity pairs. The product over four links gives the marginalized graph likelihood because each solo measurement concerns exactly one link. The implementation assumes equal law weights, including sign-compatible controls. It fixes the likely sign, rounds gain integration to the grid and irreversibly chooses the control branch if its mass exceeds half. That branch distinguishes mass and Local by six distinct maximum inputs compared with mean solo response, then buys repeated six-input no-drying calibration lines.

For structural cases draw 1,536 graph and gain particles with conditional capacity draws. Integrate over gain on the grid after each new reply. Resample by the likelihood increment, draw the current gain and update one edge's two capacities at a time conditional on all other edges and that gain. Then propose swapping two sinks, reversing an edge or toggling the timing. The proposal on ordered links with site capacities held fixed is symmetric. Use the ratio of likelihoods marginalized over gain. Finite resampling and one sweep per step can lose alternatives. No exact posterior or discovery guarantee follows.

At each step take 384 particles and predict all 1,068 candidate words with precomputed per-edge counts. For each query let V be its empirical variance over these draws, B the between-graph variance and C the mean squared covariance with 48 auxiliary expected readings. The first six choices maximize B/(σ²+V−B) plus 0.15 times C/(σ²+V), after separately normalizing the scores by their maxima plus 10⁻⁶. Later choices maximize only C/(σ²+V), the squared-error reduction for a linear update. Numerical variance differences are floored at zero and the first maximum wins. Repeated probes remain eligible and are charged again.

At 16 and 32 independently fit the allowed slope to each sampled graph. Score against all particles' predicted means on 192 auxiliary words. Per word the utility is posterior mass within two minus 0.005 times the squared deviation from the posterior mean. The empirical distribution includes the candidate itself. The first maximum wins. This is an approximate decision rule with a small squared-error preference. The actual evaluation uses the plan's D01 compiler, counts and signed slope fit. The checker replays every noisy reading, verifies choice digests, compares all vectorized terminal counts against the host for the estimated programs, and scalar execution on paid words. The 16 and 32 slope fits of the frozen choice use the same bytes. The separate privileged graphs use the true topology, capacities and program law with the same noisy fits. The locks are reproducible content digests computed after acquisition. A separate suffix-perturbation fixture checks that the 16 commitment and first 16 purchases are unchanged.

## Observations

Each cell gives hits out of 1,024 and total absolute error over the eight groups. The two rightmost measured fits both spend 32 readings per case.

| Law | 16 | Frozen at 32 | Fresh at 32 |
|---|---:|---:|---:|
| Keep | 1,024 / 302.47 | 1,024 / 213.61 | 1,024 / 213.61 |
| Flip | 1,024 / 302.47 | 1,024 / 213.61 | 1,024 / 213.61 |
| Local | 1,024 / 180.61 | 1,024 / 117.35 | 1,024 / 117.35 |
| Direct | 910 / 998.47 | 940 / 907.62 | 1,020 / 509.95 |
| Transit | 905 / 1,047.18 | 931 / 965.95 | 1,016 / 551.16 |

Every privileged fit reached 1,024 hits. At 16 the selected Direct graphs recovered 30 of 32 links and Transit recovered all 32. At fresh 32 both recovered every link. Only one Direct and three Transit choices recovered all capacities at 32. The remaining possible gain over the fresh solver on the observed groups is bounded by 0.5 and 1 decision per 128 on average, below the four-decision requirement. This arithmetic ceiling applies to this panel and fresh fit only. These are descriptive measurements without population inference. The independent units are the eight groups.

At 16 each law used 128 resets, 128 replies, 688 tokens and 2,064 settings across eight cases. At 32 each used 256 resets and replies. Each control used 1,456 tokens and 4,368 settings. Direct used 1,425 and 4,275. Transit used 1,427 and 4,281. Maximum measured graph charge was 1,876, with 84 nodes, 13 cells and largest table 144. Per structural case the search evaluates 161,280 graph/gain combinations initially, 9,022,464 particle/query predictions and 3,379,200 conditional capacity options (72,652,800 option-row terms), plus 33,792 graph proposals. The shared count library allocates 4,032,000 one-byte entries including unused same-site slots. Work counters measure these operations only and exclude interpreter overhead and separate grading.

From the evidence root, with a single numerical thread, run

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python -B -m unittest runoff.review.test_flood
    python -B -m runoff.review.flood_bound | cmp - runoff/review/flood_bound.json
    python -B -m runoff.review.flood_buy | cmp - runoff/review/flood_tapes.json
    python -B -m runoff.review.flood_grade | cmp - runoff/review/flood_grade.json

Cross-platform floating-point reductions may affect close choices. This receipt uses the supplied host and graph implementation. No alternate physical simulator or independent proof of historical process isolation is claimed.
