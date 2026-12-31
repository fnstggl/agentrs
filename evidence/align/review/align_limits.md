# What twelve strokes can identify

These checks use the abstract prior, constructed examples and independent synthetic draws only. The bounds concern single histories. They assume no access to a different buyer's noise or replies. Keep, Flip and Recode can be separated from both structural laws by obtaining a clean score above one. The numerical work below concerns Skip and Edit.

## Clean identifiability

There are 45⁸ = 16,815,125,390,625 bindings per law and sign. Within each position the pair is unordered. All other assignments are behaviorally distinct. On either law a length-eight input scores eight exactly when every stroke belongs to its corresponding pair. Projecting the set of such inputs onto each coordinate recovers the entire binding. For a common binding, append a stroke excluded by the last pair to a successful eight. Skip stays at eight. Edit scores seven since one insertion suffices and no suffix ending there is an allowed string. Pad each witness arbitrarily to twelve. Sign is determined by any positive underlying score. Distinct clean reports induce distinct noisy distributions because their means differ.

Both lengths are tight. With eight identical pairs, both laws through tick eight count the accepted symbols. For a binding witness use seven positions accepting {2,3} and a fourth position accepting either {2,4} or {3,4}. Through seven inputs, if a 4 is matched the exceptional slot is consumed and the same alignment works in both models. Otherwise every matched symbol is in {2,3}, and the entire input can be aligned to the seven ordinary positions. Hence the scores coincide. Eight 2s separate them.

A constructive clean upper bound uses at most **59 orders**, including the mandatory two. Nine constants give the multiplicities of strokes 0 through 8 and the sign. The remaining multiplicity follows since there are 16 occurrences. For any length l ≤ 8, a score of l is equivalent to embedding every input stroke in order. Consequently occurrence i of x precedes occurrence j of y exactly when x repeated i times followed by y repeated m_y−j+1 times embeds. Lengths above eight fail automatically. Same-symbol comparisons require no query. Merge-sort the 16 occurrences using at most 49 comparisons. Ties can be placed in either order. Consecutive pairs in the result recover the positions. A final nine-stroke test reveals the law. This construction exceeds the paid budgets and assumes noiseless reports.

## Finite noise and a hard pair

The fourth-slot example above differs by at most one at every tick because changing one slot changes each alignment value by at most one. Common noisy transcripts exist for **any** adaptive policy. For instance take zero additive noise on one device and use a permissible compensating error on the other at each tick. The same purchases result by induction. On a fresh word beginning with eight 2s, the clean scores still differ.

For equally likely candidates with known sign and law, h independent unit shifts give exact minimum error

    B(h) = sum_i binom(h,i) 2^min(i,h−i) / (2 × 4^h).

Only two displayed values overlap at each shifted tick. The first two paid orders carry no information about this pair. There are at most five shifts per further order. A fixed experiment with 5m unit shifts can simulate m adaptive orders by translating or reflecting each next shift when needed and generating common noise at equal outputs. Thus B(5m) is a lower bound on the error with m discretionary orders. It is positive but tiny.

For uniform discretionary orders, align_proof.py counts joint score histories exactly with four stroke classes, using multiplicity seven for the common rejected class. Convolving the resulting shift histogram gives E[B(h)]. A second joint recurrence with copy probability .20 computes the fresh disagreement D, and the exact best tick error is D E[B(h)]. Equal prior on this constructed pair gives the following results.

| Law | Exact error at 16 | Exact error at 32 | Tick error at 16 | Tick error at 32 |
|---|---:|---:|---:|---:|
| Skip | .49794 | .49559 | .00635 | .00632 |
| Edit | .24841 | .12611 | .00417 | .00212 |

These examples preclude sure recovery. Their prior mass is small and their accuracy costs are small. They do not establish a practical obstacle to .95.

## Uniform purchases with extra information

noisy_ceiling.py grants the law and sign. At each position grant one uniformly chosen accepted stroke plus a list of five distinct possible partners containing the other, with random ordering and uniform distractors. Equivalently draw those six distinct symbols and choose the partner index uniformly. The unordered truth has the specified prior and the 5⁸ completions are equiprobable conditional on the extra information. Positive sign suffices by symmetry. The same menus, words, noise and fresh goals serve both laws.

At 16 and 32 orders enumerate all 390,625 completions. Discard any absolute residual above one. The remaining likelihood weights are exactly powers of two, one factor of two per exact reading. The native eight-bit path recurrences are checked against scalar dynamic programming on small complete candidate sets and against the generating reference in every simulated case. For each support, compute exact assignment risk and the expected fresh mismatch of a posterior mode. Also compute the minimum possible loss by an unrestricted posterior vote at each fresh tick. A predictor without the extra information cannot have lower *expected* loss than that vote. The mode serves only as an achievable comparison **with** the grant. These are same-budget comparisons. They do not model an unrestricted later choice of output sign for an arbitrary signed program.

| Law | Orders | Ambiguous out of 1,024 | Assignment error | Tick vote error | Tick mode error |
|---|---:|---:|---:|---:|---:|
| Skip | 16 | 403 | .14585 | .02717 | .02883 |
| Skip | 32 | 37 | .01035 | .00154 | .00154 |
| Edit | 16 | 216 | .05044 | .00652 | .00676 |
| Edit | 32 | 3 | .00040 | .00007 | .00007 |

Each trial uses 32 simulated purchases, 448 moves and 16 independent goal scripts of length 22 to estimate expected fresh quality. The independent units are the 1,024 prior histories. The JSON intervals bound all twelve estimated means simultaneously at nominal 95% via the independent bounded-variable Chernoff inequality, inverting n times binary relative entropy at log(480) for each of 24 tails. The vote-error lower endpoints at 16 are .01294 and .00113, respectively. The measurements leave .95 unresolved, especially for directed designs. No deployment or cost advantage is inferred from the synthetic census.

## Exhaustive tiny calibration

micro_align.py reduces to three symbols, two positions, both signs and both laws. The two compulsory length-three constants are followed by at most one additional length-three order. Fresh length-four inputs use the same copy probability. All 36 worlds differ on clean three-stroke scripts. Sum over all noisy outcomes, combining only proportional likelihood vectors with their masses. Optimize exact-world recovery and unrestricted fresh accuracy separately. Each objective enumerates all 27 third orders, either fixed or conditioned on the first two replies. All sums in the array calculation are nonnegative integers below 2⁵³.

| Objective | Openings | Best fixed third order | Adaptive third order |
|---|---:|---:|---:|
| Exact | .23244 | .39755 with 201 | .43107 |
| Tick | .77714 | .82796 with 220 | .84137 |

The different best fixed designs illustrate why exact identification and prediction quality deserve separate checks. This tiny example does not solve the ten-symbol design problem.

## Replay

Run from the evidence root. The census takes roughly a minute on one CPU, with no solver or host imports. Its numerical work is outside the deployment budget.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest align.review.test_align_math
python -B -m align.review.align_proof | cmp - align/review/align_proof.json
python -B -m align.review.micro_align | cmp - align/review/micro_align.json
g++ -O3 -std=c++17 -fPIC -shared align/review/shortlist.cpp -o /tmp/align_shortlist.so
python -B -m align.review.noisy_ceiling /tmp/align_shortlist.so | cmp - align/review/noisy_ceiling.json
```
