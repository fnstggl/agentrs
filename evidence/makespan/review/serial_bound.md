# What the incidence challenger can miss

Independent development check using constructed assignments only. No panel draws or training. From the evidence root run

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MAKESPAN_CHALLENGE_LIB="$(mktemp -d)/check.so"
g++ -O3 -std=c++17 -fPIC -shared makespan/challenge.cpp -o "$MAKESPAN_CHALLENGE_LIB"
python -B -m unittest makespan.review.test_serial_bound
python -B -m makespan.review.serial_bound
python -B -m makespan.review.stop_check
```

The last two commands reproduce [the finite bounds](serial_bound.json) and [the constructed stop](stop_check.json). Results involving sampled menus use the original C++ and NumPy implementations.

## How to hide a missing conflict

A Coupled order takes the full serial time exactly when every adjacent pair conflicts. Its terminal time is the maximum weight along a forward path of conflicts. Positive durations force any path attaining the full sum to visit every job. Distinct installations can give identical full behavior. One shared machine implements Serial, and two disjoint pairs selected by a bit implement Lane.

Take any adaptive policy and its history on serial responses, with its randomness and the noise sequence fixed. It covers at most nine distinct adjacencies per optional order. At 32 at most 270 of the 276 type pairs have been adjacent. Pick a missing pair A,B. Put A on {0,1}, B on {2,3}, and the remaining types on {0,2}. These two types alone do not conflict. By induction all paid prices match the all-conflicting world, even with common noise. The order A,B at duration one, followed by twelve more copies of B, takes 26 versus 28 ticks. This disproves universal recovery by 32 on this law.

For the predicate of full serialization the corresponding clean budget of 33 is tight. The reader constructs twelve Hamilton paths on types modulo 24 by walking j, j−1, j+1, j−2, j+2, …, j−12 for j=0 through 11. Each path's first 18 edges cost two orders. The five-edge tails run from j+9 to j+12 and concatenate by residue modulo three. Split the three resulting 20-edge walks into nine, nine and two edges. Join the three remainders with two extra edges. This yields 31 legal probes plus the two openers. The tests check every single missing-edge installation.

At 16 at most 126 pairs have been covered. Some type A has 13 or more untested neighbors. Give 13 such types the role of B above. For a uniform goal, count words avoiding both forbidden adjacencies by tracking final type A, B or other. From counts x,y,z the next counts are x+z, 13(y+z), 10(x+y+z). Averaging lengths 14 through 20 gives probability 0.574715 of equality. Otherwise the price difference is at least two. Any common predictor can hit at most one of the two targets there. Its worse member thus gets at most **100.782 expected hits per 128**. This obstruction is conditional on a fixed serial-looking history. The adversarial assignment may depend on that history. This does not bound the realized pilot fraction, typical installations, or later separate calibration after new information.

## Constructed stop at nine

Use four disjoint machine pairs. Assign types 0,1,2,3,4,5,6,8,16 to the first. Divide the others in increasing order into three groups of five. The actual challenge buyer, with overhead 14, unit rate and zero noise, visits only the first nine types. Its surviving Serial control triggers 23 calibration orders. Both fits return Serial. A two-job test of types 0 and 7 at duration one would show the missing conflict.

For these assignments the fitted price hits a goal exactly when every job belongs to the same group. The average of (9/24)ⁿ + 3(5/24)ⁿ over the seven lengths is **0.000000248474**. This failure persists on an open neighborhood. For example, with the same overhead and positive sign, absolute noise ≤.02 and any permitted rate, the fixed 0 and 160 times ensure centered sum of squares ≥12,800. The fitted slope differs from the true rate by at most .02 √(32/12800) + .25/12800. At a paid time the prediction error against its reading is below .204, preserving the nearest attainable time. At every goal through 320 ticks the difference from a clean serial price is below .347.

The check independently represents a partial assignment by eight sorted incidence masks. Extend by all 28 endpoint choices with their multiplicities, filter via longest paths and compute suffix orbits by averaging over permutations within identical masks. For this history the resulting entropy, masses and counts agree, including 24,391 surviving nine-type states. Among all hard-compatible Coupled worlds, only about 9.27 × 10⁻¹⁰ are everywhere serial. To compute that fraction, count single edges, stars with at least two distinct edges and triangles with all three edges present. These exhaust intersecting families of two-element sets. The conditional result uses the uniform Coupled prior and exact times. It does not incorporate a separate prior on the static controls.

The script checks tape charges, the principal work identities and both choices. The shared native engine supplies proposed orders. It does not independently search every sampled or mutated candidate, repeat dynamic medoid polishing or certify process costs. The solver's retained-byte count covers the two state arrays only. Hard filtering can exclude the truth under Gaussian error.

## Sharper all-word limits at 16

The [original argument](../challenge_limits.md) remains valid. A terminal time lies on a critical path. After dividing Coupled time by two, each duration can enter the path at most once. In Handoff ticks each duration can enter at most twice. If S is the sum of durations, both quantities are at least ⌈S/4⌉ by total machine workload, and at least one or two times the largest duration respectively. Enumerating relaxed subset sums over 43,757 duration multisets gives at most **50** and **127** answers per purchase. These are upper bounds, with no claim of tightness. The independent operation-path table again separates two and seven pair signatures on short and long orders.

In the Coupled counting argument allow isolated vertices and require just one nontrivial component, maximum degree at least four and no distinct twin edges. The same maximal-star reconstruction works on that component. For a disconnected support with two edge-bearing sides of sizes j and 8−j, let a and b count allowable within-side pairs. Each cut contributes at most (a+b)²⁴ − a²⁴ − b²⁴ assignments. Sum cuts for j=2,3,4 with complementary halves counted once. Separately, count all simple graphs of degree at most three by choosing each next vertex's neighbors within the remaining capacities, retaining multiplicities. Multiply each count by the number of onto assignments of 24 jobs to its occupied edges. Keep the original twin allowance. With the refined branch counts the population probabilities of correctness on **every** long word at 16 are at most .002364 for Coupled and 1.266 × 10⁻⁸ for Handoff.
