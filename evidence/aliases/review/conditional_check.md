# Conditional risk with a freely reversible terminal bit

The geometric bound in [the diagnostic](../limits.md) is valid. In the specific goal distribution it can be strengthened. **Even a later, assignment-informed reversal cannot reduce the ordinary conditional Bayes risk R of one frozen bit.** This statement assumes a single reversal chosen independently of future histories, a known operation type and orientation, and the public prior and noise model for the hidden assignment conditional on the actual early purchases. It permits any frozen computation. It places no bound on a later structural rebuild.

## Geometry

Let D bound the population disagreement of any two true answer functions under one operation. For any frozen h consider loss after the better reversal, separately for each possible truth. If all such losses are at least 1/2−D, so is the posterior risk. Otherwise orient h toward a truth with smaller loss. In this orientation the triangle inequality puts h strictly within 1/2 of every truth. The same unreversed choice is therefore optimal for all of them and its posterior risk is at least R. This proves the minimum of R and 1/2−D. Fixing any policy randomness first gives the same argument for randomized procedures. Given the full transcript, the action probabilities of a policy using only public history factor out of the likelihood.

The registered Snapshot has population loss q for every assignment. Consequently R ≤ q, and D = 2q suffices for Subscribe because 3q < 1/2. For Share the cruder diameter 2q is unnecessarily large.

## A smaller diameter for Share

Hold every random aspect of a fresh history fixed except its context masks. The raw terminal response is a single function F of the activation bits at its Copies. In one assignment these bits are independent Bernoulli with p = 1695/4096. Across two assignments fed the same masks, the two activation vectors are coupled independently by position with common correlation

    ρ = 1 − δ / (2p(1−p)),

where δ is the fraction of masks on which the two triggers differ. Every assignment is a permutation of the first, so the [exact orbit enumeration](alias_limits.md) bounds δ by 2494/4096, the **ordinary** maximum disagreement. Expand F in the orthonormal product basis of centered standardized Bernoulli variables, with coefficient c_A for subset A of Copy positions. In the expectation of a product of two basis terms on the coupled vectors, a position appearing on one side only has zero mean. Matching subsets have product expectation ρ^|A|. Thus the expected squared difference, also the binary disagreement, is

    2 ∑_{A nonempty} c_A² (1−ρ^|A|).

Each multiplier 1−ρ^|A| is at most max(1,1−ρ), including negative correlations. With independent activation vectors the same sum has multiplier one. This comparison holds conditionally for every fixed history skeleton, hence after averaging over lengths, operations, values and endings.

Compute the independent-vector disagreement by the exact relationship-state recurrence from alias_expect. Replace its activation counts with the product of the two Bernoulli probabilities times 4,096, using rational arithmetic. The result is 0.21881250338201033. Multiplying by the maximum allowed factor gives D ≤ 0.2746228523941806. Now 1/2−D > 0.2253 > q, so the lower bound is R in both laws. A fixed Bayes predictor with the ordinary orientation attains R in the unrestricted function class. The result concerns conditional expected risk. Particular fixed truths or finite evaluation sets can favor the other orientation.

## Statistical scope

For each simulated goal with conditional probability p of answer one, the sampled minority is min(X,1−X) for X the fraction of ones among 256 independent posterior draws. Its expectation is at most min(p,1−p) by concavity. The independent units for the concentration calculation are the 16,384 **groups** per prefix. Each lies in [0,1/2]. A one-sided Hoeffding subtraction sqrt(log(48/0.05)/(8 × 16384)) gives a simultaneous lower bound by the union bound, without independence between prefixes. Retain the original additional subtraction of 10⁻⁶. The exact mathematical result is separate from Monte Carlo coverage, which assumes independent draws from the ideal public random law. Deterministic pseudorandom seeds, historical isolation and inference over other training or purchase histories are outside that guarantee.

The audit reconstructs the 17 error counts on each prefix with the independent pooled reader. Given known sign, exact bucket mass is count times 15 to the number of correctly oriented replies. The simulation uses binary64 cumulative probabilities and uniform draws on a 53-bit grid. The number of possible draws in a bucket is the difference of consecutive grid-scaled cumulative thresholds rounded upward, since the inverse CDF is right-sided. The reader computes total variation against the exact rational masses. Conditional uniform integer indexing within each bucket preserves this discrepancy. Replacing one posterior draw changes minority fraction by at most 1/256, so a coupling over the group adds at most one such total variation to the expected bias. This check assumes unbiased integer draws and the documented random-number generator behavior.

## Verification and cost

All 48 rows reproduced the draw and word digests, posterior count vector digests and summed minorities. A separate C++ evaluator using explicit parent pointers or object labels computed all 201,326,592 conditional displays across 786,432 groups. The maximum bucket total variation was 3.80 × 10⁻¹⁶. The reader also checks the original caps, all 192 fitted-arm losses and all 48 oracle projection differences. It builds the oracle quadratic coefficients by direct summation over all 4,096 contexts. For the deployed models it uses the recorded modes and coefficients, independently verifies the byte hash and paid majority with the reference VM, checks three representative simulated histories per arm against that VM, and evaluates the full simulated set via the separate semantic implementation. It does not replay every compiled instruction on every history or re-estimate the supplied coefficients.

The diagnostic used 958,003,200 prior-rule and prefix-row combinations, 3,145,728 fitted-arm history evaluations and 1,572,864 true and projected history evaluations, in addition to posterior displays. The receipt aggregates the original process reports of 187.22 CPU seconds and maximum 260,292 KiB. These are recorded costs, without independent historical timing verification. There were no new purchases.

| Buyer | Original Share upper | Sharper Share upper | Subscribe upper |
|---|---:|---:|---:|
| Fixed | 89.5375% | 85.1195% | 91.8254% |
| Committee | 89.5375% | 86.6963% | 92.8157% |
| Pooled | 89.5375% | 88.3527% | 93.3729% |

Entries are rounded means of eight conditional upper limits per cell. All 24 Share ceilings decreased and stayed below 90%. None of the 24 Subscribe ceilings fell below 90%. An upper bound above 90% is inconclusive on attainability. These are conditional on each particular early transcript and the registered model, without a comparison to an observed later score.

From the evidence root run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    mkdir -p work/.cache/aliases
    export ALIAS_AUDIT_LIB="$PWD/work/.cache/aliases/libconditional_check.so"
    g++ -std=c++17 -O3 -march=native -shared -fPIC aliases/review/pool_audit.cpp aliases/review/conditional_check.cpp -o "$ALIAS_AUDIT_LIB"
    python -B -m unittest aliases.review.test_conditional_check
    python -B -m aliases.review.conditional_check | cmp - aliases/review/conditional_check.json
