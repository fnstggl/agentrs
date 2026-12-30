# What 16 aggregate purchases can establish

With a uniform random **store** panel, any predictor using only the 16 permitted purchases has expected exact eight-press count accuracy at most **94.090091%**. This statement averages over independent panel wiring and uniform test words. It allows adaptive purchases, unlimited computation, independent training data, and knowledge of the law. It does not assume a particular acquisition design. It concerns the first 16 purchases. A head refitted with 32 observations has more information.

## Disagreement on uniform tests

Write aₜ, bₜ and cₜ for the three switch values at time t associated with an ordered triple. Work on the natural count after undoing the common coding. For that triple let M₆ be the stored bit just after press 6. Its final contribution is

    c₈ [a₈ b₈ + (1−b₈) (a₇ b₇ + (1−b₇) M₆)].

For two distinct supports choose a triple (a,b,c) that differs. Fix every switch except a₇, b₇, b₈ and c₈. In the count difference the coefficient of the product of these four bits is ±1. The two unordered pairs of switch names at times 7 and 8 have only b in common. Consequently no other ordered triple can contribute that product. Terms involving M₆ use at most one variable from time 7.

For a multilinear polynomial the coefficient of the full product is the alternating sum of the values on the Boolean cube. If it is nonzero, at least one assignment disagrees. Under independent fair switches the two answers therefore differ with probability at least 1/16, for every choice of the other bits.

There is a stronger separation when the multisets of **unordered** triples differ. The coefficient of a₈ b₈ c₈ counts exactly the number of units on that unordered triple regardless of order. All retained-state terms have degree at most two in the final switches. A differing multiplicity therefore gives disagreement at least 1/8. The same cubic argument applies against unmodified plain and select counts, whose final degree is at most two.

## Counting the information in a transcript

There are N = choose(1,320, 8) = 223,790,229,649,568,484,045 equiprobable store supports. Condition on the coding bit and the independent random tape of the policy. Neither opening answer depends on wiring. With 14 further replies taking nine possible values, there are at most L = 9¹⁴ leaves. The submitted words at a leaf are determined by the fixed tape and earlier replies. Given a leaf with n surviving supports the conditional law is uniform on those supports.

Draw two independent supports from that conditional law. They match with probability 1/n. They have the same unordered multiplicity profile with probability at most 6⁸/n, since each of eight unoriented triples has at most six orientations. Averaging by leaf probability n/N gives upper bounds δ = L/N and 6⁸δ respectively. Thus their independent-word disagreement averaged over the same future word is at least

    d = (1−δ)/16 + (1−6⁸δ)/16 = 0.1142688988…

For any fixed transcript, random tape and test word, let p be the conditional probability assigned to the predictor's reported count. The conditional probability that the two true counts coincide is at least p² + (1−p)²/8, by Cauchy-Schwarz on the other eight counts. Jensen's inequality then gives the following constraint on mean accuracy A.

    A² + (1−A)²/8 ≤ 1−d
    A ≤ (1 + √[8(8−9d)])/9 ≤ 0.940900905139.

A single **unmodified** physical hypothesis selected from a transcript has a stronger upper bound. Its support matches a uniform conditional store draw with probability at most 1/n. The same unordered profile has probability at most 6⁸/n. Hence its accuracy is at most 1−d ≤ 0.885731101167. This second conclusion assumes the returned count is literally the sum of a fixed eight-unit hypothesis with known coding. A fitted weighted and rounded readout can fall outside that class.

These bounds need a blind test word with fresh independent fair switches and no source-specific side channel. They do not constrain an individual realized score, a reused sample, other laws, or a test distribution correlated with the selected transcript. Substituting the 32-run budget makes this counting argument vacuous.

## What unlimited short observations would identify

There is no structural obstruction caused solely by the four-press horizon. Four masks (0, 2ᵃ+2ᵇ, 2ᵃ, 2ᶜ) isolate a store triple exactly. The second press sets all units with the indicated unordered pair as their first two arguments. The third clears the reversed order. The fourth reveals only units with output flag c, whose own trigger must differ from c. The resulting count is the multiplicity of (a,b,c). Exhausting these queries gives the 1,320-dimensional identity matrix. This is an identifiability check, outside the 16 and 32 budgets.

Static laws are distinguished from store by final singletons preceded by three empty masks. Their twelve replies sum to eight after undoing coding. Store gives twelve zeros. Select's count is the sum of terms c + b(a−c) on the final mask. The values on singletons and pairs identify all its linear and quadratic coefficients and therefore its complete response function. Wiring itself may not be unique. For instance swapping the two data switches of a selector and adding both orientations always gives the sum of those two plain flags.

Run `python -B -m aggregate.meter_bound | cmp - aggregate/meter_bound.json`. The [checker](meter_bound.py) verifies the indexing and rational bounds and rounds the accuracy caps upwards. The [tests](test_sparse.py) check the full isolation matrix and the selector identity.
