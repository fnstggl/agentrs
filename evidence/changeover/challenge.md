# What a scalar changeover report can identify

All calculations below are for the synthetic specification. The reader uses only invented examples, label symmetries and the stated prior. Run `python -m changeover.challenge > /tmp/challenge.json` from evidence and compare with `changeover/challenge.json`. The finite checks require NumPy. In this proof “exact” refers to the full noiseless cost function, with no numerical roundoff or prediction tolerance. The Gaussian channel has positive density on every finite observation vector.

## Endpoint differences

Subtract the empty cost and use the sign of that cost. Write O, B and N for a switch's binary on, off and no-request columns over jobs. A sum below ranges over switches, weighted by their positive prices p. Define the endpoint difference of F on a word by subtracting the costs dropping its first and last jobs separately, then adding back the cost dropping both.

* Immediate gives F(i) = Σ p Oᵢ. Its endpoint difference on i,j is Σ p Oᵢ(Bⱼ−Oⱼ). With a middle job h it is Σ p Oᵢ Nₕ(Bⱼ−Oⱼ). The first request affects the incremental cost at the other end only when the middle is silent.
* Confirm gives F(i,j) = Σ p OᵢOⱼ. The endpoint difference on i,j,h,k is Σ p OᵢOⱼBₕBₖ. The first pair must set on. Another on pair spanning the middle erases its incremental effect. An off pair spanning the middle cannot overlap the first on pair. Consequently only the final off pair contributes.

The checker enumerates all 81 assignments of four ternary letters. It also verifies that doubling every job reduces Confirm to Immediate. A singleton for any job having a positive doubled response distinguishes the two clean laws. A linear tariff has half the doubled response on a singleton.

### Sparse moment argument

A nonzero signed measure on distinct binary points annihilating all square-free monomials through degree d needs at least 2^(d+1) points. For degree zero both signs are necessary. For a higher degree, split at a differing coordinate. Multiplication by that coordinate and by its complement shows both nonzero restrictions annihilate all moments through degree d−1. This proves the assertion by induction.

Thus first and second moments determine a positive measure of at most three atoms given its mass. When the zero atom is forbidden, add an artificial zero to the difference of two candidates to balance mass. At most seven atoms remain, still fewer than eight. In particular distinct nonzero on columns carry independent vectors of degree-one and degree-two monomials for up to three such columns.

Confirm's pair moments first recover all on columns and their total prices, merging repeated on columns. The mixed moments then separate the off pair moments in each such group by linear inversion on the on monomials. Diagonals supply the first off moments, and the previous step supplied each group's total. The sparse argument recovers the joint recipe distribution. Even with equal prices, exhaustive words of length at most four are sufficient. At most three jobs cannot both set on and reset off, so off requests can be invisible.

For Immediate write T(i,h,j) for its three-job endpoint difference. Then −T(i,h,i) gives Σ p Oᵢ Nₕ. These values, F(i) and the two-job endpoint differences give Σ p Oᵢ Oⱼ by subtraction and division by two. Recover the on atoms. If their vectors are linearly independent, separate N first moments from Σ p Oᵢ Nₕ. Separate T in the same basis and use Bⱼ−Oⱼ = 1−Nⱼ−2Oⱼ to obtain the N pair moments within each group. Recover each group by sparsity.

Three distinct dependent nonzero binary columns must, up to order, be two disjoint supports and their union. Indeed expressing one as a linear combination of two, coordinates of types 10 and 01 force binary multipliers when both types exist. The only new possibility is a disjoint union. For nested supports subtract the smaller from the larger to obtain the disjoint constituent. In this case each atom is a singleton. For h within the union, its N bit in the union atom is zero, so the two remaining groups separate. For h outside, pick i and j in opposite constituents. In

    Σ p Oᵢ Nₕ − T(i,h,j) − Σ p Oᵢ Nⱼ + T(i,j,h)

the product of the two N bits cancels. What remains is twice the union atom's price times its Nₕ. This resolves that bit, then both others. Thus three jobs suffice for Immediate. Two can fail with tied prices, as below.

### Exact transfer with a fixed structure

Any four distinct single-switch count functions are linearly independent on Immediate schedules up to length three. In a dependence the coefficients must sum to zero within each on group by the on moments and the signed-measure bound (at most five points including the artificial zero). Dropping zero coefficients leaves at most two on groups, each with at least two switches. Their distinct nonzero vectors are independent. The preceding inversion gives vanishing N moments through degree two within each group, contradicting the signed-measure bound.

Double those schedules and repeat the final doubled job to reach length twelve. Both laws give the same reduced counts. Include all-constant length-twelve schedules, whose counts are the on singletons.

The constant column remains independent of up to four distinct count functions even though empty schedules are excluded from the goals. If a signed combination is constant C on all these nonempty reduced words, its two-job endpoint difference is −C (empty count is zero) and all three-job differences vanish. Thus its on first and second moments all equal C. Subtract the artificial all-on atom of mass C and balance with an all-zero atom. At most six distinct atoms remain, both artificial points forbidden in the true recipe space. Their coefficients vanish by the same argument. Hence C is zero.

With a fixed graph and three rates plus intercept, exact pricing for a positive-volume set of fresh rates requires the graph's affine span to contain the three true columns and constant. It cannot do so for two different unordered triples, since choosing one differing column gives rank five including the constant. Even for the same triple the laws differ on a singleton on job followed by eleven silent jobs for that switch. Agreement of the spans on the doubled words would first force the coefficient representation to be identical up to permutation, so the laws also require different spans. With a public job mapping, fixed-width messages selecting the graph before any recipient structural inference need at least 45 bits for both laws and all unordered triples. This bound allows a completely flexible affine fit. It does not apply to fresh structure search, approximation within 2.5, finite goal samples, or communication of a single donor on a restricted family.

## A constructive short design in the noiseless case

Assume the three prices admit no nontrivial rational relation, which holds almost surely for independent continuous draws. No numerical separation margin follows. The empty purchase and ten doubled singletons take 11 purchases including both openings. A singleton with maximal doubled response determines the law. Assume the ten by three on matrix has rank three. Pick three jobs with independent on rows. Their clean responses can be recognized by testing for a nonzero integer dependency with coefficients in {−1,0,1}, since a singular binary three by three matrix has such a left null vector (use two-column minors when rank two). Denote the three observed sums by b and their unknown matrix by M, with rows in the selected order.

Up to column order there are only 29 invertible binary matrices M. Filling non-on entries on these three jobs as off or silent gives 516 possibilities. For an anchor-only probe with count vector c, its clean response is cᵀM⁻¹b. Twice this coefficient vector is integral. Equality of responses is equivalent to equality of coefficient vectors by rational independence. The checker enumerates these signatures using verified integer inverses. Job labels below are local indices of the three anchors.

* Immediate first asks 01212101. It produces 281 signatures. For each signature still permitting several on matrices, choose the first separating word among 01, 02, 10, 12, 0102, 120. The checker verifies separation of the remaining on matrices in every branch.
* Confirm first asks 0120. This measures the weighted majority of the three anchor bits. If zero, every switch has exactly one on bit among the anchors and the matrix is a permutation. Otherwise ask 01 and 02. The joint signatures uniquely identify M.

Recover prices via M⁻¹b. Distinct subset sums now recover all on masks. For two jobs a,b use the paid word abababab under Immediate or aabbaabb under Confirm. Let L be 8 or 4 respectively. A switch contributes

    1{Oₐ or Oᵦ} + (L−1) Oₐ Bᵦ + (L−2) Oᵦ Bₐ.

Thus a single purchased cost determines both directions' needed off bits, with generic prices. If two switches share an on job, take that hub and any on job of the third. Every edge incident to either hub covers all unknown bits, using at most 17 probes. If on sets are disjoint, pick two representatives per switch. Connect representatives across each pair of sets by two matching edges. Connect each of the four remaining jobs to one representative per switch. These 18 edges suffice. The disjoint case always has a zero Confirm majority. Therefore the grand total is at most 32 for either law. This argument also identifies the control tariff and its bin assignment under generic prices.

Of 11,444,021,124,900 triples, 94,872,728,580 repeat an on mask, and 3,510,712,800 have distinct dependent masks. For mask size m in 2..6 there are Σ C(10−m,b) completions over b=2..8−m. Count repeated masks once, then disjoint pairs and their union once. Hence 99.140307% of the stated recipe prior has rank three. This is a noiseless coverage guarantee. Small gaps, cancellation and the unobserved noise in b prevent using it as a pilot success forecast.

## Fixed design obstruction under Confirm

Take two special jobs x,y, two other common on jobs O, and four other common off jobs D. For the first two switches compare off sets (D,D∪{x,y}) to (D∪{x},D∪{y}), leaving all remaining jobs silent. Take the same third switch in both worlds, for example the switch on at x,y and off at O. Every string is legal. Both mandatory purchases coincide. With tied first two rates the sums also agree through length two on Immediate and three on Confirm. If o is an on job, the word o,x,y distinguishes the Immediate pair and o,o,x,y distinguishes the Confirm pair. Three consecutive copies of that latter block give a permitted goal whose costs differ by five times the second price, even without a tie.

There are 45×28×15 = 18,900 choices. Restricted growth strings cover all possible query equality patterns since the witness family is closed under job permutation. Across all 5,296 patterns of lengths zero through eight, a single Confirm query distinguishes at most 585 witness pairs at tied prices. A maximizer is 00112342. The union bound leaves at least 10,710 pairs after a fixed 16-purchase design and 1,350 after 32. Exact separation of every such pair requires at least 35 purchases including the openings. This obstruction is for a fixed list of queries. An adaptive design may learn which pair to target.

For an uncovered pair, changing the first switch's off set preserves the first confirmed on event. Either counts are both zero or they are each between one and four. Since their changes cancel with the second switch's at a tie, the cost gap is at most 3|p₁−p₂|. When the prices differ by at most .005, the Euclidean distance of mean reply vectors at 32 is bounded by .015√30. For equal prior odds on that pair, even the best classifier on one Gaussian tape has success at most Φ(.015√30/.5) = .56526. The length-twelve goal's tolerance windows are disjoint. Exact ties have zero prior probability, but this neighborhood has positive probability. This is a conditional worst-case test. It does not imply an error rate of comparable size on random goals.

## Small controls

The receipt uses 2 internally for silence. The first two switches have opposite requests on 0 and 1 and equal prices. Immediate histories 01 and 10 have identical job histograms and equal bills but appending 0 separates the bills. Under Confirm the two histories 08 and 80 have no changes and identical counts, yet only the latter changes on the next 0. Here 8 is silent.

Use equally likely independent bits u,v as off/on settings for jobs 1 and 2 on one switch. Let job 3 request on, the other switches be silent there and at 1,2, and job 0 be silent everywhere. Price each change at 4 with intercept 10. After the common openings, the two separate queries 11 and 22 reveal u and v individually through noisy costs. Either alone gives zero information about the clean goal 112211221133, whose cost is 14 or 30 according to parity. Joint thresholding at 12 has parity error at most twice the standard normal upper tail at eight deviations under this specified prior. A stronger single intervention 11221133 measures 14 or 22 and directly reveals parity. This demonstrates complementarity of a pair, with no claim of minimum probe count. For a stop control use twelve copies of job 0 and an opening pair averaging 10. The ridge intercept prices it exactly already. Any opening average in its tolerance window likewise attains one hit, and another costly observation cannot improve on that hit.
