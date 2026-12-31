# Inverting the stamp from measured pair overlaps

This is a conventional fresh fit at 32, using the public 8 by 8 geometry, 17-pixel area, meter family, exact integer search and a supplied graph compiler. The buyer gets a function on legal words only. The proof of identifiability with all possible purchases is universal. Recovery within 28 and the calibration bounds below are results for the eight development tiles. This check makes no claim for a program frozen at 16, for generalization to new draws, or for learned representation invention.

## Purchases and control branches

Write S for the binary stamp on G = (Z/8)² and K(t) for the inner product of S and its translate by t. K is even under negation, K(0) = 17 and the sum over all shifts is 289. Every nonzero shift has order 2, 4 or 8, so it cannot preserve a set of odd cardinality. Thus K(t) ≤ 16 for nonzero t. At order two its overlap is a union of swapped pairs and K(t) is even.

Use the sign of the first reading and then compare magnitudes. Write w(m) = B + floor((Am+4)/8). When [0] and [0,0] agree, try [0,t,0,t,0,t] for t = 1. Offset gives w(102) ≥ 116. Single gives w(34−K(t)) ≤ 110. When the openings differ, w(34)−w(17) gives A uniquely, then the singleton fixes B. The third purchase [0,0,0,t,t] gives w(85) for Keep or Flip, distinguished by sign. Double gives w(68−2K(t)). The offset scale is also unique via w(102)−w(17). The finite scale checks run in pair_check.calibration_proof. Controls have no observable stamp, so the returned pixels for them are arbitrary.

The third purchase already supplies one pair measurement for a structural law. For the next 24 take [0,t] on Single or [0,0,t,t] on Double. Include exactly one representative of each nonzero ±t pair except when the row is odd and the column even. This yields 48 known K entries including zero. Test all 15 scales, deriving B from the singleton. For each feasible scale there is at most one overlap per answer since A > 8. Check the order-two constraint and the possible sum range for the 16 omitted entries. Reflection preserves all pair answers, so no reflected orientation is dropped.

## Why the finite search covers all translations

Write a site as p + 4h with p in {0,1,2,3}² and h in {0,1}². Put χ_z(h) = (−1)^(z·h) and f_z(p) = ∑_h χ_z(h) S(p+4h) for each binary pair z. For any measured displacement u modulo four, all K(u+4k) are available. With c(p,u) the coordinatewise carry floor((p+u)/4), changing variables from k to the second site's upper bits gives

    T_z(u) = ∑_k χ_z(k) K(u+4k)
           = ∑_p χ_z(c(p,u)) f_z(p) f_z((p+u) mod 4).

1. For z = 0 these are correlations of the 16 occupancies a = f_0. Sum T_0 over u of each parity r. The result is ∑_s b_s b_(s XOR r), where b_s is the total a on parity s. The omitted parity follows from the sum 289. Enumerate all four b values summing to 17 consistent with this correlation. Keep the lexicographically greatest of the four translates. Odd total precludes any stabilizing nonzero translation.
2. Split each b into its four a entries between 0 and 4, using a list of all 625 such vectors grouped by sum. For each even displacement modulo four, a parity block contributes its own four-point XOR correlation. Match the first two blocks against the last two by the required sum of these correlation vectors. Keep the greatest a under the four remaining even translations and check T_0 at (0,1), (1,1), (2,1), (3,1). Their negatives cover all remaining measured offsets.
3. At a = 0 or 4 all three other f vanish. At a = 1 or 3 they have magnitude one and their product is +1 or −1 respectively. At a = 2 exactly one has magnitude two and the others vanish. These rules follow by taking the three signs of a singleton, its complement or a pair. For each z ≠ 0 the number of magnitude-two entries is (T_z(0)−number of odd a)/4. Enumerate which entries and their signs, fixing the first odd entry's signs for z = 1,2 to +1 via translations by 4h. There is always an odd entry. Check the four odd-column representatives and the one nonzero even offset u with χ_z(u/2) = +1. At the other two even offsets the summands cancel in pairs, and negating any shift gives the same correlation up to the carry sign.
4. Join the three lists by the partition of a = 2 cells and the required odd-cell sign products. Invert via S(p+4h) = (a(p)+∑_{z≠0} χ_z(h) f_z(p))/4. Check every value is binary, total size 17 and every measured K again. The normalizations above use only translations. Thus any true support member has a surviving representative whenever enumeration completes.

Native search has separate limits of 10^8 each for occupancy joins, signed candidates and signed-list pair trials per scale, and 200,000 masks. The buyer returns no choice on incomplete enumeration. It also declines a split when over 4,096 candidates remain or the purchase limit is exhausted. The caps bound search work only.

## Adaptive separation and full-data identifiability

At 27, compare legal triples [0,i,j] for 0 ≤ i ≤ j < 64, repeating the whole triple twice for Double. These report the size of a union or twice that size. Minimize the sum of squared predicted answer-group sizes, taking the first tie and stopping at a perfect split. Keep only candidates consistent with the next purchase and repeat if necessary.

There is a separator for every distinct pair of candidates in a common structural branch. First consider Single with different scales A < A′. Write d_t = 17−K(t), ranging from 1 to 17 for nonzero shifts. For all 105 scale pairs and possible increments, pair_check verifies that equal increments w_A(17+d)−w_A(17) and w_A′(17+d′)−w_A′(17) imply either d > d′ or d = d′ ≤ 11. But ∑_{t≠0} d_t = 64·17−289 = 799 for each stamp. Equal pair answers at every shift would force equality term by term and a sum at most 63·11 = 693. Double already has a unique scale. Both baselines follow from the singleton.

With calibration known, equal union sizes for all pairs and triples imply equal intersections by inclusion-exclusion. This determines a translated stamp uniquely. Form the real matrix whose columns X_t are its translates. Modulo two this matrix is a sum of 17 commuting shift matrices whose eighth powers are identity. Its eighth power equals their summed eighth powers in characteristic two, hence identity. The integer determinant is odd and the columns are a real basis. For another candidate with the same measurements, the linear map X_t ↦ X′_t preserves the Gram matrix, hence is orthogonal. It preserves pointwise products too, since the inner products of X_s X_t against every basis vector are exactly triple intersections. Extend bilinearly. Coordinate unit vectors are idempotent under pointwise multiplication and have norm one, so their images must be coordinate unit vectors. This permutation commutes with every translation by its definition on the basis, hence is itself a translation. A full-data ambiguity with different long-line behavior is impossible here. The argument does not bound the adaptive tree depth by five.

## Calibration and recorded scope

After identification, form candidate calibration quantities by trying all one-position extensions of a greedy maximum-mass line up to length six. Keep the shortest lexicographic line for each observed quantity. Controls use alternating lines of lengths one through six. Fill the remaining purchases with at most two such quantities in every possible proportion, minimizing an exact upper bound on error of the required least-squares head.

For the proposed 32 counts m_i put r_i = 8w(m_i)−8B−A m_i, S₁ = ∑m_i, Q = ∑m_i², R = ∑r_i, V = ∑m_i r_i, D = 32Q−S₁² > 0. The fitted magnitude minus the unrounded meter at m is

    (QR − S₁V + m(32V − S₁R)) / (8D).

Its maximum absolute value on an interval occurs at an endpoint. Use [17,64] for Single, [34,128] for Double and [17,204] for controls. Compare ratios as integers. Inferred A and B plan the purchases. The deployed head is fit afresh using only counts and measured replies.

At keys 71500 through 71507 both structural branches retained 4, 2, 2, 4, 2, 2, 2, 2 classes respectively after 27 purchases. All searches completed and one triple selected the unique class in each case. Controls were identified at three. The largest calibration bound was 0.25, guaranteeing the one-division tolerance throughout the goal range. There were 5,120 hits and 4,641 exact replies, including 976 exact Single and 934 exact Double. Total absolute error was 479. The 40 tapes cost 1,280 resets and replies, 3,763 positions and 7,526 coordinate settings. Peak graph size was 32 cells, 256 nodes and charge 14,080 with largest table 256. The JSON includes work counters, choices, tapes, program digests and score digests.

The receipt uses the public host and compiler. After the buyer returns, the checker asserts inferred mode equals source mode, then calls the compiler with the equal source mode and inferred pixels. It checks all retained alternatives against the pair observations, shape translation, bitset counts, host counts, vectorized graph counts, scalar VM execution, least-squares error bounds and fresh goals. It is a consistency check with shared grading components. The tests include an exhaustive three-pixel 4 by 4 analogue, nonoverlap and reflection examples, independent invented stamps and a forced incomplete search.

From the evidence root run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    mkdir -p coating/.cache
    export COATING_INVERSE="$PWD/coating/.cache/pair_inverse"
    g++ -std=c++17 -O3 -march=native coating/review/pair_inverse.cpp -o "$COATING_INVERSE"
    python -B -m unittest coating.review.test_pair_buyer
    python -B -m coating.review.pair_check | cmp - coating/review/pair_check.json
