# Independent reconstruction of the noisy editor

From the evidence directory, with the experiment's Python environment, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ALIGN_CHECK_LIBRARY="$(mktemp -d)/support.so"
g++ -O3 -std=c++17 -fPIC -shared align/review/read_support.cpp -o "$ALIGN_CHECK_LIBRARY"
python -B -m unittest align.review.read_test
python -B -m align.review.read_orders
python -B -m align.review.read_deploy
python -B -m align.review.read_service
python -B -m align.review.read_bound
python -B -m align.review.read_support "$ALIGN_CHECK_LIBRARY"
python -B -m align.review.read_summary
```

Each reader prints its same-stem JSON receipt. All use the public development records. The shared execution components are the D01 loader and scalar and batch interpreters. The checker uses its own score computation, support enumerator and decision logic. It makes no new purchases.

## Deployment

For a stage with insertion price c, let A(t) be the preceding stage's score through input tick t. Before waiting at the current stage, the best score B(t) is the greater of A(t) and A(t−1) plus the indicator for matching this stroke. The new row at t is the maximum of B(u)+cu for u up to t, minus ct. This prefix-maximum computation works even for mixed prices. I tested it against a direct recursion for all 256 price vectors and checked the known substitution example.

I rebuilt all 160 tapes, including signs, noise draws, common opening replies, prior-response commitments and the replay hashes. These represent 71,680 moves and 61,440 readings. Order-generation coverage for Active is detailed below. I repriced all 4,864 recorded native terminal references and the ten key predicates with both signs, checked rank and tie rules and recovered all 2,720 main releases and 4,160 grades. Support uses squared loss plus twelve times the excess during a restart. It gives feasible entries priority across the retained terminals. A feasible entry can still disappear inside a restart. Availability claims here concern the saved terminal bank.

I checked graph bytes and costs, acceptance tables including reuse of identical pairs, paid and fresh outputs, calibration, clean tick masks, exact words, tails and optimal deterministic feature readouts. There were 831 batch checks after matching repeated bytes and metadata within a stage and case, plus 2,493 scalar checks. D01 predictions at paid ticks were compared with a separate prefix calculation after right padding. The larger future words, stored digests and reference outputs matched. The columns labeled held in the receipt use the initial program with a new sign fit at 32. The fresh columns use new programs. The receipt lists cell totals in field order over eight groups.

I regenerated the complete fixed library from the registered unsigned MT stream and checked its two law-wise winners for all four schedules across 524,288 scored hypotheses at the applicable deadlines. The separate Count service matched on all 640 grades, including cache bytes, both signed cumulative squared losses, interrupted indicator-only paths, and byte parity against the original releases. The first read is at move 14. Cumulative CPU totals for 40 cases were .925 seconds rebuilding, .992 retaining references, .768 retaining losses too, and .395 for one final call.

## What a local alternative means

The local reader tries all 352 other single-position choices and every two-position replacement retaining the total symbol multiplicities. It includes the original binding under the opposite law, tests both signs and laws, and excludes the signed generating model itself. A surviving hypothesis fits every reported tick to within one. A clean collision must also give identical underlying signed scores throughout the paid transcript. For a compatible alternative, the log base two likelihood ratio is its exact-match count minus the generating model's count. This includes every reply, conditional on previous adaptive choices. It assumes no access to other histories sharing the nuisance draws. Under the stipulated uniform structural prior, normalizing over just these survivors and the truth upper-bounds the posterior mass on the truth.

The same1 and same2 rows label one- and two-position changes on the true law, with zero-based replacement indices. The receipt stores each compatible candidate's goal disagreements and a legal 12-stroke probe. For changed multiplicities use a constant order. For equal counts but different bindings use a perfect eight on only the first binding and extend it. For a common binding use a perfect eight followed by a nonmatch on the last pair. Each single replacement can change any score by at most one because an alignment uses a slot at most once. A constant probe on an affected symbol changes at least the last five ticks under the same orientation and policy. With a unit difference on d ticks and a difference of two on b others, the equal-prior two-way error of one independent probe is

    sum over j of C(d,j) × 2^min(j,d−j) / (2 × 4^(d+b)).

A larger gap anywhere makes the supports disjoint. The formula follows by summing the smaller mass on each jointly possible transcript. This is a diagnostic for a specified pair, without a search guarantee.

| Buyer | Changed cases with one-position support at 16 / 32 | With any local alternative at 16 / 32 |
|---|---|---|
| Plain | 10 / 2 | 12 / 4 |
| Count | 1 / 0 | 15 / 1 |
| Pairs | 6 / 1 | 16 / 14 |
| Active | 0 / 0 | 8 / 0 |

At 32 on Plain Skip 917306, replacing index 1 by pair 34 changes one clean paid tick, doubles the likelihood and changes 656 of 5,632 fresh ticks. Twelve copies of 4 distinguish this pair on nine ticks. In Plain Edit 917307, index 3 to pair 40 doubles the likelihood and changes 724 goal ticks. On Count Skip 917307, changing indices 0 and 1 to pairs 28 and 39 leaves all counts fixed, changes one clean paid tick, halves the likelihood and changes 839 goal ticks. On Pairs ten two-position alternatives across six Skip cases give exactly the original clean paid outputs. Local uniqueness is insufficient to establish global uniqueness.

## Separate support and decision checks

I implemented a scalar reverse search using necessary count constraints and predecessor score bounds. Given an upper envelope U for a row with a fixed last pair, its predecessor at tick t cannot exceed U(t), or U(t+1) minus that pair's match at t+1 where defined. Remaining positions and per-symbol capacities also bound any score. Forward and backward passes tighten these bounds since a homogeneous score can increase by at most one or fall by at most its insertion price per tick. Each stage is monotone in the incoming score row. Running the assigned suffix from an upper predecessor therefore permits rejection when even that sequence falls below a required lower limit. At zero unassigned positions the incoming row is zero. Every leaf is checked against both bounds and repriced by the independent prefix-maximum computation. The implementation shares the underlying bounding principle with the challenger. It has distinct scalar propagation, counters and traversal and imports no challenger code. It fails explicitly on its own node or storage cap.

I enumerated all four schedules at 32 and Active at 16. For Active I started after order 13, filtered the support after each observed order and recomputed discovery order using the current constant-prefix evidence. All 200 endpoint histograms agreed by law, sign and loss, including all 16 singleton changed Active cases at 32. The Active receipt lists counts after orders 13 through 32. Other schedules list order 32 only. I checked 320 challenger fit records for calibration counts, support of the logged peak and selected hypotheses, and work identities. The 200 fully enumerated endpoints also passed weighted projection, including 29 with multiple representatives and nine choices departing from the likelihood peak. This replays 96 synthetic words, the candidate's paid head and the tick-wise mass agreement. Agreement is finite-sample and can involve representative reduction.

The Active buyer check reconstructed the 520 opening and fixed requests plus every one of 743 completed posterior decisions, including 43 with multiple representatives. For those decisions I recreated the weighted samples, candidate words, separation scores and forecast hashes. The 17 remaining purchases used truncated search and rescue. I checked the actual replies and seals, counter identities, peak support, mass upper bounds and exact full-support sizes, without rebuilding their truncated proposal pools or independently confirming those 17 maximizers. The remaining 120 order-16 histograms on other buyers were checked for header and ledger consistency only.

The separate aggregate reader reproduced 600 score series, 110 cost summaries and 3,765 comparisons byte for byte. All recorded caps held. The eight paired groups remain the statistical units. No simultaneous interval excludes zero. Historical timing, isolation, unlogged native attempts, rescue draws and original wall-clock commitment order are outside this readback. These are development measurements only.
