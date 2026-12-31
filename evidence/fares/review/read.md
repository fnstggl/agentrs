# Independent readback of the development panel

## Findings

All 6,400 orders, 5,400 released programs and 8,200 grades matched. These include references, replay, frozen and fresh fits. There were no recorded eligibility misses, tied signs, sign changes on frozen refit, or perfect sampled grades with a known separator. Rival acquisition followed by either fresh Consensus or fresh Rival reached full credit on all eight Extend devices and seven Issue devices. No inference about unseen installations follows from an eight-group screen. Reversals, rules and schedules share noise inside a group.

At 16 the true partition admits another partition via one exchange giving exactly the same clean paid prices on the following numbers of devices out of eight per law. The last two columns repeat the check at 32.

| Buyer | Issue 16 | Extend 16 | Issue 32 | Extend 32 |
|---|---:|---:|---:|---:|
| Plain | 8 | 7 | 0 | 0 |
| Pairs | 8 | 8 | 4 | 4 |
| Star | 8 | 8 | 4 | 3 |
| Active | 8 | 8 | 0 | 1 |
| Rival | 8 | 4 | 0 | 0 |

All these aliases change a fresh fare. As one example, on Active, Extend, group 1224801, swapping routes 9 and 17 preserves the entire 32-order clean vector and lowers fresh credit to 1,831 / 2,048. A separating order is [0,36,3,3,3,3,3,3]. This example is selected retrospectively. No missing entire group explains these collisions. The check covers 216 single exchanges per case. More distant alternatives are unresolved.

## Reproduction

Run from the evidence root using the recorded numerical environment. The search reader needs a C++17 compiler. Its library is only a verification aid. Exact software-level score digests can depend on floating point reduction order.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=fares/review
td=$(mktemp -d)
export FARES_READ_LIB="$td/check.so"
c++ -O3 -std=c++17 -fPIC -shared "$d/read_exchange.cpp" -o "$FARES_READ_LIB"
python -B -m unittest fares.review.test_read
buyers=(plain pairs star active rival)
read_fare_receipt() {
    local script=$1 file=$2
    shift 2
    python -B -m "fares.review.$script" "$@" | cmp - "$d/$file.json"
}
read_fare_receipt read_states read_states
read_fare_receipt read_exposure read_exposure
read_fare_receipt read_tape read_tape
read_fare_receipt read_tape read_tape_adapt active rival
read_fare_receipt read_pairs read_pairs
read_fare_receipt read_limits read_limits plain pairs star
read_fare_receipt read_limits read_limits_adapt active rival
read_fare_receipt read read_base base "${buyers[@]}"
read_fare_receipt read read_alt alt "${buyers[@]}"
read_fare_receipt read_pool read_pool "${buyers[@]}"
read_fare_receipt read_active read_active
read_fare_receipt read_costs read_costs "${buyers[@]}"
read_fare_receipt read_challenger read_challenger "${buyers[@]}"
read_fare_receipt read_questions read_questions
```

## Independent mechanics

I compared literal expiration dates, a bank of reference times and aged clocks. I regenerated commands, grouped assignments, matched noise, response seals, fresh streams, release bytes and tariffs. I used the earlier independent Snap D01 parser and integer evaluator. Clocks clip to three after a boarding. A value of three acts as absent because the next delay is positive. All 73 Issue and 53 Extend clock states are reachable within three steps. They have different one-step charge patterns. For every graph the checker executes all clocks × 96 tokens at prior totals 0 and 15. The only dependence on prior bill is additive by a syntactic coefficient check. Agreement therefore extends over the entire permitted horizon. Paths through these verified transitions give the paid and clean features.

A different sign separates on route zero. A waiver disagreement separates on the free route. Different equivalence relations separate on two boardings one unit apart. With identical partition the shortest Issue versus Extend distinction is three boardings on one route at delays 1,2,2. Four-unit gaps pad these witnesses without losing the difference. The claim of all-input equality concerns this grammar.

The exposure output gives Q for the old count with true sign, an arbitrary fitted decoder of that count on examiner labels, and actual reversal of the true fare. The archived four-unit shift has zero credit. Actual reversal can earn partial credit on one-unit fares, here .00012207 mean on Extend. For each raw value a decoder maximizing capped credit can use an integer breakpoint. The grade receipt vectors give mean Q and mean decoder ceiling, then summed quarter-points and exact fares by length, then counts reaching .90, equivalent on all words and perfect on the sample.

## Pairs and alias diagnostics

Different groups of the same route never arise. For distinct route pairs with elapsed time at most three the equality indicator can affect either rule. Preserving all such indicators guarantees identical charge sequences by induction. Different charges can cancel in the total. The limits reader separately counts guaranteed aliases, all clean aliases, better and tied channel fit, and better and tied capped loss. A nonzero reply fixes sign under the channel. At that sign, a clean match is 72 times as likely as each other observed amount. The deployed sign is still chosen by capped loss with positive ties. The limits arrays give old decoder ceiling, wrong-law decoder ceiling, true groups with wrong law and true sign, then worst and best exchange credit averaged over groups. Tape law rows give group, law, number of orders that distinguish the references by 16 and 32, and how many of those were corrupted.

On Pairs the later 29 bills always equal 7 minus one equality indicator and twice another. Only the third order can distinguish Issue (4) from Extend (1) for the same partition. Consider one installation under equal law odds with true groups and sign revealed but no access to seeds or other installations. Keep these evaluation workloads fixed and redraw independent channel noise. For each of the nine possible third replies, the smaller prior-weighted law mass is 1/160. If the two true totals differ by d, then the triangle inequality for capped distance makes 9 min(d,4)/160 the smallest possible expected capped error. Predicting the more likely law attains it. Direct enumeration gives an expected panel ceiling of .98140221 even with this extra information. This is specific to the fixed Pairs policy and this probabilistic experiment. It imposes no realized-score restriction. Group 1224804 had a +1 fault on this order, giving magnitudes 5 and 2, both ambiguous.

## Search and work

The independent Base kernel reduces each eight-token question to seven widths of recent windows and equality among route labels. If the incoming group had a charged site in its window, Issue waives the fare. Extend considers every site. XOR with the first group gives 4^7 label patterns per window shape. Internal tables accelerate replay only. I matched all four search configurations with their recorded random streams, paid scores, proposal hashes, collapse weights, synthetic medoid and edit utility digests. Identity has the same bytes and work as Consensus. All 320 Active committees and 1,160 menu decisions matched by replay from their preceding batch prefix.

The pool meter overcharges each non-stopped search by 2 × chains × paid tokens. It counts the 24 controls, full proposal loop and two checks per chain plus another copy of the grouped endpoints. Keeping all actual Base calls, including Identity and controls, excluding duplicate nominations from those calls, gives 49,958,856,192 logged simulation ticks and 49,943,545,344 after correction. Active pools give 1,136,678,400 and 1,134,912,000 respectively, plus 44,183,040 separate forecast ticks. The original records are retained. Eligibility uses recorded CPU and peak residence. These checks cannot recover wall-clock history or prove process isolation.

For Rival I regenerated menus and checked that each selected word, vote granularity, point forecast, skip decision and fee record agree. I checked exposed projection edits from both nominees, peak and winner paid error, control and structural bounds, and arithmetic on all 400 fit records. The peak is within the highest-mass mode. It has more errors than the best retained program in four fits. I did not independently resample this filter, re-rank all Rival menus, or reconstruct its empirical projection risks. The Base and Active replay has no such dependence.
