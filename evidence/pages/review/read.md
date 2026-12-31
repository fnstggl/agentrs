# Independent development readback

I rebuilt the measurements without calling the Pages formatter, compiler or grader. This is an internal check on eight shared groups. All schedules, both memory rules and the static controls reuse noise within a group. Different schedules supply repeated measurements of those groups.

## Replaying the evidence

Run from the evidence root with the recorded numerical environment and a C++17 compiler. The inference replay uses the same random streams and floating point order where specified, including reduction order for exact ranking digests. The scratch libraries are for readback only.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=pages/review
tmp=$(mktemp -d)
export PAGES_READ_LIB=$tmp/check.so PAGES_RIVAL_LIB=$tmp/rival.so
c++ -O3 -std=c++17 -fPIC -shared "$d/read_exchange.cpp" -o "$PAGES_READ_LIB"
c++ -O3 -std=c++17 -march=native -fPIC -shared "$d/rival.cpp" -o "$PAGES_RIVAL_LIB"
python -B -m unittest pages.review.test_read
buyers=(plain cover pairs active rival)
run_check() {
    local script=$1 file=$2
    shift 2
    python -B -m "pages.review.$script" "$@" | cmp - "$d/$file.json"
}
run_check read_states read_states
run_check read_exposure read_exposure
run_check read_tape read_tape
run_check read_tape read_tape_adapt active rival
run_check read_limits read_limits plain cover pairs
run_check read_limits read_limits_adapt active rival
run_check read_active read_active
run_check read_rival read_rival
run_check read_pool read_pool --all-fixed "${buyers[@]}"
run_check read read_base base "${buyers[@]}"
run_check read read_alt alt "${buyers[@]}"
run_check read_twin read_twin
```

## Source and programs

The literal model stores the styles on a page and the remaining room. A second implementation stores the reference label and occupancy. I checked matched noise, all 6,400 orders, word seals, budgets, fixed generators and pre-reply forecasts. The second clean opening is always 011111. A gap never survives a break. The sign refit uses every paid bit. Only the final 23 of 24 outputs on each clean stream contribute to Q.

For the four shapes, finite refinement on all 224 inputs gives 13, 13, 46 and 46 distinct future behaviors. Every nonempty occupancy and reference is reachable by one or two blocks of the same style. At occupancy 12 all references merge because the next placement always starts a page. This is a finite-state lower bound with no restriction on how cells encode state. The exposure receipt gives mean best hindsight accuracy from the old output, current token and current token plus old occupancy, in this order.

I regenerated the graph bytes and used the earlier independent Snap integer parser and interpreter. I checked transitions against source arithmetic at every reachable state and chained these verified transitions on paid and clean streams. Graph equivalence is exact within the listed grammar. Opposite signs differ at the first placement. If gap matrices differ, a height-eight block followed by a height-one block distinguishes the corresponding styles. The remaining distinct case is Neighbor versus Header with the same partition. Heights 1,2,2 on styles A,B,B from different groups distinguish them, and two blocks cannot. The exact-program checks thus extend beyond the finite score.

All 5,000 program records including references and identity checks and all 7,600 grades matched. Two sign ties kept the feature and five refits changed sign. No recorded eligibility misses or perfect sampled grades with a counterexample. The summary arrays give mean Q, mean free binary decoder ceiling, summed independent and persistent hits, then counts at .90, with exact spec and sign, with all-input agreement and with perfect sampled accuracy. Resource checks use recorded process CPU and peak KiB. They cannot attest to clock provenance, process isolation or the actual instant an entry was written.

## Search paths

A fresh C++ kernel prices each possible six-label trace once per order and law. Its internal tables only accelerate verification. I replayed the 180,879,360 Base trials of the two optimizer widths and both fixed competitors across all five designs, checked bank and vote hashes, paid losses, stop rules, visits, nominated and minimum programs and identity parity. Expected matches computed directly agree with the signed projection within 1e-9. The separate Active reconstruction reproduced all 280 menus, 8,601,600 trials and 1,120 choices, with three exact ties. Alternative summation by negative outcomes preserved winners.

The alternative fit checks start at released programs. They verify all three nominees as deployed. Rival acquisition replay shares the public beam, initial draws and question optimizer. I separately checked the added exchanges, paid errors, vote weights, forecasts, branch choices, counters and effects of multiplicity. Beam completeness and optimal question choice are outside this readback. These are engineering checks of reconstruction on observed prefixes, with no process-level guarantees.

## Twin limit and alternatives

On Rival all eight changed pairs have identical actions, clean observations and measured histories through 16. The first separating reply is order 17–22, followed by distinct questions one order later. All 96 paired releases have identical 16-order bodies. Let d be the Hamming distance between twin goal labels on N shared ticks. A common feature with equal signs makes at least d combined errors. With opposite signs it makes at least N−d. Predicting one twin exactly attains the smaller error with a free choice of signs. Thus even a clairvoyant independent refit at 32 with that common feature can score at most **92,763 / 94,208 = .9846616** on the combined panel. Several fresh 32 procedures score 94,208. This comparison assumes a common body per paired history. It leaves unrestricted later reconstruction, different schedules and unmatched random releases outside its scope.

Across true partitions I tested all 294 one-pair exchanges per memory case, prefix and schedule. Count vectors give cases with a clean alias, aliases, aliases changing fresh replies, cases with equal profiled loss, ties, cases with lower profiled loss, improvements, cases matching the opposite law exactly, and cases where the opposite law fits at least as well. Examples maximize disagreements among the tested clean aliases using examiner goals. The goal arrays give best single-token accuracy, best old-output accuracy and true-partition accuracy with the wrong reference law. This last value averages .96932. Local absence of collisions leaves more distant alternatives unresolved. Even identical clean histories do not imply equal utility of alternative predictions.

## Additional Rival and Distinct checks

Exchanging two style labels may reorder the groups' first representatives. Raw row uniqueness then leaves more than one representation of a partition and law. On Rival I counted 5,372 excess rows across 293 pre-reply banks. Removing those copies kept the first record in original order. Up to .19588 of a bank's original probability mass was removed before renormalizing. Repricing each logged decision in isolation changed 255 actions. Canonicalizing labels and sorting the bank changed 336 choices and already changed actions before any copies were present. Systematic resampling depends on that order.

Distinct is the separate measured removal-only follow-up, outside the original five designs. I used the full same-group matrix as an equality key. It removed 6,426 rows in 292 of 387 augmented banks on its own histories. Across 1,280 orders, all actions, replies, forecasts and counters matched. The unchanged controls and the earliest changed actions across all 16 memory cases agree with the one-step check on original Rival prefixes. First changes were orders 12,11,15,14,14,12,13,14 by group. Their later trajectories generally differ from the one-step checks.

I repeated the Base reconstruction and all 1,520 Base and Alt grades for Distinct. No recorded deadline misses. Fresh Consensus and Rival each scored perfectly on every grouped case. Prefix 16 is identical within seven pairs, while the other pair separates on the sixteenth answer. Giving the latter full marks and using the free-sign bound for the other seven gives a frozen upper bound of 92,970 / 94,208. The follow-up also checks all 160 Consensus and Whole bank records, their 8,519 members after collapse, their positions and fitted signs, and their attainable and unrestricted scores. This use of clean outcomes is strictly retrospective.

Run after the commands above, keeping read_rival.json alongside the reader. The drift records give group, rule, one-based first changed action, duplicate count, original size, alternative action and original action.

```bash
run_check read_tape read_tape_distinct distinct
run_check read_limits read_limits_distinct distinct
run_check read_distinct read_distinct
run_check read_pool read_pool_distinct --all-fixed distinct
run_check read read_base_distinct base distinct
run_check read read_alt_distinct alt distinct
run_check read_followup read_followup
```
