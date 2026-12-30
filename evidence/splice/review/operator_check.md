# Exact return-table review

From the evidence directory, build the cold checker in temporary storage and run the independent oracle.

```sh
work=$(mktemp -d)
export SPLICE_COLD_LIB="$work/cold.so"
g++ -std=c++17 -O3 -shared -fPIC splice/cold.cpp -o "$SPLICE_COLD_LIB"
PYTHONPATH=. python -B splice/review/test_check_operator.py
PYTHONPATH=. python -B splice/review/check_operator.py | cmp - splice/review/operator_check.json
```

## Direct enumeration

The oracle expands whole tables under a uniform table prior. It resets at the start of each word, follows the actual sequence of arguments and keeps the tables agreeing with every observed final state. It counts all unvisited entries and forms a fresh integer histogram for every query. The checks compare witnesses, counts, all bins, infeasibility, variable order, rank selection, prefix updates and canonical D01 bytes. Reloaded integer executions are compared with the direct state trace. The implementation under review supplies the D01 interpreter.

The corpus includes all 729 partial labelings of the six binary words of lengths one and two, under each interface, plus additional fixtures. It covers two or three states and one through three events. There are 1,682 fixtures including repeats, with 6,597 observed rows. All 3,877 rows on the 861 inconsistent paths are included. The 3,426 diagram calls and 1,682 cold calls matched, including 54,154 and 26,980 query histograms respectively. The additional 156 prefix tests check every surviving table by rank and membership. On exhaustion both algorithms withheld counts and forecasts. A checked partial witness is allowed in the cold search. Its existence cannot certify uniqueness.

### Three traps

Write a, b and c for events 0, 1 and 2. Start at zero.

* With two states and two events, aa returning zero permits the pair of returns on (0,a) and (1,a) to be 00, 01 or 10. Both marginals permit 1, but 11 contradicts the evidence. The b returns are free. Twelve tables remain and the one-event forecast on a is [8,4].
* With three events, abc returning zero admits 32 binary tables. Project onto (0,a), (1,b) and (1,c). Every binary triple except 111 occurs. Even checking all pairs of these choices would admit the impossible triple.
* Suppose b returns 1, ba returns 0 and aa returns 1. The first two force (1,a) to return zero. If (0,a) returns zero the second a repeats the same call. If it returns one the second a uses (1,a). Either way aa must end at zero. A fresh independent choice on each frame would permit the fictitious trace 0 → 0 → 1.

## When behavior is identified

Let s be the number of states and a the alphabet size. State names are observed directly as final replies. For a fitting table, let r states be reachable from reset. Changing any of the remaining a(s−r) entries alone or together preserves all behavior. Any other behaviorally identical table must agree on every reachable entry. Append the relevant event to a shortest word reaching its row. The two replies before the extension agree by hypothesis and the final replies pin the entry. A shortest access word needs at most s−1 events. Equivalently, any two distinct behaviors can be separated with at most s events.

Consequently a complete, nonempty support identifies one behavior exactly when its size equals s raised to a(s−r) for a fitting witness. The memoryless interface has equivalence classes of size one. The oracle checks class sizes both by reachability and by evaluating all words through length s, and checks the production access reconstruction on every full-memory table in the small universe. For instance, the 19,683 three-state, three-event tables give 16,043 behaviors.

## Worst-case query cost

Let C(s,a) count tables reaching all s named states. Each smaller reachable subset of size r contains reset and supports C(r,a) restricted tables. Unreachable rows vary freely. Thus

```text
C(s,a) = s^(sa) − Σ[1 ≤ r < s] choose(s−1,r−1) C(r,a) s^((s−r)a)
B(s,a) = Σ[1 ≤ r ≤ s] choose(s−1,r−1) C(r,a)
```

B counts distinct behaviors. An adaptive strategy with q terminal replies has at most s^q leaves. Breadth-first access needs at most sa replies, one per reachable entry. The exact integer recurrence gives s^(sa−1) < B ≤ s^(sa) at each of the six [preflight shapes](../trial.md). The access method is therefore worst-case optimal for certain recovery of arbitrary observable behavior at those shapes. These bounds permit unrestricted reset words and exact final state names. They make no assertion about fixed random purchases, sample averages or different readouts.

The small-table comparisons and analytic bound do not certify residual searches at larger shapes, resource timings, learning or any gate result.
