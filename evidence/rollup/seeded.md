# Replacing initial whole-program proposals

This [extension](seeded.cpp) includes the unchanged [conventional solver](search.md).
Build the original as documented there first. From evidence/ run

```sh
g++ -std=c++17 -O3 -march=native -shared -fPIC rollup/seeded.cpp -o rollup/.cache/libseeded.so
export ROLLUP_SEED_LIB="$PWD/rollup/.cache/libseeded.so"
python -B -m unittest rollup.test_seeded
```

Call `rollup.seeded.fit(x, y, seeds, scale=1)` with the original integer arrays
and up to 1,024 unsigned expression trees. The [wrapper](seeded.py) checks
operation names, arity, indices, at most seven leaves and two windows.
The same absolute-error sign fit applies to every proposal. The tests
also compare the two control loops against the frozen source after
removing the five injection hooks, and check that an empty list returns
the same tree and all original search fields on synthetic examples.

The same ordered list replaces the first slots of the 3,000 initial
draws in each executed restart. Separate short-expression enumeration,
earlier pair combinations, mutation, repair, pruning, archive and stopping
rules are unchanged. A fitted raw channel can still bypass restarts.
The skipped random draws change the later random tape. Different fits may
also trigger different stopping times or duplicate rates. Equal slot counts
do not establish equal work. Charge the upstream writer separately,
including proposals it rejected, and compare other supplies of the same
length through this interface. Retain the original solver as a competitor.

## Reading the counters

* `injected` is a separate source within `attempts`. Include it along with
  the original source counters. All offered slots and tokens are recorded
  in `provenance`, even when the raw-channel shortcut bypasses injection.
  All injected copies count as attempts. Evaluated copies and cache
  duplicates are separate. Unselected candidates are still charged.
* Costs and signs use input-list order. A value may come from a previously
  evaluated identical expression. A null denotes no available score.
  Membership lists use the first zero-based input index for a syntax,
  even when the writer supplied it repeatedly. `exact` means zero error on
  the paid rows. No external truth or new outcome enters the extension.
* `preexisting` counts distinct supplied expressions already in the
  current pool just before insertion, summed across restarts.
  `new_scored` counts fresh evaluations excluding those overlaps.
  `admitted` counts such trees retained in the first population after
  pruning. `pruned` counts the remainder. `admitted_unique` counts
  distinct indices across restarts. `admitted_by_restart` and
  `exact_admitted` locate those cases.
* `last_by_restart`, `archive_indices`, `survivor_indices` and
  `winner_index` check literal syntax at the last population, combined
  archive, returned shortlist and final selection. `final_is_seed`
  can be true even if the winner was already present or injection was
  skipped. Admission into a restart is separate from direct entry into
  the solver's archive. An equivalent operand permutation can return
  exactly the same answers while failing this syntax check.

These records trace exact candidate membership. They do not attribute
descendants to particular parents, establish all-input equivalence or
demonstrate that supplying a matching expression caused a win.
