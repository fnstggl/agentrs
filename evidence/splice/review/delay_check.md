# Independent recurring-bit upper bound

The [scored refinements](../delay.json) start from the first [prior-project](../projected.json) table in each of 96 cases. I kept those selections fixed. I regenerated the device, reset, paid words, and 64 held words with the [independent paired reader](paired_check.py). Both [projected program digests and grades](../projected_grade.json) matched for every case. The reported five maxima and the smallest attaining code all matched an independent exhaustive search.

## Enumeration

Write the update on each edge as c XOR (a AND b), with b the old bit. Every unary Boolean function appears exactly once. Its two truth-table outputs are c and c XOR a. For each carry assignment a, read each path backwards, including the last edge with zero carry if one exists. The final bit equals the parity of the c values on that suffix since the initial b is zero. Repeated visits cancel in pairs. Changing one c therefore toggles a known set of final bits across words.

The [reader](delay_gray.cpp) walks the c assignments in reflected Gray order, using one bit per word. It evaluates one program at a time. Within each original end state, masks partition the 16 paid, 32 paid, and 64 held destinations by predicted bit. Positive and negative counts determine the fitted readout. Empty bins use the global paid majority and ties give zero. Summing the larger held count per bin gives the best unrestricted Boolean readout for that program. The carry-zero slice reproduced all five [incoming-edge bounds](../split.json). Setting both vectors to zero also reproduced the unsplit grades.

The sweep explicitly visits all its claimed candidates. Of 177,337,536 truth tables, 130,356,896 preserve the early predictions on every nonempty word. To decide preservation, start at the refined reset, inspect all outgoing edges and continue through all reachable states. Each step projects to its original destination, so any mismatch there is witnessed by a nonempty word. A differing initial output alone is irrelevant unless an edge returns to reset. The search counts assignments, including ones that differ only on unreachable entries.

## Results

Each family has 2,048 held replies. Early, late and preserved use the prescribed refit. Each column can select a different program for each case. The last column uses the independently fitted fresh projection at 32.

| Family | Frozen at 32 | Best early | Best late | Preserve early | Free readout | Fresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| iid3 | 1,904 | 1,925 | 1,973 | 1,955 | 1,985 | 2,010 |
| iid4 | 1,845 | 1,897 | 1,935 | 1,906 | 1,963 | 1,930 |
| copy | 1,879 | 1,936 | 1,957 | 1,936 | 1,988 | 1,953 |
| Total | 5,628 | 5,758 | 5,865 | 5,797 | 5,936 | 5,893 |

Even the sum of per-case hindsight maxima under the required late refit trails fresh by 28. It wins in 18 cases, loses in 18 and ties in 60. Preserving all early outputs reduces the optimum in 24 cases. When one code must serve both refits, its best combined total is 11,600. In 13 cases no one code attains both separate maxima.

This veto applies to the aggregate on these exposed cases, these frozen parent tables, this single dependent bit and the specified majority head. The unrestricted readout exceeds fresh overall. Two families have some hindsight headroom under the original refit. None of the hindsight choices gives a legal selection rule. No inference about another parent, a changed readout, or a new sample follows.

## Replay

From the evidence directory with Python, NumPy and a C++17 compiler, run

```sh
PYTHONPATH=. python -B splice/review/test_delay_check.py
PYTHONPATH=. python -B splice/review/delay_check.py | cmp - splice/review/delay_check.json
```

The 480 witness slots have archived codes. The reader reconstructs D01 bytes, checks them against the production compiler, reloads each, then checks every register transition and all word traces. It verifies scores with scalar simulation, preservation by both product traversal and behavior minimization, and the readout bound by fitting directly on held labels. The [receipt](delay_check.json) binds the reconstructed exports and the per-case search records including tie multiplicities. The original diagnostic did not store separate historical bytes. The D01 interpreter is shared.

Three tests cover 8,384 scalar trials across five small panels, the production native routine, and the independent Gray sweep. They exercise unanimous and tied labels, reachable change on an unseen word, first positive return at depth four, an unobservable reset label, malformed inputs, and tampering with the optimum, tie rule or count. The review takes the projected choices as inputs and does not attest their training, selection, historical timing or process isolation.
