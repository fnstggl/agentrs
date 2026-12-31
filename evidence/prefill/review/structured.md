# Structured acquisition of memory links

Use `prefill.review.structured.active(ask)`. The callback receives one packed list and returns its final integer rating. The buyer returns all 32 words, the unmodified replies, and one decision record per call. It has no cross-form state and never requests intermediate readings. Both designs use the two commissioning words. The [fixed schedule and information bound](certificate.md) give the charges and interpretation.

## Learning groups of readers

Remove reversal using the first literal. The second reply reveals an arithmetic shift, for which the remaining calls simply follow the fixed tape. Otherwise each non-mean probe reveals the default directly at its diagnostic subtotal, with one extra complement for operations 3 and 6. Floor mean reveals half the default rounded down.

In increasing order of the 18 non-mean readers, submit writers 0, 1 and 2 with values 1, 2 and 4. Stop this phase early only if nine readers have matched. For a positive response, the index of the highest set value bit is the largest linked writer among these anchors. This is true under Last, and under Total even when 7 is clipped to 6. Two readers have the same positive label exactly when their read slots agree. Each such group must reach three readers. The two schedules therefore share the start except when all nine matches appear early.

If there is an incomplete group after all ordinary readers, the remaining three mean readers must include its missing members. A wholly unseen group would need all three, so only incomplete groups and no matches can occur. Use one distinct representative per incomplete group, with values 2, 4 and 6 as needed. At most one can match. Stop when the remaining assignments follow from counts. If no group is incomplete, an unseen positive group would occupy all three mean readers. The largest anchor must appear somewhere. If absent it labels those three. Otherwise one mean probe of the at most two missing anchors with values 2 and 4 suffices. With no ordinary match at all, repeat writer 2 at value 2 on one mean reader. The possible replies after decoding are 0 for no memory, 1 for Last and 2 for Total.

An ordinary result of 3, 5 or 6 in the first sweep already certifies Total. When the rule is still unknown, take a known non-mean reader and an anchor confirmed there. Write the anchor twice at 1 then test another writer at 4. The default is either 1 or 4 under Last, and 2 or 6 under Total. This simultaneously determines the rule and checks the additional link. A missing lower anchor can share only a larger anchor's slot. The only possible ambiguity among those three writers is number 0 sharing 1 or 2. The mode question targets that ambiguity if present. Under Total a low bit on the identified ordinary cluster resolves it directly.

## Allocating remaining calls

Test up to three new writers against one representative per known cluster. Any writer with a confirmed assignment is removed from consideration. Others retain the groups they have yet to be ruled out of. For Last the rightmost matched writer is certain and subsequent writers miss. Earlier ones remain unresolved. Total gives the three membership bits except at 6, where the first bit remains unresolved. On a group with only mean readers use 2, 4, 6 under Last, and only 2, 4 under Total. The latter two membership bits survive division by two exactly.

Each extension receipt lists proposals `[label, reader, writers, score, counts]`. The counts are the number of compatible remaining writer assignments for each bit mask in increasing order. Let \(u\) be the number of unrepresented slots and \(a_j\) the number of allowed represented slots for writer \(j\). All represented slots are occupied by known anchors. Exclude \(i\) other slots with coefficient \((-1)^i{u\choose i}\). Each free writer contributes \(a_j+u-i\) choices, a tested miss contributes one fewer, and a tested hit contributes one. An unresolved anchor, if any, can only use represented slots. Multiply and sum over excluded slots. This enforces the onto prior. The reader completions contribute a common factor. The bit-mask constraints above leave the individual writer domains independent apart from occupancy.

Take the most constrained eligible writers per group, breaking ties by raw key. For each candidate mask, count the number of newly confirmed links to that group. This is at most one under Last and at most two under Total. For \(k\) confirmed writers the proxy for seeing at least one at a random goal length is

\[
E(k)=\sum_{h\in\{5,7,9,10\}}21^{10-h}\big(21^h-(21-k)^h\big).
\]

Score each proposal by the count-weighted increase in \(E\), times 6 for each ordinary reader and 5 for each mean reader in the group, summed over readers. These weights reflect the number of single values distinguishable from an empty default. Choose the highest score with the smaller label first. This is a coverage heuristic. It does not account for obscuring writes in future forms, the value of negative evidence or the final decoder's mistakes. If all represented groups are resolved, fill the remaining calls from the fixed schedule.

## Synthetic check

From the evidence directory run

```sh
python -B -m prefill.review.structured | cmp - prefill/review/probes.json
python -B -m unittest prefill.review.test_structured
python -B -m prefill.review.structure_smoke | cmp - prefill/review/structure_smoke.json
```

The [fixtures](test_structured.py) check all anchor partitions, differing positions of the mean readers, permutations of slot names, both signs, all arithmetic shifts, exact small counts, legal packing and candidate consistency. The [synthetic diagnostic](structure_smoke.py) uses 256 unrelated assignments from Random(137294860), both memory rules, and a separate list-based host. It infers only the links forced by single questions under all locally possible rules, followed by transitivity of known links. It intentionally omits several deductions available to the buyer. The true assignments are used for validation only.

| Rule | Fixed links recovered at 32 | Adaptive links recovered at 32 | Verified per arm |
| --- | ---: | ---: | ---: |
| Last | 3,311 | 4,839 | 16,128 |
| Total | 3,698 | 5,490 | 16,128 |

The [receipt](structure_smoke.json) also records the observed cost of all 1,024 tapes, each with 32 resets, 32 replies and 30 defaults. Key counts include defaults. The diagnostic took about 2.7 CPU seconds on one thread. This checks a conservative observable part of the link signal on invented forms. It does not evaluate development devices, score any future goals, or estimate deployment superiority.
