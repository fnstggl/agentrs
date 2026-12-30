# Concrete challenges and sparse exceptions work. The fixed comparator ties.

[Precommitment](https://github.com/fnstggl/agentrs/blob/30bac64e1c371cbfeb7075f8cd8fa386bdd7bc6c/evidence/filters/memory_plan.md) · [Scores](memory_results.json) · [Encoder](../lab/filter_memory.py) · [Trial](../lab/filter_follow.py) · [Reader](../lab/filter_follow_read.py)

G2 remains open. Retire filename matching. We achieved the registered local mechanism result. We supplied the algorithm. The simple position-wise readout and cold reconstruction both prevent promotion. No new gate, design change or efficiency claim.

| Accuracy on fresh files, percent | One exception | Two in one position | Two in separate positions |
|---|---:|---:|---:|
| Frozen graph at 16 or repeating the first block |84.57|76.22|74.02|
| Same graph, passive 32 |85.99|80.37|75.68|
| Four preselected identities, targeted 32 |90.23|83.01|83.50|
| Full lookup, one failure allowed, targeted 32 |96.68|93.70|89.31|
| Two fitted IDs, one failure allowed, targeted 32 |96.14|92.92|89.06|
| Compact graph, targeted 32 |96.14|92.92|93.02|
| Fixed position-wise decoder, targeted 32 |96.14|92.92|93.02|
| Sum edge removed, targeted 32 |82.23|74.46|70.90|
| Cold, same evidence, 32 |97.66|94.24|94.68|

32 jobs per column in 16 independent practice histories. All three ordinary families and both unchanged and inverse controls scored 100% live, restart and fixed at both caps, including after removal. Upper control harm 0. All live graphs restore byte-for-byte. At 16 the entire restart comparison is tied. On single exceptions at 32, gains over four slots +5.91 [3.66,8.06], passive +10.16 [6.35,13.62], cut +13.92 [11.47,16.31] percentage points, against cold −1.51 [−3.96,0]. Cold may change the body at 32. Stress columns descriptive only. The lookup table and quadratic also keep only the last single violation. They cannot fix the multi-position conflict.

## What changed

Under the assumed rule many concrete letters used to look the same. Now probe them separately. Preselecting four alternatives retained only 16 of 34 missing permissions in single-exception jobs. Positive votes identified 5 at 16 and 31 at 32. Encode a violated predicate i as i+113i². For two violations the sum modulo 113 recovers i+j since each ID is at most 56. The quotient recovers i²+j², hence the product and unordered pair. Check the count and compare to the fitted exception codes. Three or more violations cannot be authorized by two distinct exceptions because IDs include the position. Only the codes and output polarity change. All 1,596 unordered pairs including repetitions had distinct sums. The position-wise control simply checks each violation separately. This explains the exact tie. It uses 8 registers and 90 nodes versus 3 and 38. Single-exception mean serialized size at 32 was 1,707 vs 863 bytes. The simpler one-violation two-ID decoder used only 656 bytes. These counts do not measure total learning cost.

The reader independently reconstructs the purchased data, votes and decisions using direct set membership, without executing the graph. Reconstruct the allowed sets by single-character substitutions in the host after decisions. The compact decoder accepts the Cartesian product of its expanded sets, so set equality proves equality on all 8^7 inputs. Exact jobs moved from 5/0/1 to 26/22/21 out of 32 per column. Post hoc, every one of the 6/10/11 residual failures allowed at least one wrong letter before refit. The decoder can only expand the sets. Of those 27 cases, 20 had all missing permissions seen and at most two missing. No choice of sparse positive exceptions could retract a false permission. Test bilateral revision on a different source.

## Reproduction

Run python -m lab.filter_follow H DIR/H.json from evidence for H from 89601 to 89616 in an empty directory with single-threaded BLAS, then python -m lab.filter_follow_read DIR. Each history has 32 practice tasks, two openings and eight conditions. The reader was first invoked before 89611 was written and stopped without a score. Re-read all 16 after completion. 256 fresh VM processes ran 2,331 within-job distinct programs, 64 graded files per case. Practice cost 91,136 calls and 21.28 CPU seconds included in 29.72 parent seconds, plus 23.91 child seconds. Outstanding unmetered work includes design and subsequent verification. The practice buyer weights are unused. No trained investigation result. Each arm gets a forced budget. No sealed data.
