# Calibrating disagreement · G1 revision 1 inconclusive

[Plan](g1_revision_plan.md) · [Caller](lab/separate.py) · [Repeat](replica_summary.json) · [New variants](novel_summary.json) · [Ordering check](lab/rank_check.py)

| Test | Previous buyer raw | New raw | New net | Best blind net | Difference [95%] |
|---|---:|---:|---:|---:|---:|
| Copies | .4609 | .8828 | .8478 | .6972 | .1506 [.0801,.2130] |
| Repeated row | .5391 | .8516 | .8181 | .7362 | .0818 [−.0107,.1750] |
| Nonlinear lamps | .9219 | .9531 | .9172 | .7753 | .1419 [.0575,.2192] |
| Six distinct rows | .5703 | .9063 | .8714 | .7831 | .0883 [.0337,.1206] |

Both new variants passed the numerical criteria. The repeated-row replication lacked a positive lower bound. No pooling or promotion. On each panel the buyer selected an optimal first move on both goals for all 128 pairs, had zero stop and joint regret, and restored the effect after intervention. Targeted excess losses were .2045 [.1034,.3047] and .1812 [.1351,.2293]. True buyer inputs beat shifted ones by .2966, .2593, .3181 and .2262 net respectively (rounded). Fresh restart matched the live reader.

**What explains it?** The buyer now gets the same hand-written signed hypothesis family as the reader. A measurement has value when two consistent inputs predict opposite readings. A press is first evaluated under a direct binding, then revised from the observed effect. This suppresses nuisance votes and detects when moving two inputs together leaves them indistinguishable. The fixed split-only comparator scored lower, but it never values trying an apparently irrelevant press. A post hoc rule paying 0 for a redundant read, .5 for an informative read, .1 for exploratory presses and .3 for proposed splits gives identical reachable action orderings, including ties, at all tested prices in every history. The only ranking discrepancy is an unreachable read after stopping at high price. With the same recurrent tie break the histories coincide inductively. These data cannot distinguish a learned acquisition algorithm from supplied structure plus four constants. The fixed adaptive controller already attains the expected hidden-wiring optimum.

Eight histories, 16 boards per variant and history. All 13,312 scores and fees independently reconstructed. One practice bill per history shared by both panels. All previous failures retained in [G1](g1.md). The 13 lamps repeat combinations and polarities, not 13 independent mechanisms. The goal is still to learn which comparison matters without handing the buyer a signed hypothesis test.

```sh
for i in $(seq 101 108); do python -m lab.separate /tmp/lab_runs "$i" > /tmp/rs$i.jsonl; done
cat replica_10?.json > /tmp/replica.jsonl
cat novel_10?.json > /tmp/novel.jsonl
python -m lab.separate /tmp/replica.jsonl | cmp replica_summary.json -
python -m lab.separate /tmp/novel.jsonl | cmp novel_summary.json -
python -m lab.check_source /tmp/replica.jsonl 820000000
python -m lab.check_source /tmp/novel.jsonl 830000000
python -m lab.rank_check /tmp/replica.jsonl /tmp/novel.jsonl
```
