# Refine the operation before replacing the graph

[Locked plan](https://github.com/fnstggl/agentrs/blob/528d9295911a23f092cfc9059a6d966cd1a5b3dc/evidence/focus_plan.md) · [Code](focus.cjs) · [Scores](focus_results.json) · [Paired analysis](audit_focus.py) · [Crossed deployment](cross_focus.cjs) · [Checks](focus_checks.json) · [Verification](verify_focus.py)

**Keep the simple shortlist.** On 96 new synthetic problems in 32 independent histories, first choose 16 plausible computational graphs, then subdivide each candidate boundary cell for those graphs. This cut mean squared error by 49.6% relative to distributing the same number of candidate fits across all graphs. The more complex rule that let one contradictory example be omitted for screening produced exactly the same deployed losses on every problem at both endpoints. Drop that rule.

| Mean loss | 12 labels | 32 labels | Aligned at 32 | Reversed at 32 |
|---|---:|---:|---:|---:|
| Original coarse resolution | .008423 | .008144 | .008427 | .007577 |
| Global search | .008665 | .007601 | .007739 | .007325 |
| Standard shortlist | .005877 | .003832 | .003592 | .004312 |
| Robust shortlist | .005877 | .003832 | .003592 | .004312 |

The primary paired gain at 32 was .003769 [.002002, .006126] against global and .004312 [.002146, .007468] against coarse. It won 27 and 26 of 32 histories respectively. Leaving out the single most favorable history gives .002879 and .003060. All intervals use 10,000 paired history resamples. The median recipient loss changed more modestly from .001907 for global to .001597 for standard. The largest gain over global was .079652 in 91326/0. The largest harm was .008765 in 91307/2.

Further observations helped standard by .002045 [.000630, .004287] from 12 to 32. The difference in this improvement over global is .000981 [−.000242, .002267]. The final outcome is better. Whether the learner uses those additional 20 labels better than the equally funded alternative remains uncertain.

## What caused the improvement?

In the earlier four examples selected for their large errors, bad graph substitutions looked important. In the fresh panel only two out of 96 committees changed their graph counts at 32. Of the observed .004312 improvement over coarse, .004195 came from the 94 cases with identical graph counts.

To isolate the effect, hold the exact multiplicity of each graph in a 16-member committee fixed. Recalculate the boundary setting distribution conditional on each graph at each resolution. Draw its settings with the same conditional quantiles, fit new output coefficients and grade on the same 96 hidden queries. This replaces the earlier joint quantile sampling, so the top left cell differs slightly from the original score.

| Graph counts from | Coarse boundaries | Refined boundaries |
|---|---:|---:|
| Coarse search | .008139 | .003977 |
| Standard shortlist | .008091 | .003832 |

Refining boundaries alone while retaining original graph counts gained .004163 [.001996, .007324]. Changing graph counts alone at fine resolution gained .000145 [−.0000004, .000435]. Averaging both orders of intervention attributes .004211 to resolution and .000097 to graph counts. This post hoc comparison supports finer inference of a learned operation within a supplied family. It provides little evidence for better architectural selection.

## Verification, cost and limits

Replayed practice and recipient inputs from recorded actions in Node 24.24.0, checked 384 live replies, reconstructed global, standard and coarse 32-label exports and matched all scores within 1e-10. The separate arithmetic check rebuilds the table and rejects six corruptions. These checks reuse the original implementation. They are internal reproducibility tests.

The primary run took 133.336 summed panel seconds across four concurrent processes. Each history had 256 direct component observations and 48 practice rows. Each recipient had eight initial labels, four adaptive measurements and 20 passive labels. All arms shared that path. Practice required 9,953,280 candidate fits and live recipient acquisition required 22,394,880. Endpoint comparisons computed 29,859,840 additional candidate fits including the redundant coarse fit within global, and 12,288 fresh readouts. Standalone standard and global each use 67,392 candidate fits per endpoint versus 46,656 coarse. Real implementation costs can differ. Verification and crossover took an additional 113.146 summed seconds, 9,953,280 practice fits, 13,074,210 recipient fits and 10,752 fresh readouts. These counts exclude the initial component regressions, exploratory runs and development. No fixed-quality speedup claim.

The environments share the same two operation types and known form of boundary shift. The new inference happens after acquisition. This is a separate JavaScript study. It does not verify the Python worker, autonomous invention, transfer to a different class of mechanisms, recursive improvement or human learning efficiency.

## Reproduce

Run from the repository root. Use the Node version above to avoid changes to near-tied active choices. Elapsed times vary.

```sh
for k in {0..7}; do
  node evidence/focus.cjs $(seq $((91300+4*k)) $((91303+4*k))) > evidence/focus_$k.jsonl
done
python evidence/audit_focus.py > evidence/focus_results.json
for j in {0..3}; do
  node evidence/cross_focus.cjs evidence/focus_$j.jsonl evidence/focus_$((j+4)).jsonl > evidence/cross_focus_$j.jsonl
done
python evidence/verify_focus.py
```

Raw histories [0](focus_0.jsonl) [1](focus_1.jsonl) [2](focus_2.jsonl) [3](focus_3.jsonl) [4](focus_4.jsonl) [5](focus_5.jsonl) [6](focus_6.jsonl) [7](focus_7.jsonl). Crossed fits [0](cross_focus_0.jsonl) [1](cross_focus_1.jsonl) [2](cross_focus_2.jsonl) [3](cross_focus_3.jsonl).
