# A correct state distinction can coexist with a wrong graph

[Plan](distinction_plan.md) · [Learner](lab/distinctions.py) · [Host](lab/worlds/edit_window.py) · [Results](distinction_results.json) · [All trials](distinction_trials.gz.b64) · [Independent checks](distinction_checked.jsonl)

The pilot failed. On all 24 devices with a new edit, every observed display was fitted and all 824 recorded pairs of look-alike histories with different futures were separated in the exported graphs. No exported graph was correct on every input sequence. The 24 devices are relabelings of three mechanisms with different observations. The evidence is exploratory.

The persistent object stores an incompatibility whenever two histories give different outcomes to the same continuation. Different histories that look identical now can require distinct internal states. The learner proposes merging them until there is evidence against doing so. Later contradictions prevent those merges even when an old graph is discarded. Rebuilding from all 16 chronological traces recovered the entire panel on every device. The stored facts are reproducible from evidence.

| Operation | 16 live | 16 disagreement disabled | 16 batch merge | Frozen graph refit at 32 | New graph at 32 |
|---|---:|---:|---:|---:|---:|
| Overwrite | 45.9% | 44.0% | 41.6% | 45.9% | 70.1% |
| Insert | 71.4% | 69.9% | 72.5% | 75.1% | 83.5% |
| Erase | 40.5% | 40.5% | 33.1% | 43.2% | 89.6% |
| Keep and relabel, each | 92.4% | 92.4% | 94.7% | 92.4% | 100% |

The judge counted final display hits over all 4^14 command words from reset. It also walked the reachable product of learner and host to find a shortest failure on any finite input. One edge cut actually helped insertion. The implementation cannot claim that the retained structure was sufficient.

## Why the buyer failed

At each purchase eight variants of the same greedy merge strategy were attempted. On 142 of 192 decisions on changed devices these reduced to one unique graph. Only 28 choices separated forecasts. Among 164 unanimous decisions, on 49 the entire panel was wrong about the trajectory. When the only hypothesis is wrong, its disagreement with itself is zero for every possible question. Generating more questions does not fix this blind spot.

One further test is warranted. Challenge transitions whose predicted destinations are poorly constrained, even if all current graphs agree. Compare to a cheap strategy that explores under-observed transitions without constructing any challenger. Give the conventional reader every paid example. Keep G2 open.

## Reproduction

The original pilot also ran an ungraded 81001 integration check first. The comparison is deterministic except for timings.

```sh
d=$(mktemp -d)
base64 -d distinction_trials.gz.b64 | gzip -d > "$d/window.jsonl"
python -m lab.distinction_check "$d/window.jsonl" > "$d/check.jsonl"
cmp "$d/check.jsonl" distinction_checked.jsonl
python -m lab.distinction_read "$d/check.jsonl" | cmp - distinction_results.json
# Optional fresh run
python -m lab.distinction_trial "$(mktemp -d)"
```
