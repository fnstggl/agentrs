# Retaining an editable machine failed against restart

[Plan](register_plan.md) · [Results](register_result.json) · [All 128 records](register_fixed.jsonl.gz.b64) · [Original four smoke records](register_smoke.jsonl) · [Audit](lab/reg_report.py)

The editor can grow working state. It often grows the wrong state and then fits its display perfectly on a limited history. There are 32 installations per row. Each example is a whole command sequence. At 16 and 32 sequences the learner has seen 144 and 336 outputs respectively. Scores are held-out terminal accuracy.

| Device and budget | Live | Cold at 16, refit | Double cold at 16, refit | Library | Observable transition | Cut | Full cold at 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two flags, 16 | .9935 | .9935 | .9935 | 1 | .8456 | .5436 | |
| Two flags, 32 | .9935 | .9935 | .9935 | 1 | .9475 | .5645 | 1 |
| Three flags, 16 | .8143 | .8451 | .8867 | .5155 | .6384 | .6686 | |
| Three flags, 32 | .8279 | .8660 | .8975 | .5208 | .7317 | .6903 | .9878 |

On the harder devices 21 of 32 live machines fit all training outcomes at 16. Only three were equivalent on **every nonempty word**, checked by traversing the product automaton. Eleven still had observable training contradictions. At 32 the frozen structure could fit only six devices perfectly, with four exact machines. Restart fit all 32 and recovered 24 exact machines. The live minus double-cold intervals are [-.1296,-.0157] and [-.1237,-.0167]. The 32 comparison with full restart is -.1599 [-.2086,-.1140]. Live, base, and restored controls score 1 on keep and relabel. Restoring the binding recovers every live score. Removing it still beats the fixed library on three flags, missing the full edge criterion.

Search spends 9,600 proposed mutations per structural device in the live and standard cold arms. The live search spends 80% before the final batch is available. Cold scores all proposals on the complete transcript. This compares capped search, not equal total computation. Candidate forecasts, rejected slots and padded transition counts are in the record. All 256 live exports were run on the complete test set in separate Python processes, with only the interpreter, graph and inputs. The audit regrades all arms. It does not independently regenerate search randomness or verify buyer optimality.

Keep the library for two flags. Retire that saturated comparison. For ambiguous devices, separate insufficient search after late arrivals from observational ambiguity. Test the final reply in proposal generation with ranking and refit held true. Preserve the frozen-at-16 control. HOLD G2.

Reproduce from evidence/ with single-threaded NumPy and Python. The timing field varies.

```sh
mkdir -p /tmp/regpanel
for k in $(seq 9400 9431); do python -m lab.reg_screen "$k" /tmp/regpanel/"$k".jsonl; done
cat /tmp/regpanel/*.jsonl | python -m lab.reg_report | cmp - register_result.json
base64 -d register_fixed.jsonl.gz.b64 | gzip -dc | python -m lab.reg_report | cmp - register_result.json
```
