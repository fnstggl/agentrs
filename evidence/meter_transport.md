# What survived a change of display?

[Plan](meter_transport_plan.md) · [Executable](meter_transport.mjs) · [All graphs and results](meter_transport_result.json)

On the three excluded development histories, the practice code captured how a counter was displayed. When the symbols changed, solving for a new display mapping helped. A cold learner with the three possible four-cycle tables made exactly the same repairs. There is no additional evidence of structural transfer in this test.

I kept the actions and hidden devices fixed and applied all 24 permutations to the visible symbols. Eight preserve the change code up to renaming of effects, including identity. The other 16 break it. Each cell below counts final-symbol hits on the next eight words after eight setup words, divided by the total over three recordings and all permutations in the indicated group. All inputs are previously collected development trajectories. Repeated permutations do not increase the sample size for inference.

| Device | Original code, preserved | Original code, broken | Known mapping, broken | Adapted or cold, broken | Literal, broken |
|---|---:|---:|---:|---:|---:|
| CSV | 88/192 | 104/384 | 176/384 | 176/384 | 144/384 |
| Line splitting | 128/192 | 112/384 | 256/384 | 256/384 | 176/384 |
| Trailing run | 72/192 | 144/384 | 144/384 | 336/384 | 336/384 |
| Keep | 112/192 | 264/384 | 224/384 | 384/384 | 384/384 |
| Relabel | 112/192 | 264/384 | 224/384 | 384/384 | 384/384 |

Giving the known mapping restored the predictions of the original code under every permutation. The adapted and cold options selected identical tables, graphs and readouts in all 360 comparisons. This equality has a simple explanation. All three prior tables are cycles. Enumerating all their renamings and removing duplicates yields the same three choices as constructing cycles from scratch. Both calibration rules also have the literal option. Their equivalence is structural and expected. The useful measurement is the damage from leaving a mismatched prior in place. Even a correct mapping can preserve an inappropriate prior, as on trailing runs.

The independent reader uses deterministic tie-breaking and the first consistent solution. It differs from the Python buyer and solver. It neither selected these words nor saw their later observations during fitting. The pilot histories had been inspected before this intervention. No claim about new devices or the G2 gate follows.

Run from evidence with `node meter_transport.mjs > /tmp/transport.json` and compare with meter_transport_result.json. The Node run reproduced the JavaScript core's records. A separate graph walk verified 1,800 scores. Each results array gives model index, correct final labels, correct steps, and entirely correct words. Summary arrays give the same three counts followed by fallback count. A model with zero modes used the last-key fallback.
