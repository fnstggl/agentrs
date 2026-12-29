# Do more actions help?

[Design](panel_plan.md) · [Independent calculations](lab/panel_read.py) · [Full curves](panel_summary.json) · [Stronger controls](attain.md) · [Support repair](repair.md)

All 8 training histories × 16 fresh starts × four C05 checkpoints × six action caps were paired. The 12 original arms yield 36,864 deployments. Each checkpoint also uses a shared archive of 0, 100, 512 or 512 additional practice starts respectively. Six buttons per board were tried and scored with and without reading, costing 53,952 sampled responses across archives, including repeated practice prefixes. The actor continuation backpropagates paired returns through both decisions. The planner fits transition and reward heads and searches two commands ahead. The value estimator fits paired gains and reconsiders after each button. Each uses a supplied signed-projection reader. Structural slot untested.

| Cap | Original value policy quality | Net | Recurrent continuation quality | Learned simulator planner quality | Optimal blind schedule net |
|---|---:|---:|---:|---:|---:|
| 0 | .461 | .461 | .461 | .461 | .461 |
| 1 | .461 | .431 | .461 | .461 | .461 |
| 2 | .664 | .636 | .656 | .461 | .840 |
| 4 | .672 | .641 | .664 | .461 | .869 |
| 8 | .672 | .640 | .703 | .461 | .892 |
| 16 | .672 | .640 | .711 | .461 | .892 |

Final checkpoint, including its 512 extra practice starts. Blind schedule optimal in expectation for the supplied mixture, evaluated on actual draws. At four moves value quality goes .461, .695, .672, .672 across checkpoints. More recurrent practice does little for this rule because its press ranking depends mainly on the separate additional archive and uses the recurrent scores only to break ties. Neither this buyer, the recurrent continuation nor the planner reached .80 by 16 moves. The planner used 346,584 simulated expansions across the panel. There is no matched compute win. The masked two-step training objective also does not constrain other logits at unrestricted deployment. All costs are incremental to the earlier pilot, exclude some serialization and orchestration, and use in-process judging. They cannot establish all-in savings.

At four moves, the original value rule lost .2277 net to the optimized blind schedule, 95% paired interval [−.2830,−.1665]. A separate diagnostic examined the missing practice context. Its corrected estimate belongs to a different board set. No replacement of the original result.

The records panel_SEED_CHECKPOINT.json contain board index, hidden-binding flag, cap, common untouched cases and [quality, charged thousandths, action indices, trajectory digest prefix]. The reader reconstructs every world and every choice independently from the actions. It verifies fresh table correctness on all disagreement inputs, availability of ordinary held-out questions, fees and training archive size. Tests check the isolated caller against the fast path on a small fixture. Only compact trajectories are public. The memory cost field counts exported tables and excludes resident parameters. The controls addition is reported separately in extra. Fitted blind comparisons under points are descriptive maxima within the original controls.

```sh
python -m lab.panel_read > /tmp/c11.json
cmp /tmp/c11.json panel_summary.json
python -m unittest test_panel test_blind test_repair
python -m lab.panel /tmp/lab_runs 101 109 > /tmp/panel11.jsonl
```

Timings vary on rerun. See [pilot instructions](learner_plan.md) for regenerating the checkpoints.
