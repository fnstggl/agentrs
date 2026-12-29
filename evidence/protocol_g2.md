# G2 remains open on harder protocol changes

[Frozen design](protocol_g2_plan.md) at 4792019a12c2eca37d99d9cc47656c9f98a46ccf · [Results](pg2_summary.json) · [Practice](pg2_fits.jsonl) · [Post hoc analysis](pg2_post.json) · [Independent scoring code](lab/check_field.py)

Eight practice histories each supplied a learned linear price model and a separate tie breaker. A hand-written search edited a given machine, submitted probes, emitted a single transition program and discarded its output weights. The history groups share the generator. The development test measures specific controlled changes to a given program.

| Terminal accuracy | Two redirects | New hidden state |
|---|---:|---:|
| Actual start at 8 | .82712 | .80163 |
| Live at 16 | .97921 | .89376 |
| Live, same graph refit at 32 | .97921 | .89394 |
| Single edit library at 16 | .86139 | .84733 |
| Restart with 16 | .97179 | .89246 |
| Independent constraint solver with 16 | .99434 | .90054 |
| Frozen initial buyer with 16 | .93926 | .87720 |
| Fixed adaptive disagreement with 16 | .97862 | .91117 |
| Cut first binding at 16 | .82022 | .80649 |

All 512 cases passed an independent reconstruction of costs counted in the trace, graph edits, fresh output assignments, all length-nine terminal scores and all-length equivalence for all 18 arms. This verifier shares the generator. Logs cannot prove forecast timing or unrecorded search internals. The unmodified and relabel controls reached 1.0 at both endpoints. Restoration recovered every live graph. The 16-trace live advantage over the matched restart was .00743 [-.00095, .01535] and .00129 [-.01351, .01729]. The independent solver beat live on the first family. On the second, a fixed buyer beat live by .01741 [.00731, .02791]. Chronological reconstruction tied exactly. Retire the learned linear buyer as the default. Do not advance to E.

**Why later evidence barely helps.** With 16 traces only 97/128 and 11/128 programs were exactly correct on all words. Of the errors, 27 and 87 matched every observed output. At 32 only 5 and 20 errors were still consistent with all observations. A fresh majority fit to a fixed graph cannot fix a wrong transition. Handing the fitter the true graph gave perfect terminal scores even at 16. An oracle picking the best one-edge redirect could improve 31 and 106 programs. Requiring it to also lower observed error leaves just 4 and 6. These are retrospective bounds using host truth. No update used them.

**Costs.** At 16, live and matched restart each scored 1,280 proposals per case, 1,120 discarded per case on both structural families. Live also paid for forecasting. Search and probe CPU times for 128 cases were 3.15/3.88 s live, 1.61/2.07 s restart and .15/.92 s independent solver, the latter two reusing live observations. Practice cost another 2.53 s and 13,312 words total. No matched all-in or time-to-threshold claim. Each active and passive observation is charged. The start contains 40 input commands, the 16- and 32-trace fits contain 88 and 200. Every pg2_I_KIND.jsonl file contains 16 cases, e.g. [history zero](pg2_0_nested.jsonl). Within each record, the separate initial field is the actual eight-trace score. Arm q8 is retrospective.

From evidence/ with single-threaded BLAS and NumPy, check the public rows with

```sh
python -m lab.field_panel . | cmp pg2_summary.json -
python -m lab.field_post . | cmp pg2_post.json -
python - <<'PY'
import json, glob
from lab.check_field import verify
assert sum(verify(json.loads(line)) for f in glob.glob('pg2_?_*.jsonl') for line in open(f)) == 512
PY
```

For regeneration use an empty output directory and run python -m lab.field_panel DIRECTORY I for I from 0 through 7. Timings vary. The next question is whether reopening structure when the observations contradict it improves deployment beyond simply rebuilding with all the same data.
