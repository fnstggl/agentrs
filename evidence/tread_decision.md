# Stronger probing, weak structural retention

[Design and frozen code](https://github.com/fnstggl/agentrs/blob/ef4d0a3b93bde700d7bd75ce80f0d49896ed8ba2/evidence/tread_plan.md) · [Cluster intervals](tread_results.json) · [Recalculation](lab/tread_report.py) · [Solver](lab/tread.py) · [Judge](lab/tread_verify.py)

G2 fails. Eight practice histories, each with four fresh terrains under four variants. All 128 jobs were paired with a trained blind schedule. Both buyers get the same initial eight journeys and pay for another eight. The next 16 are passive. Only the terminal bit is observed on each trip. Score is percent correct on 256 longer trips covering all command-count residues uniformly. Take the graph at 16, erase the output table and refit separately at each horizon.

|Commands changed|Journeys|Learned|Blind trips|No new combinations|Restart|Oracle limit of learned graph|
|---|---:|---:|---:|---:|---:|---:|
|Two|16|64.70|59.96|64.21|64.70|80.86|
|Two|32|72.41|63.28|71.48|91.60|80.86|
|Three|16|67.09|62.16|67.19|67.09|85.55|
|Three|32|77.83|66.85|77.44|91.60|85.55|

At 32 active trips beat the learned blind schedule by 9.13 [2.59,16.85] and 10.99 [4.59,15.82] points, exploratory history bootstrap. Active also used more moves (184.2 and 186.0 vs 179.75). The question selection rule is engineered. The learner fits a linear score from actual practice outcomes. The 560 hypotheses are generated before the trial under a supplied periodic motion assumption. The only new graphs over this full library combine possible worlds. Such combinations were available in 56 of 64 changed cases and chosen in four. No consistent benefit over the library or better parent. Removing one heavily used edge hurts substantially but tests a generic dependence. Restoration recovers the original. Keep and relabel score 94.53% and 93.26% at 32, with upper harm versus original wiring below one point.

The learned graph ties restart at 16. After 32 the gap is 19.19 [12.79,25.29] and 13.77 [7.71,20.90] points. Even if the best possible readout were given the test answers, it would fall short of the actual restart by 10.74 and 6.05 points. This follows by counting the minority label in each reached state. Excluding purchased residues gives 69.41% and 75.47% for live at 32. Only one and three of 32 respectively generalize exactly to all finite journeys. Every historical graph could be memorized and still be structurally wrong on these jobs.

The efficient batch solver eliminates hypothesized loops from pairs of contradictory readings without simulating the stream. It reproduces the whole live belief and choice at each cap. Its 16-journey reconstruction took 0.252 CPU seconds total over 128 jobs versus 0.769 for acquisition and 0.127 for live export. Acquisition includes the buyer and host calls. All practice used 99,893 journeys, 608,319 moves and 3.18 CPU seconds across the eight histories. Partial measurements, no compute victory. Full console output varies by machine. Exact replay precludes a strict universal restart advantage.

## Reproduce from evidence

Use one BLAS thread. The archive includes the complete paired records, forecasts, graph exports, predictions, checks and times. Identical graph and label combinations may share interpreter results within a job except for restoration. For the raw report:

```sh
d=$(mktemp -d)
cat tread.txz.b64.* | base64 -d | tar -xJf - -C "$d"
python -m lab.tread_report "$d/tread1" | cmp - tread_results.json
```

For a new execution use a separate empty directory and Python 3.12, NumPy 2.3.5:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for h in {84101..84108}; do python -m lab.tread_trial "$h" "$d/h$h.jsonl"; done
python -m lab.tread_trial grade "$d"/h*.jsonl
python -m lab.tread_report "$d"
```

Next test a purchase that specifically resolves otherwise irreversible confusions before the freeze. No further rounds on this source after that test.
