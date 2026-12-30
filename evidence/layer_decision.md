# A missing dependency is not a bad coefficient

[Registration](https://github.com/fnstggl/agentrs/blob/581cd987d39d80813eabcaa47063a71914ed0345/evidence/layer_plan.md) · [Measurements](layer_results.json) · [Independent grading code](lab/layer_check.py)

G2 failed. On 32 combined jobs the true five inputs survived together in only **one** minimal set at 16. The learner never chose that set. Among graphs it did choose, even refitting with the test answers could give an average of only 67.58%. A freshly searched minimum-leaf tree on identical examples achieved 70.41%. Its advantage over the deployed 64.75% was 5.66 points [1.76,9.96], paired exploratory bootstrap over eight histories. The shortest-tree test was primary. After 32 observations the true set appeared on 28 jobs. By then the live structure was frozen.

|Software setting|Live at 16|Blind at 16|Live at 32|Cold subset at 32|Shortest tree at 32|
|---|---:|---:|---:|---:|---:|
|Configuration fallback|88.67|85.35|89.65|99.22|100|
|Command-line override|77.93|76.95|79.69|98.44|99.22|
|Both|64.75|66.94|65.23|73.14|91.31|

Unchanged and inverted tasks scored 100% for all five listed comparisons. Cold subset ties exactly at 16 for every job. All 4096 bit configurations scored, including training inputs. Cases within a history share the same simulation-trained script. Every graph was checked on a second interpreter, which shares the compiler with the runner. All controls and failures are in the compressed logs. There were 88309 attempted support extensions across live buyers. Process CPU for generation including controls was 18.83 seconds, 3.87 in training, 1.73 in live buying and 0.45 in the corresponding 16-reading batch subset recovery. Partial timings, excluding grading. No matched cost win.

## Why change the algorithm

The online filter keeps only minimal sets intersecting every observed conflict. That is exact for today's minimal solutions. The data can support a smaller explanation until one unusual configuration requires a different input. Minimality across the whole problem favors one global shortcut. Numeric ties also favor low-numbered settings, which makes the two nominally equivalent three-input tasks different. The cold tree considers settings that matter only after a preceding condition. Keep that control. One final test will keep conditional explanations alive even when a single input still fits everything. Evaluate whether they change the experiments, improve the single deployable graph, and survive a refit. Then retire the setting task.

From evidence with Python 3.12 and NumPy 2.3.5, export OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Concatenate layer1.txz.b64.* in numeric order, decode base64 and extract xz tar in an empty folder. Run python -m lab.layer_summary DIRECTORY/layer1 to reproduce layer_results.json. Entries are mean, 95% endpoints and worst history. For a new acquisition run python -m lab.layer_trial H DIRECTORY/H.jsonl for H 86101 to 86108. Redirect python -m lab.layer_check DIRECTORY/H.jsonl to DIRECTORY/H.checked. Timing varies.
