# Useful repaired circuits, G2 failed on the restart comparison

[Registration and code](https://github.com/fnstggl/agentrs/blob/97bbfd53f3da496cb33a6f702f4bee9f80d8e65a/evidence/rack_plan.md) · [Results](rack_results.json) · [Bound](rack_ceiling.json) · [Audit](lab/rack_audit.py)

Eight histories, 144 development jobs. Higher is better on 128 longer journeys per job. Same 16-reading structure, separately fitted at each cap. Counts in the last column require correct behavior for every finite word.

|Change|Live 16|Blind 16|Source 16|One edit 16|Restart 16|Live 32|Restart 32|Exact live 16|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Keep|100|100|100|100|100|100|100|24/24|
|Invert|100|100|100|100|100|100|100|24/24|
|Different sensor|100|100|100|70.12|100|100|100|24/24|
|Wire|97.14|93.82|76.20|97.59|97.14|97.14|100|19/24|
|Interaction|94.73|92.64|84.96|93.95|94.73|94.73|99.35|16/24|
|Double|82.16|71.94|74.64|79.10|82.16|82.16|93.36|4/24|

The source fits any signed register. The one-edit comparator first ranks using only the original register and its inversion then fits any register, which hurts it on sensor changes. Use the stronger source there. The full grammar also admits a fixed library of 361 squared transition combinations. Its most probable consistent entry, including unchanged behavior with readout changes, is exactly the batch reconstruction. All comparisons are exploratory with eight independent clusters.

## What changed

The experiment extended the predictive graph with new two-input logic. For one changed interaction removing the selected edit and refitting costs 9.77 points at 16, paired 95% interval 2.83 to 19.73. Every restoration recovers the bytes and answers. Two changed commands show a 10.22 point gain over trained blind buying [5.34,14.58], but the removal effect there is only 3.35 [−1.43,8.14]. The tests use constant purchases. A stop recommendation did not control the budget. The active buyer learns a score for simulated outcomes, using an engineered disagreement calculation. It does not learn the Boolean language itself.

The independent code rebuilds the calibrated coordinate map on all 64 source states, generates the full 130,321 transition combinations plus 11 other readouts, filters by every answer, verifies pre-purchase votes, posterior masses, rival forecasts and coverage, checks the exported graphs and recomputes sparse readouts and exact equivalence. It reuses the host, graph compiler and VM. Internal verification only. In all 288 runs the truth survives. For double changes at 16 the median number of explanations is 50, and in 12 of 24 active jobs a simpler explanation fits, so the true one cannot win the current ranking. By 32 this happens once. Refreshing the output alone gained nothing for live. Fresh batch enumeration wins by 11.20 points [3.94,18.20] at 32.

## Information limit

On double changes, assume the intended uniform independent sampling of 180 distinct edits per command, conditional on the source. Every assignment induces a distinct behavior. One can load any six bits with the shift commands, apply the changed command and shift a differing bit out. Each of the 32,400 correct answers is therefore distinct. The original setup tests each side separately four times. Count assignments giving each eight-bit response r. Even an oracle with the source, family and arbitrary binary queries has at most 256 leaves per response after eight further readings. Summing min(count(r),256) and dividing by 32,400 gives an upper bound on expected exact identification. Across the 24 opening schedules this is **38.72%**. It does not bound fractional prediction accuracy or realized draws. It assumes no access to seed or device internals. See [calculation](lab/rack_bound.py).

## Costs and decision

19,400 source readings, 433,086 actions and 68,099,424 simulated candidate transitions in practice. Across 144 live jobs acquisition used 5.20 billion simulated transitions, 40.30 CPU seconds. Restart given those readings took 2.61 and 4.45 seconds at 16 and 32. Live and blind had equal readings but 92,545 and 95,796 command steps respectively. Total generation process CPU 126.47 seconds including controls, maximum RSS 83,588 KiB. Separate checker about 22.7 CPU seconds. Timers cover different scopes, exclude design, and establish no efficiency benefit. No strict superiority over chronological replay is possible given identical randomness, state, transcript and every original computation. Here even direct batch without replay ties at 16 and wins at 32. Preserve both controls. Test whether designing the opening can raise the information ceiling. Keep subsequent stages locked.

## Reproduce

From evidence, with Python 3.12, NumPy 2.3.5 and one BLAS thread:

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=$(mktemp -d)
cat rack1.txz.b64.* | base64 -d | tar -xJf - -C "$d"
python -m unittest test_rack_host test_predictive test_rack_edit
for f in "$d"/rack1/*.jsonl; do python -m lab.rack_audit "$f" | cmp - "${f%.jsonl}.check"; done
python -m lab.rack_report "$d/rack1" | cmp - rack_results.json
python -m lab.rack_bound "$d"/rack1/*.jsonl | cmp - rack_ceiling.json
~~~

Regenerate from scratch with python -m lab.rack_run H DIRECTORY/H.jsonl for the registered history numbers and redirect the checker to DIRECTORY/H.check. Timing and RSS vary.
