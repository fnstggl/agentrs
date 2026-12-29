# Learning which rule to carry forward

[Preregistered decisions](https://github.com/fnstggl/agentrs/blob/3997797cab012191f200cdd781bce64e699507e3/evidence/scan_plan.md) · [Results](scan_results.json) · [Counterfactual audit](scan_audit.json) · [Shared model](scan.py) · [Trial](scan_panel.py)

Four relevant practice installations taught an unfamiliar command rule. The evidence did not establish that adapting the practice strategy helped beyond a fixed investigator with equal practice. Transfer to unrelated and earlier devices failed the safety margin.

## Mechanism

After [the local edit failure](lift.md), I added a general two-state scanner that can change a symbol based on its current state, update its state based on the symbol and walk in either direction. The computer enumerates both transition and output tables. This supplies the grammar and the idea of applying it at a length-preserving command. It is an engineered expansion. The learner infers its other operations from the previous eight small devices, compiles possible combinations and maintains weight over 30 scanner classes plus the original bank. Arbitrary names of the two symbols are marginalized. Each transcript eliminates incompatible machines. Summing surviving prior mass within each class approximates its evidence, multiplied into the prior for the next installation. Planning and export use 15% initial mass as insurance against change. Only this prior transfers across the four new investigations. This is a finite model with an analytic updater.

## Results

32 histories. Three related test installations per history at depths 3, 4 and 5. Exact matches on all finite command sequences, out of 96.

| Practice and test | 8 commands | 16 | 24 | 32 |
|---|---:|---:|---:|---:|
| No additional practice | 3 | 20 | 39 | 65 |
| One relevant installation | 3 | 38 | 65 | 81 |
| First most probable law retained | 3 | 33 | 50 | 65 |
| Four other laws | 1 | 14 | 38 | 57 |
| Four relevant, static practice investigator | 10 | 58 | 81 | 89 |
| Four relevant, adaptive practice investigator | 11 | 62 | 83 | 89 |
| Last row with fitted blind test script | 11 | 55 | 75 | 82 |
| Last row with counterfactual buyer replies | 11 | 62 | 73 | 75 |

At 24 the primary lower bounds are positive. Adaptive gains over no additional, unrelated and fixed practice were 45.83 [33.33,58.33], 46.88 [36.46,57.29] and 34.38 [21.88,46.88] percentage points respectively. The fixed arm retains the top class after the first device. The decisive equal-practice arm updates the same prior from all four but does not use it to change practice purchases. Adaptive over static was only 2.08 [0,5.21] points, failing the strict threshold. Both use the same live test investigator. Replaying adaptive purchases with the unpractised reader gave 39/96 at 24. Using the practised reader on unpractised purchases gave 70/96. Thus both matter in the complete procedure. No demonstrated improvement of the practice algorithm itself.

The [audit](scan_audit.py) gave the grader all wiring and queried how many law classes could still agree on every possible input. Even the privileged observer averaged 3.125 after one installation and 1.0625 after four. The actual investigator retained 5.06 and 1.375, including the old bank. Mean probability on the true class rose from 1.67% before practice to 38.54%, 65.36%, 82.94% and 90.49%. This part concerns the supplied scanner class.

At 32 commands the expanded bank without extra practice solved 28/32 first-symbol changes versus 0/32 for the old bank. The expansion alone made this possible. On separately drawn laws (two of 32 histories happened to share the same class), extra practice took exact recovery from 58 down to 52 of 96. On older devices it went from 29 down to 26 of 32. The harm limits failed. Carrying a prior unconditionally is risky. No broad forgetting or human learning claim follows.

## Accounting and reproduction

Raw rows scan0.jsonl through scan3.jsonl. Each arm stores [exact, final symbol accuracy, goal attained, permutation refit accuracy, fallback] at each prefix. The two replay arms apply the ordinary reader to adaptive experiments (chooser) or the adaptive reader to ordinary experiments (reader). Paired percentile intervals resample whole histories. No multiplicity adjustment. Exact means product traversal of deterministic tables. Goal scores can be much less sensitive. No external tasks or human participants.

Initial practice averaged 4,176.16 commands. Four new investigations cost another 128 commands plus resets. Charging those 128 to just three new devices exceeds the savings of eight commands per device. At that hypothetical saving, 16 future devices would only break even on commands. Fixed 32-command related investigations averaged about 36 ms CPU for adaptive and static practice, 29 ms for the fitted blind arm, excluding scoring and shared setup. These are descriptive, not matched-compute wins. Setup across 32 histories took 18.32 process seconds including controls with caches, apart from replays, pilots, testing and audits.

Run within evidence on Python 3.12 and NumPy 2.3.5 with one BLAS thread. Trials use synthetic seeds starting at 57 million. Keep the original public files unchanged when reproducing.

```sh
python -m unittest test_scan
for i in 0 1 2 3; do
    python scan_panel.py $((i*8)) $((i*8+8)) > scan$i.jsonl
done
python scan_stats.py > checked_scan.json
python scan_audit.py > checked_audit.json
```
