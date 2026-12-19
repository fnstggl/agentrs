# BMRE stage 1 — results

Bayesian Mechanism Revision Engine (`swm/src/swm2/revision/`) against the existing SWM fixed-order diagnosis and
two BOCPD baselines, on the controlled diagnosis benchmark (`swm/experiments/swm3/revision/diagnosis_bench.py`).
The protocol, the decision criteria and the expectations were fixed in [PREREG.md](PREREG.md) before the runs
reported here. Development used seeds 0–11; everything below uses the pre-registered seeds (main 100000–100099; meta
500000+/600000+/700000+). CPU only, $0 spent (the optional LLM arm (g) was not run).

## Summary

* **Diagnosis accuracy, pooled over 19 conditions x 100 streams:** BMRE 77.7% [75.9, 79.6] vs SWM `diagnose()`
  39.4% [37.3, 41.8], BOCPD 32.7% [30.6, 34.7], robust BOCPD 31.0% [28.9, 33.0]. Paired difference vs SWM
  +38.3 pp [35.7, 40.8]. Regret (prediction errors vs the true outcome, minus the true mechanism's) 5.7 per
  320-case stream vs 15.8 (SWM), 16.0 (BOCPD), 14.1 (robust BOCPD).
* **Pre-registered verdict.** vs BOCPD raw and robust BOCPD: all three criteria met -> *BMRE is better*. vs SWM:
  accuracy and regret criteria met, **the false-noise-attribution criterion is NOT met** (BMRE 26.5% vs SWM 12.5%
  pooled over the four exception conditions, difference +14.0 pp [9.3, 18.3], wrong direction) -> under the
  pre-registered rule, *BMRE is not declared better than SWM*. Post hoc: on the two plain exception conditions BMRE
  dismisses fewer exceptions (3.5% vs 6.5%); the excess comes from `hard_conj_exception` (an exception keyed on a
  conjunction, outside BMRE's grammar: BMRE says "unchanged" 70/100 times, SWM 35/100) and `exception_noise` (BMRE
  commits the — real — corruption before the exception in 24/100 streams).
* **False change rate** (committed regime change where the conditional mechanism did not change): BMRE 13.5% vs
  SWM 3.0% (worse), vs BOCPD 51% / 49% (better). BMRE's excess is concentrated in `hidden` (83%: it commits a
  regime change before the latent switching shows) and ~12–15% in misspecified / noise / source_noise / input_shift.
* **Meta-learning did not help.** K = 80 vs K = 0 training streams: diagnosis accuracy −0.8 pp [−3.3, +1.7] on
  held-out streams of the training family, **−2.9 pp [−5.4, −0.8] on the held-out family** (negative transfer,
  mostly `cat_change` 81% -> 69%); regret −0.4 [−0.6, −0.2] on the held-out family, no change on the training
  family; adaptation cost no significant change. In the main comparison the meta-learned priors (bmre_full) are
  1.8 pp [0.8, 3.0] *worse* than the hand-set priors (bmre_noprior).
* **Probes help a little:** +2.3 pp diagnosis accuracy [1.2, 3.4], −18 cases adaptation cost [−21, −15],
  −0.9 regret [−1.0, −0.8], 3.8 probes per stream on average.
* **BMRE fails where it was expected to fail:** `unidentifiable` 1% (it confidently says "regime change", 81/100
  committed H3; the right answer is "uncertain"), `hidden` 49% (SWM 98%, but SWM answers `latent_condition` to
  almost every interleaved conflict: 1018 of its 1900 final decisions), `hard_conj_exception` 2%.
* **Calibration:** BMRE is overconfident: mean stated probability of the diagnosed cause 0.92, accuracy 0.78,
  ECE 0.140 (no-prior 0.120, no-probe 0.160). Baselines state no probability.

## Main table

Cells: diagnosis accuracy % / false-noise attribution % (exception conditions only, else ·) / false-change % (conditions
whose conditional mechanism did not change, else ·) / mean regret (errors per 320-case stream). 100 streams per cell,
same streams for every arm. SWM = the real `consolidation.model.diagnose` through `revision/legacy.py`; BMRE =
bmre_full (probes + K = 80 meta-learned priors).

| condition | truth | SWM | BOCPD | rBOCPD | BMRE | BMRE-noprobe | BMRE-noprior |
|---|---|---|---|---|---|---|---|
| stable | H0 | 94 / · / 0 / 1.5 | 98 / · / 2 / 1.7 | 100 / · / 0 / 1.5 | 89 / · / 5 / 0.6 | 93 / · / 3 / 0.5 | 95 / · / 3 / 0.5 |
| misspecified | H1 | 0 / · / 7 / 27.4 | 0 / · / 70 / 23.0 | 0 / · / 69 / 21.7 | 89 / · / 15 / 3.7 | 90 / · / 12 / 5.8 | 85 / · / 14 / 5.0 |
| exception | H2 | 76 / 9 / 1 / 4.5 | 0 / 95 / 5 / 11.4 | 0 / 100 / 0 / 10.5 | 94 / 4 / 1 / 3.7 | 91 / 6 / 2 / 4.9 | 93 / 5 / 1 / 3.8 |
| abrupt | H3 | 24 / · / · / 32.4 | 98 / · / · / 12.4 | 96 / · / · / 12.8 | 91 / · / · / 6.5 | 87 / · / · / 7.5 | 94 / · / · / 6.6 |
| gradual | H3 | 17 / · / · / 33.1 | 99 / · / · / 18.3 | 99 / · / · / 17.2 | 100 / · / · / 8.4 | 98 / · / · / 10.2 | 100 / · / · / 8.8 |
| recurring | H3 | 18 / · / · / 25.3 | 96 / · / · / 21.7 | 90 / · / · / 22.6 | 89 / · / · / 10.7 | 87 / · / · / 12.3 | 92 / · / · / 10.8 |
| noise | H4 | 10 / · / 5 / 2.6 | 0 / · / 98 / 25.1 | 0 / · / 98 / 18.4 | 94 / · / 14 / 0.8 | 95 / · / 18 / 1.5 | 97 / · / 9 / 0.7 |
| source_noise | H4 | 38 / · / 4 / 4.0 | 0 / · / 91 / 12.0 | 0 / · / 87 / 9.5 | 93 / · / 12 / 0.9 | 95 / · / 9 / 1.0 | 94 / · / 7 / 0.9 |
| input_shift | H6 | 0 / · / 3 / 5.9 | 0 / · / 80 / 4.2 | 0 / · / 91 / 4.0 | 69 / · / 14 / 1.6 | 66 / · / 14 / 1.6 | 85 / · / 9 / 1.5 |
| hidden | H5 | 98 / · / 1 / 41.7 | 0 / · / 51 / 41.2 | 0 / · / 47 / 42.3 | 49 / · / 83 / 31.9 | 52 / · / 75 / 34.0 | 58 / · / 76 / 31.9 |
| exception_noise | H2+H4 | 74 / 2 / 5 / 6.6 | 0 / 22 / 78 / 19.0 | 0 / 17 / 83 / 19.8 | 90 / 25 / 8 / 3.8 | 68 / 36 / 6 / 5.7 | 92 / 23 / 4 / 3.7 |
| unidentifiable | uncertain | 0 / · / · / 35.8 | 0 / · / · / 12.8 | 0 / · / · / 12.3 | 1 / · / · / 11.2 | 1 / · / · / 11.2 | 3 / · / · / 12.8 |
| hard_conj_exception | H2 | 0 / 35 / 0 / 11.2 | 0 / 95 / 5 / 12.4 | 0 / 98 / 2 / 11.4 | 2 / 74 / 6 / 10.6 | 1 / 81 / 5 / 10.7 | 5 / 72 / 1 / 10.8 |
| hard_context_noise | H4 | 53 / · / 4 / 1.7 | 0 / · / 79 / 10.0 | 0 / · / 67 / 5.5 | 75 / · / 14 / 1.0 | 75 / · / 15 / 1.4 | 70 / · / 10 / 1.1 |
| hard_slow_drift | H3 | 3 / · / · / 7.9 | 31 / · / · / 7.5 | 4 / · / · / 7.7 | 76 / · / · / 3.8 | 67 / · / · / 4.6 | 65 / · / · / 4.2 |
| cat_stable | H0 | 96 / · / 0 / 0.2 | 99 / · / 1 / 0.9 | 100 / · / 0 / 0.0 | 98 / · / 0 / 0.0 | 98 / · / 0 / 0.0 | 98 / · / 0 / 0.0 |
| cat_exception | H2 | 90 / 4 / 1 / 2.0 | 0 / 96 / 4 / 10.6 | 0 / 100 / 0 / 9.3 | 97 / 3 / 0 / 2.1 | 94 / 4 / 0 / 3.6 | 98 / 2 / 0 / 2.2 |
| cat_change | H3 | 37 / · / · / 51.9 | 100 / · / · / 16.0 | 100 / · / · / 14.2 | 85 / · / · / 7.5 | 79 / · / · / 8.6 | 90 / · / · / 7.7 |
| cat_noise | H4 | 21 / · / 8 / 4.3 | 0 / · / 100 / 43.3 | 0 / · / 98 / 27.4 | 96 / · / 3 / 0.1 | 97 / · / 5 / 0.5 | 98 / · / 1 / 0.1 |

By family (diagnosis accuracy): main family (12 conditions) BMRE 79% / SWM 37% / BOCPD 33%; hard family BMRE 51% /
SWM 19% / BOCPD 10% / rBOCPD 1%; categorical family BMRE 94% / SWM 61% / BOCPD 50%.

Notes on reading the baselines. BOCPD has only "change / no change", so it can only be right on H0 and H3
conditions (it is very good at detecting abrupt / gradual / recurring / categorical changes: 96–100%). SWM's
`unreliable_observation` gets the benefit of the doubt (counted correct for H0 and H4 truths). SWM's
`latent_condition` is its answer whenever violations and holds interleave without an observable condition — which is
what a *local* regime change looks like to its episode-level purity tests — hence 98% on `hidden` together with 17–37%
on the change conditions.

## Pooled metrics (95% bootstrap CI over the 1,900 streams)

| arm | diag. acc | action acc | final diag. | false noise | false change | detected | delay | component | retention | adapt. cost | regret | probes | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SWM | 39.4 [37.3,41.8] | 39.6 [37.5,41.9] | 33.9 [31.8,36.2] | 12.5 [9.2,16.0] | 3.0 [2.1,4.1] | 20.6 [17.2,24.4] | 42.2 [34.9,50.4] | 32.0 [29.9,34.2] | 94.3 [93.5,94.9] | 116.8 [109.5,124.1] | 15.8 [14.9,16.7] | 0 | - |
| BOCPD | 32.7 [30.6,34.7] | 35.4 [33.3,37.5] | 32.7 [30.6,34.7] | 77.0 [72.8,81.0] | 51.1 [48.4,53.9] | 84.6 [81.6,87.8] | 52.3 [47.3,58.3] | 29.6 [27.5,31.6] | 88.0 [87.1,88.9] | 154.4 [145.3,163.2] | 16.0 [15.1,16.9] | 0 | - |
| rBOCPD | 31.0 [28.9,33.0] | 34.1 [32.0,36.1] | 31.0 [28.9,33.0] | 78.8 [74.5,82.8] | 49.4 [46.6,52.2] | 77.8 [74.2,81.6] | 56.2 [52.0,60.4] | 31.6 [29.5,33.7] | 87.5 [86.6,88.5] | 154.2 [145.3,163.2] | 14.1 [13.3,15.0] | 0 | - |
| BMRE | 77.7 [75.9,79.6] | 78.0 [76.2,80.0] | 73.6 [71.7,75.5] | 26.5 [22.0,31.0] | 13.5 [11.5,15.4] | 95.4 [93.6,97.2] | 55.0 [49.6,60.1] | 72.5 [70.5,74.5] | 98.8 [98.6,98.9] | 75.5 [68.8,81.9] | 5.7 [5.4,6.1] | 3.8 | 0.140 |
| BMRE-noprobe | 75.5 [73.5,77.4] | 75.8 [74.0,77.7] | 72.4 [70.4,74.4] | 31.8 [27.3,36.5] | 12.6 [10.9,14.5] | 93.0 [90.8,95.2] | 61.8 [55.8,67.2] | 72.5 [70.4,74.5] | 98.9 [98.8,99.0] | 93.7 [86.4,100.9] | 6.6 [6.2,7.0] | 0 | 0.160 |
| BMRE-noprior | 79.6 [77.7,81.4] | 79.7 [77.9,81.5] | 75.4 [73.5,77.3] | 25.5 [21.2,29.8] | 10.4 [8.8,12.0] | 92.6 [90.4,95.0] | 55.1 [49.4,60.8] | 72.8 [70.8,74.8] | 98.7 [98.5,98.9] | 76.7 [69.9,83.3] | 5.9 [5.6,6.4] | 3.1 | 0.120 |

Delay is the mean over detected changes (cases after onset); "detected" is the detection rate on the five change
conditions. Per-condition tables with CIs for every metric: [tables.md](tables.md) (generated by
`experiments/swm3/revision/make_tables.py`).

### Pre-registered decision criteria (BMRE full minus baseline, paired by stream)

| vs | diag. accuracy (must be > 0) | false noise, exception conditions (must be < 0) | regret (upper CI <= +1) | verdict |
|---|---|---|---|---|
| SWM `diagnose()` | +38.3 pp [35.7, 40.8] | **+14.0 pp [9.3, 18.3]** | −10.0 [−10.9, −9.3] | **not declared better** (criterion 2 fails) |
| BOCPD raw | +45.1 pp [42.7, 47.6] | −50.5 pp [−56.8, −44.3] | −10.2 [−11.2, −9.4] | better |
| robust BOCPD | +46.7 pp [44.4, 49.2] | −52.3 pp [−58.3, −45.8] | −8.4 [−9.1, −7.7] | better |

## Secondary metrics (per condition in tables.md)

* **Detection** of real changes: BMRE 95.4% detected vs BOCPD 84.6%, robust BOCPD 77.8%, SWM 20.6%. Mean delay of
  detected changes: abrupt BMRE 21.7 cases vs BOCPD 32.2 / rBOCPD 45.8 / SWM 24.6; gradual 57.4 vs 86.8 / 102.2 /
  91.7; cat_change 20.3 vs 16.5 (BOCPD faster). Pooled mean delay is higher for BMRE (55.0) only because it detects the
  slow drifts the others miss (`hard_slow_drift`: 77% detected, ~184 cases late).
* **Correct-component update** 72.5% vs 30–32% for the baselines, but BMRE is worse than the BOCPD arms on the new
  threshold after `gradual` (21% vs 48–68%: it commits early in the drift with an intermediate threshold) and `abrupt`
  (73% vs 85–91%). For `recurring`, 74% of BMRE streams detect the change with the right new threshold AND come
  back to the original rule after the return (re-activation of v0, or a new version within 75 of it; BOCPD arms
  58–76% via refits). Corruption scope (right source for `source_noise`, "all" for `noise`): 83% / 88%.
* **Retention**: 98.8% vs 94.3% (SWM) and ~88% (BOCPD). Largely **by construction**: BMRE answers old-regime
  queries with the registry version valid then; the baselines only have their current rule.
* **Adaptation cost** (cases + probes to reach 95% test accuracy, 90% inside an exception): BMRE 75.5 vs 116.8 (SWM)
  and ~154 (BOCPD). On `exception` / `cat_exception` SWM adapts *faster* (101 / 57 vs 114 / 76): it acts at the first
  consolidation pass with two flagged violations, BMRE waits for held-out / prospective evidence. The adaptation
  metric is degenerate on `misspecified` (≈2 for all arms: the rule is still accurate when the stream starts; it
  should have been measured from the decorrelation time — not changed after pre-registration).
* **Calibration** of BMRE by stated probability: [0.5, 0.75) n = 38, accuracy 26%; [0.75, 0.9) n = 575, 73%;
  [0.9, 0.97) n = 606, 80%; [0.97, 1] n = 666, 84%. Monotone but overconfident throughout.
* `exception_noise`: both causes committed in 69% of BMRE streams (no-probe 46%; SWM 0% — it has no corruption label).

## Meta-learning ("learning to diagnose")

3 replicate curricula of up to 80 training streams (training family: stable, misspecified, exception, abrupt,
gradual, noise, source_noise, input_shift, hidden, exception_noise); priors updated after each stream by unsupervised
empirical Bayes (cause prior from the engine's own cause posterior, change rate, baseline / elevated corruption rate,
exception support, change magnitude). Test streams are identical for every K and replicate.

| K training streams | (i) same family: diag. acc | adapt. cost | regret | ECE | (ii) held-out family: diag. acc | adapt. cost | regret | ECE |
|---|---|---|---|---|---|---|---|---|
| 0 | 85.8 [81.9,89.4] | 59.0 [47.3,71.0] | 6.1 [5.2,7.1] | 0.065 | 95.0 [92.1,97.5] | 68.9 [58.0,80.2] | 4.7 [4.0,5.4] | 0.091 |
| 5 | 86.1 [82.2,89.7] | 56.3 [45.2,68.6] | 6.1 [5.2,7.1] | 0.077 | 93.8 [90.4,96.7] | 70.0 [57.9,81.6] | 4.5 [3.8,5.1] | 0.065 |
| 20 | 84.4 [80.6,88.3] | 58.8 [46.6,71.3] | 6.2 [5.2,7.2] | 0.086 | 92.1 [88.3,95.4] | 70.2 [57.1,82.4] | 4.3 [3.7,5.0] | 0.034 |
| 80 | 85.0 [81.1,88.6] | 57.8 [46.1,70.9] | 6.0 [5.0,7.1] | 0.086 | 92.1 [88.3,95.4] | 72.0 [59.2,85.0] | 4.3 [3.7,5.0] | 0.032 |

n = 360 test runs per K on (i) (10 conditions x 12 streams x 3 replicates), 240 on (ii) (recurring + 4 categorical
conditions x 16 x 3). Paired K = 80 minus K = 0: (i) accuracy −0.8 pp [−3.3, +1.7], adaptation −1.2 [−4.4, +2.2],
regret −0.05 [−0.26, +0.17], false change +3.1 pp [−0.4, +6.6]; (ii) accuracy **−2.9 pp [−5.4, −0.8]**, adaptation
+3.1 [−0.3, +7.2], regret −0.38 [−0.61, −0.16]. Per-condition accuracy on (ii) by K: cat_change 81 / 79 / 71 / 69,
cat_exception 94 / 94 / 92 / 94, recurring 100 / 98 / 98 / 98, cat_noise and cat_stable ~100.

Verdict against the pre-registered criterion: **meta-learning is not useful** here (no gain on (i); negative transfer
on (ii) in accuracy; small regret gain on (ii); calibration improves on (ii), worsens on (i)). What the priors
learned (replicate 0, K = 0 -> 80): cause prior H0 0.30 -> 0.11, H3 0.14 -> 0.27, H4 0.12 -> 0.21, H1 0.08 -> 0.16,
unknown 0.08 -> 0.01, H5 0.06 -> 0.06; typical change magnitude 0.25 -> 0.14 of the range; baseline corruption Beta(1, 49)
-> Beta(4.1, 195.9); elevated Beta(1, 3) -> Beta(7.2, 12.8). Unsupervised empirical Bayes feeds the engine's own
diagnoses back as soft counts, so its biases are reinforced (e.g. `unknown` collapses to 1%; more change-prone
priors explain the higher false-change rate and the `cat_change` loss, where early H4 attributions grow with a larger
H4 prior). A supervised curriculum (ground truth revealed after each training stream) was not tried.

## Negative results and failure analysis

1. **Unidentifiable streams** (region w appears only from t0 and carries the new threshold): BMRE commits "regime
   change" in 81/100 and "exception" in 7/100; "uncertain" once. The description-length prior breaks the tie with
   confidence instead of leaving it open: the change-point and context-predicate codes differ by a few nats, and
   nothing in the engine detects that the decision is prior-dominated. No arm says "uncertain".
2. **Hidden variable** 49%: BMRE commits a regime change at the first long spell (48/100) before switching back
   reveals a latent state; segments restart at every committed change, so the evidence of repeated flips is lost.
   Development tried more persistent spells and a two-rule latent proposer; it is still the weakest main condition.
3. **Hard family** (designed against BMRE): conjunction-keyed exception 2% (70/100 "unchanged", 14/100 `unknown`);
   context-keyed corruption 75% (H4 found, but scoped to all sources (69 commits) or to an arbitrary single source
   (19): the grammar has no context scope for eta, so the "component" can never be right — the component metric for
   this condition only checks that H4 was committed); slow drift 76% (best of all arms).
4. **False changes**: 13.5% vs SWM's 3.0%. SWM rarely commits environment_changed at all (and so detects only 21% of
   real changes); BMRE's false changes come mostly from `hidden`.
5. **Exception speed**: SWM adapts faster to flag exceptions (it accepts a condition on two violating episodes).
6. **Gradual changes**: the committed new threshold is usually an intermediate one (component 21%).
7. **Meta-learning**: no benefit, negative transfer to categorical changes (above).
8. **Overconfidence**: ECE 0.14.

## Limitations and threats to validity

* **Same author for generator and method.** The generator's causes coincide with BMRE's hypothesis families (threshold
  and categorical rules, single-predicate exceptions, global / per-source corruption, input shift); the main family
  therefore favours BMRE. The hard family and `unidentifiable` are the only counterweight and BMRE loses on two of
  four of them.
* **Development on the same generator.** The engine was debugged on development seeds 0–11 of the same conditions
  (the changes are listed in PREREG.md); the main seeds were not used before the run, but the design is fitted to this
  generator family.
* **Baseline representation.** The SWM adapter holds a threshold rule as two branch claims and offers binned numeric
  features (SWM conditions on categorical values). Other faithful representations exist (e.g. one claim on a
  "rule agrees" outcome, or no binned features) and would change SWM's numbers; with the two-branch representation
  SWM does find flag exceptions once two flagged violations exist. SWM is checked every 20 cases. BOCPD baselines use
  a single hazard (1/250) and alarm rule, not tuned per condition.
* **Diagnosis protocol.** "Diagnosis = first committed revision" penalises an engine that commits early and corrects
  itself later; the final-diagnosis column is reported for that reason (BMRE 73.6%).
* **Regret advantage is partly calibration**, not diagnosis: the BMRE incumbent learns its threshold offset and
  boundary width online (parameter learning inside H0), while SWM and BOCPD keep their rule fixed until they revise.
* **Retention advantage is by construction** (versioned registry vs a single current rule).
* **Scale and realism**: binary outcomes only (categorical outcomes are not exercised), 2 numeric + 3 categorical
  features, 400-case streams, probes answered truthfully at the current time by an audit channel.
* **Cost**: pure Python; BMRE ~0.9 s per stream per arm (1,709 CPU-s for 1,900 streams) vs 0.15 s for the SWM adapter.
* **No LLM arm** (optional (g) skipped; $0 spent).

## Reproduction

From `/home/user/agentrs/swm` (no API key needed, no network, 4 cores, ~37 min in total):

```
PYTHONPATH=src /home/user/carc/venv/bin/python -m pytest -q tests/swm2/revision      # 30 tests, ~1 s
bash experiments/swm3/revision/run_all.sh                                             # tests + meta + main + tables
# or step by step:
PYTHONPATH=src python3 experiments/swm3/revision/run_meta.py --reps 3 --test-same 12 --test-held 16 --out results/swm3/revision/meta
PYTHONPATH=src python3 experiments/swm3/revision/run_bench.py --streams 100 --seed0 100000 \
    --priors results/swm3/revision/meta_priors_k80.json --out results/swm3/revision/main
python3 experiments/swm3/revision/make_tables.py > results/swm3/revision/tables.md
```

Runs are deterministic given the seeds (all randomness is `random.Random` seeded from condition and seed). Measured
wall time: meta 683 s, main 1,494 s. The scripts write `*_records.jsonl`; `run_all.sh` gzips them at the end.

## Files

* `main_summary.json` — per arm x condition metrics with bootstrap CIs, pooled metrics, paired differences, ECE.
* `main_records.jsonl.gz` — one record per arm x stream (11,400), including the commits each arm made.
* `meta_summary.json`, `meta_records.jsonl.gz` — experience-scaling curve, learned priors per K and replicate,
  curricula.
* `meta_priors_k80.json` — the K = 80 priors (replicate 0) used by bmre_full / bmre_noprobe.
* `tables.md`, `main_tables.md` — generated tables; `main_log.txt`, `meta_log.txt` — run logs.
