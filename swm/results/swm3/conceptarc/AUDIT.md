# Independent audit: ConceptARC VAL/FINAL confirmatory results (PREREG amendments 3–4)

Auditor's code: `/tmp/claude-0/s/454347990715/scratchpad/audit/code/` (recompute.py, compare.py, sensitivity.py,
rescore.py, leak_state.py, seal_scan.py, prompt_leak.py, reconstruct.py). Recomputed numbers:
`/tmp/claude-0/s/454347990715/scratchpad/audit/recomputed.json`. No model calls were made, and no project file was modified.
analyze_ca.py and analyze_val.py were not imported. analyze_ca.boot was read only so that its procedure could be re-implemented and checked.

## 1. Recomputation from records.jsonl (amendment 3 definitions)
Each records file has 32 unique tids. The group, half and role fields match `data.SPLIT`, and every key equals `data.key(tid)`.
Halves and groups were taken from `data.SPLIT`, not from the records. Accuracy is the per-input share, computed as a per-task mean
over 3 inputs, with repeats averaged per task. The CI is my numpy cluster bootstrap: 16 concept groups, 20k resamples, percentile.

| quantity | VAL recomputed | VAL claimed | FINAL recomputed | FINAL claimed |
|---|---|---|---|---|
| any3 fresh / B / C | .7708 / .8490 / .8438 | .7708 / .849 / .8438 | .8646 / .9062 / .9010 | same |
| top1 fresh / B / C | .7448 / .7969 / .8021 | same | .8385 / .8854 / .8802 | same |
| calls fresh / B / C | 3.656 / 3.344 / 3.281 | same | 2.906 / 2.563 / 2.625 | same |
| **B−fresh any3 (H1/H4)** | +.0781 [+.0312, +.1354] | +.0781 [+.0312, +.1302] | +.0417 [−.0260, +.1094] | +.0417 [−.026, +.1042] |
| **C−fresh any3 (H3/H5)** | +.0729 [+.0052, +.1510] | +.0729 [+.0052, +.151] | +.0365 [−.0469, +.1250] | +.0365 [−.0469, +.125] |
| **B−fresh usd (H2/H6)** | +.00133 [+.00000, +.0026] | +.0013 [+.0001, +.0026] | −.0001 [−.0022, +.0020] | −.0001 [−.0022, +.0021] |
| C−fresh usd | +.0013 [−.0006, +.0031] | same | +.0006 [−.0013, +.0023] | same |
| B−fresh calls | −.3125 [−.5625, −.0625] | same | −.3438 [−.9375, +.2812] | −.3438 [−.9688, +.2812] |
| C−fresh calls | −.375 [−.7812, −.0312] | same | −.2812 [−.7812, +.1875] | same |
| B−fresh top1 | +.0521 [−.0156, +.1302] | +.0521 [−.0156, +.125] | +.0469 [−.0156, +.1146] | +.0469 [−.0156, +.1094] |
| worse_B / better_B | identical lists | | identical lists | |

When analyze_ca.boot's procedure (python `random`, seed 0, 4000 draws, index cut) is re-implemented, it reproduces **every** CI in both
JSONs exactly, including tout, pcv, zero_call and the VAL experience curve. My independent bootstrap differs by at most 0.005 on
accuracy endpoints. **No numeric discrepancy and no change in any verdict.**

Robustness checks, not pre-registered:
- **VAL H1** holds across 3 seeds, a cluster t-interval (df 15: [+1.9, +13.8], p = .013) and a cluster sign-flip test (p = .016).
- **VAL H3:** t-interval [−0.8, +15.4], p = .074; sign-flip p = .089.
- **VAL H2:** the lower bound is +0.00000 to +0.00003 by seed; t-interval [−.00013, +.0028].
- **VAL calls:** for C the t-interval includes 0 and sign-flip p = .13; for B sign-flip p = .063.
- **B−C, not reported:** VAL +0.5 [−4.7, +5.2]; FINAL +0.5 [−7.3, +8.3].
- **Pooled VAL+FINAL, exploratory:** B−fresh +6.0 [+1.3, +11.5]; C−fresh +5.5 [−0.3, +11.7].

## 2. Independent re-scoring
I rescored **all 448** task-runs: 14 runs (val_* and fin_* confirmatory arms plus val_v3GA08/16) × 32 tasks. For each, I took `rec.preds`
from full.jsonl and compared it with the corpus test outputs (`data.load` with `CONCEPTARC_UNSEAL=final-run`).
- `any3` (any of the first 3 predictions), `top1`, calls and path match records.jsonl in 448/448.
- No duplicate predictions within the top 3.
- 1196 of 1344 inputs have only 1 prediction.
- Corpus note: 4 VAL and FINAL test pairs have output == input (FilledNotFilled10 ×2, InsideOutside4, SameDifferent1). This is a corpus
  property, shared by every arm.

## 3. Leakage and sealing
**(a) States.**
- GA s08bc, s16bc and s32bc, and GB s32bc, contain only EXP keys of their own half.
  - This holds for the bank (29 / 29), episodes (31 / 29), library origins and used_tasks, and every key-shaped token in the file.
  - No VAL, FINAL or DEV key, and no task id, appears. The only group-name strings are code like `Counter`.
- Bank keys are all within the first n tasks of `stream_order`, and bank demos equal `train[0]`.
- Canonical digests equal meta `state_sha256`.

**(b) Code: no test outputs reach the agent.**
- `run_ca.py` passes `pairs` (train) and test INPUTS to `acquire`. Truths go only to `score()`, after `acquire`, and `score` does not
  mutate `rec`.
- `learn`, `abstract` (`test_outs = rec["cands"][0]`, the agent's own predictions), `calibrate` (compares against the stored program's
  outputs), `make_bank.py` (verified, path=llm, `train[0]`) and the stream driver use demos, test inputs and the agent's own outputs only.
- `src/swm2/cl` does no file or corpus IO.
- Empirical check: each of the 1369 prompts in val_* and fin_* belongs to exactly one task. No test output of the task being solved
  appears in any prompt. There were 5 hits, all 1×1 or 1×4 grids that coincide with EXP demo outputs inside worked examples, so they are
  not leakage.

**(c) Sealing.**
- **Where FINAL tasks appear:** only in fin_* (32 tasks each) and off_* (in progress), and in their logs. I searched by tid, by opaque key
  and by grid content in every prompt of every calls.jsonl. No other run directory contains a FINAL task.
- **No hidden reruns:** ledger row counts equal calls.jsonl line counts for every val_* and fin_* run, so no deleted VAL or FINAL attempts
  exist.
- **Timeline:**
  - The session transcript shows amendment 4 appended at 05:20:54.7 UTC, in the same shell command that launched fin_*.
  - PREREG mtime was 05:20:55.40 until the FINAL-result append at 05:36:03.
  - fin_* directories were created at 05:20:55.7.
  - The first FINAL request was at 05:21:03 (ledger); the first completed FINAL call at 05:21:34 (calls.jsonl `t`).
- Likewise, amendment 3 was appended at 05:05:38.97, and the first VAL request was at 05:05:56.
- **Text checks:** every appended PREREG block in the transcript is verbatim in the current file. The only post-hoc edit to the original
  text is the group rename p3x_ca→p4ca, made before any p4ca call (first p4ca call 03:53:56).
- **Pre-split exposure:** in the authoring session, the only FINAL task names seen before amendment 4 were in a literature subagent
  (03:43–03:47) viewing published per-task tables. That was before the split existed (03:46). No corpus read of FINAL tasks.
- **Cannot establish:** there is no external or cryptographic commitment. All evidence is local and mutable (mtimes, transcript, ledger),
  and PREREG is uncommitted.

**Corpus duplicates, not label leakage, but relevant.**
- **MoveToBoundary10 (FINAL, GA)** has demonstrations byte-identical to **MoveToBoundary9 (EXP, GA)**. As a result:
  - v3GA32 reuses the stored episode: path `episode`, 0 calls, 0/3 correct in both repeats.
  - This is the whole FINAL B zero_call = .031, and one of the 4 `worse_B` tasks.
  - So this "unfamiliar" FINAL task is a duplicate of an experienced task.
  - Excluding it: H4 = +5.4 [−1.0, +11.8], still not supported.
- **Partial overlaps:**
  - SameDifferent2 (FINAL) and SameDifferent3 (EXP) share a demo input.
  - TopBottom3D3 (VAL) and TopBottom3D1 (DEV) share all 3 demo inputs, with different outputs.

## 4. Verdict logic
- `analyze_val.py` rules:
  - H1 supported iff the CI lower bound > 0.
  - H2 supported iff the CI upper bound < 0.
  - H3 declared iff the CI upper bound < 0.
- These match the PREREG.
- **VAL:** H1 supported (lower bound .0312); H2 not supported; H3 not declared.
- **FINAL:** H4 not supported (lower bound −.026); H6 not supported; H5 not declared.
- All verdicts are correct.
- Cosmetic: final_confirmatory.json labels its verdicts H1–H3 instead of H4–H6.

## 5. Code identity
- All 8 VAL runs have identical hashes, and all 6 FIN runs have identical hashes.
- VAL→FIN differences are agent.py (3f8600…→6f5ff5…) and run_ca.py (f7dfbc…→c271f8…).
- I reversed the two logged edits (05:20:04 `patch_online.py`, 05:20:29 `learn_batch`) on the current files. This reproduces the VAL
  hashes **byte-exactly**, so the diff is fully known:
  - agent.py: a new `learn_batch()` and a `_no_abstract` guard in `learn()`.
  - run_ca.py: role ALL / official order, `--batch` online batching, `pos` and `bank` record fields, and the seal check extended to ALL.
- None of this runs in frozen eval: `learn=False`, `learn()` is never called, and `acquire` is unchanged. **No behavioural difference.**
- Caveat: meta hashes are taken at the END of a run. I verified that no hashed file changed while VAL or FIN runs were live. The 05:06:11
  edit attempt aborted on an assertion before writing.
- `objrule.py` is not hashed, but it is unchanged since 04:19:55 and equals git HEAD.
- Fresh uses cfg `{}`. By code reading, the v3 cfg on an empty state gives the same prompt and no zero-call channel (base entries are of
  kind `objects`, with no stages or predicates, and the bank is empty). So fresh ≡ v3@n=0, and the cfg is not a confound.
- Minor: fin_fresh_r1 records count 94 calls, but calls.jsonl and the ledger show 93. One counted call never reached the API. This is
  immaterial.

## 6. VAL-result section: errors and overclaims
1. **"Familiar-concept" framing is not supported by the data.**
   - B−C = +0.5 [−4.7, +5.2] on VAL and +0.5 on FINAL. The gain is the same for unfamiliar groups.
   - The experience curve is flat: n = 8 already gives +8.3 at B.
   - Per-call verified rate at B *falls* with n: +.101 (n8), +.054 (n16), +.014 (n32). This contradicts amendment 2's prediction
     ("p rises with n at B, less at C"), and the outcome is not reported.
   - There is no format-matched control (an irrelevant or random bank) on VAL. So a generic worked-example or prompt effect cannot be
     separated from accumulated relevant experience.
   - H1 holds as a package-vs-memoryless contrast, not as evidence of concept-specific transfer.
2. **H3, "the effect is positive":** this was not a pre-registered test and it is fragile (see the robustness checks in section 1).
   Only "no negative transfer declared" is confirmatory.
3. **H2 is understated.** USD per task is higher with v3 (+16%) on VAL, so the north-star cost measure moved the wrong way. The
   "+0.0001" lower bound is itself Monte-Carlo-borderline.
4. **"Calls fall in both conditions"** reproduces, but it is a secondary, non-pre-registered claim and fragile under other inference
   methods. Fewer calls did not mean lower USD.
5. **Omitted pre-declared "also reported" measures:**
   - per-call verified rate (amendment 2's "primary measure added"): B +4.2 [−1.3, +11.0] and C +3.7 [−4.4, +11.8], both n.s.;
   - top-1: B +5.2 [−1.6, +12.5], n.s.;
   - tokens: n.s.;
   - paths.
   This is selective emphasis on the significant metrics.
6. **FINAL did not replicate H1:** +4.2 [−2.6, +10.4], and +5.4 [−1.0, +11.8] without the duplicate task. With a 16-cluster percentile
   bootstrap, conclusions that rest on bounds near 0 are not decisive.

## Overall verdict
- **Numbers:** fully reproduced, and scoring is correct.
- **Leakage:** no label leakage. States are own-half-EXP only.
- **Sealing:** FINAL sealing held as far as local evidence can show.
- **Code:** VAL and FINAL arms ran behaviourally identical code.
- **Pre-registered claims that hold as stated:**
  - H1 on VAL is supported, and robust;
  - H2 and H6 are not supported;
  - H3 and H5 show no negative transfer;
  - H4 is not supported.
- **Overclaimed or unsupported:**
  - "the effect is positive" for H3;
  - any reading of H1 as *familiar-concept* or experience-dependent transfer (B ≈ C, flat in n, not replicated on FINAL);
  - calls falling as a cost win, when USD rose;
  - omission of the non-significant pre-declared metrics and of amendment 2's failed prediction.
