# Adversarial review of the CGW crossover design (2026-12-17, free; no model calls, no git)

Audited: the **current** `worlds.py` (3-primitive compositions, `design(0, depth=3)`, after the difficulty gate) and
`run_cgw.py`. Proxy for "what the learner could have stored": each training family's TRUE function. Instances are the
driver's exact ones (test rep r: test pair seed 11000+r, demos 20000+(1000+r)*100+k). Code:
`experiments/swm3/cgw/review/audit.py` (checks A-E), `review/design_v2.py` (the fix), and
`review/run_cgw_use_design_v2.patch` (wiring the fix in; `git apply --check` passes). Outputs in this folder:
`audit_v1_seed0.{txt,json}`, `identifiability_v1_seed0.json`, `design_v2_seed0.txt`, `audit_v2_seed0.{txt,json}`.

## Verdict
Do not run the main contrast on the current design. **4 of 12 S1 test families are functional copies of training
functions** that exact transfer (`_try_transfer`) and related-program retrieval hand to the matched arm only. That can
produce "matched > unmatched" (P1) with no compositional transfer at all, and it breaks P2's premise that exact
transfer cannot fire. `design_v2.design_checked` closes this: same construction and seed string, plus admissibility
filters. Re-audited, it shows zero exact transfers, zero duplicates and effective depth 3 everywhere. Seeds 0, 1 and 2
all produce a full design. **If the streams were already run on the old design, they have to be re-run**, because the
training families change.

## Findings (current design, seed 0)

| # | problem | evidence | bias | fix |
|---|---|---|---|---|
| 1 | **A test family IS a training function** | S1-c10 (upscale3→crop→rays L) and S1-c17 (upscale3→rays L→crop) ≡ S1-t2 (crop→rot2→upscale3): 100% of instances, all 8 demos, both reps. All three are "crop the largest block, upscale x3". S1-p18 (param of t0) ≡ **S1-t7** (mirror h→crop→rays up): 100%, both reps, so the transfer comes from a *different* training family. S1-c14 ≡ crop_largest alone: t7 reproduces it on rep 0 (55% of instances) | **toward P1** (E1 solves 3-4 S1 families by recognition; the identical program also tops `related()`). **Against P2** (2-3 of the 4 are "comp") | F2: a test family must agree with no training family on >5% of its instances, and no training function may fit its driver 2-demo suite |
| 2 | **Degenerate compositions** (effective depth < 3: a shorter subsequence of the steps matches ≥95% of instances) | depth 2: S1-t1,t2,t5,t7,c10,c16,c17,p18,p19 and S2-t1,t2,c13,p20; depth 1: S1-c14. Causes: crop_largest of a solid one-colour rectangle gives a uniform block, so a later rotate(2), gravity or extend_rays does nothing. Upscale leaves no single cells, so a later extend_rays does nothing. swap before recolor_by_size, and recolor's `b` after keep_largest, are invisible. keep_largest deletes a fill | labels wrong ("comp"/"param" are really known 2-step or 1-step rules); families easier than nominal; feeds #1 | F1: every step must change the output on ≥65% of instances (`MAX_NOOP=0.35`; 0.25 leaves only 4 S2 comps) |
| 3 | **Generator bug (S2)** | `make_input` gives the FIRST rectangle both the required colour (`must[0]`) and the hollow shape. So a `remove_color` of that colour deletes the only guaranteed enclosure, and fill_enclosed is a no-op on 80-90% of instances (e.g. S2-c12, S2-t0). Required colours beyond `n_rect` (2-4 rectangles) are never placed, so remove/swap are no-ops (e.g. old c14) | same as #2 | F1 rejects the affected families. Optional generator fix: put the hollow rectangle in a palette colour and set `n_rect >= len(must)+1` |
| 4 | **Identifiability traps** | a step is visible on the test input but on neither of the first 2 demos: S1-c13 r1, S2-c13 r1, S2-p21 r1, S2-p18 r0 (still hidden after 3 demos) | neutral across arms. Where matched memory supplies the hidden step, that is *legitimate* relevance | F1 makes these rare. Report them |
| 5 | **Harmful exact transfers** | S2-c14 r0 ← S2-t9 and S2-p21 r1 ← S2-t3 fit the 2 demos but give a wrong test output | slightly **against P1** on charge (an extra purchase); ~0 on per-call P(correct) | F2 removes them |
| 6 | **Retrieval asymmetry: the arms do not hold "the same amount of memory" in the prompt** | `related()` needs feature similarity ≥0.5. All S2 primitives keep the grid shape; S1 primitives mostly change it. Related programs shown per first message, matched vs unmatched: S1 tests 2.00 vs **0.04**, S2 tests 2.00 vs 1.08 (v2 design: 2.00 vs 0.79, 2.00 vs 0.50). Within the matched arm, "shares ≥1 primitive" is 48/48, which is uninformative because two random triples of 6 primitives share one with p = 0.95. The param parent is retrieved 6/8 (S1) and 6/8 (S2) | For S1, matched vs unmatched is close to "relevant programs vs none": the unmatched arm avoids most of the irrelevant-context cost (L6; MISMATCH -5.3), which biases **against P1** relative to an equal-length irrelevant control. P3 (kappa) for S1 then measures only the concepts/helpers channel | No design fix; it is the learner's mechanism. **Log, per first message, the prompt tokens and number of related programs shown**, and report P1 per set with that count as a covariate. State in the result that the arms are equal in stored memory, not in shown memory |
| 7 | **Set asymmetry** | S1 outputs are never the input's shape (mean 147 cells for comp, 292 for param, up to 30x30); S2 outputs keep the shape (~60 cells, 31% of cells changed). The depth-2 pilot was at ceiling | If one set sits at ceiling or floor in both arms, the pooled contrast rests on the other set. A main effect of stream quality (L1 vs L2: solved count, helpers, concepts) then does not cancel and can look like relevance | Pre-register P1 as the state x set **interaction and per set** (supported only if both sets have the same sign, or by the interaction). Record both final stores' sizes (skills ok, helpers, concepts, knowledge tokens) as a parity check |
| 8 | **Leakage through ids** (asked in (d)) | **None found.** Test ids `S{1,2}-{c,p}NN` never equal training ids `S{1,2}-tNN`, so no state has demos/negs/ens/skills/status/esc for a test id. The task id is used only as a store key, in the same-name exclusion of `related`/`_try_transfer`, and in logs; it is never rendered in a prompt (`render_knowledge` shows the helper signature and doc, not `origin`). State is restored and hash-checked per instance. Instance seeds are keyed by family id, so every arm sees identical grids, which is good (common random numbers) | none | none |
| 9 | **Driver seeds vs `well_posed`** | `well_posed` checks seeds 0-11, but the driver draws 10000+, 20000+, 11000+ and 120000+. All exist for the current design (checked), but a filtered variant at `MAX_NOOP=0.4` crashed on a check seed | a crash mid-run | F0 in `design_v2`: every seed the driver will draw must give a valid instance |

The retired 2-primitive design had the same classes of problem: S2-t9 ≡ S2-t3 (swap/remove invisible); S1-c17 ≡ upscale
alone; S1-p21 equals its parent on 35% of instances; S2-c12, c15 and c17 were near-duplicates of keep_largest.

## The fix: `review/design_v2.py`
`design_checked(seed)` is a drop-in for `worlds.design(seed)`. It uses the same rng seed string, the same candidate
order and the same parameter draws until the first newly rejected candidate. It adds:
* F0: every driver seed is valid.
* F1: every step is visible on ≥65% of instances.
* F2: a test family is not reproduced by any training family (agreement ≤5%, and no fit to the driver's 2-demo suite).
* F3: no duplicates among training families or among test families, checked in both directions.
* F4: a param family never equals its parent.
* A cross-set assertion: no unmatched training function reproduces a test family.

Re-audit of seed 0 (`audit_v2_seed0.txt`):
* A, exact transfer: none.
* B, overlap above 10%: none.
* D2, a 1- or 2-primitive hypothesis (any parameters, either set) that fits the 2 demos with a wrong test output: 1 of
  48 cases.
* Residual: 7 families have one step invisible on 30-37% of instances.
* Cost: the primitive mix shifts (S1 training is gravity/upscale-heavy, with crop_largest in 2 of 10), because
  crop_largest and extend_rays rarely compose visibly on these inputs.

Apply with `git apply experiments/swm3/cgw/review/run_cgw_use_design_v2.patch`. This needs a PREREG amendment before
any stream is run. The fix module takes about 10 s per `design_checked` call.

**Gate to add before the test runs (free):** after the streams, run every stored E1 and E2 program on every test
family's driver 2-demo suites and test inputs. The true-function proxy can miss a stored program that generalises
differently, for example one that hard-codes a rotation. Report any hit, and exclude or flag those families.

## The one change for power (at ~150 instances)
**Spend the instances on more families and a second design world, not on replicates.** Run R = 1, design seeds 0 and
1 (two independent crossover worlds, each with its own L1/L2 streams, about +1.5 USD): 48 test families x {E1, E2} =
96 instances, plus A on the same 48 = 144.

Why:
* The inference unit is the family (the bootstrap is over families). Each instance already contains 5-20 binary calls.
* R = 2 only averages within-family noise. The between-family spread of the effect dominates, and so does the
  idiosyncrasy of a single draw of which primitives co-occur in training: with one design seed, the world is n = 1.
* Doubling the families cuts the standard error by about 1/√2, and it makes "world" a replicated factor, so a positive
  P1 cannot come from one lucky design.

Free complement (pre-register before any data): take the primary per-call metric on **first-wave calls**. These are
paired by common random numbers: every arm sees the same 2 demos and the same test input, with 5 independent draws.
Report it per set; later waves use arm-dependent purchased examples.
