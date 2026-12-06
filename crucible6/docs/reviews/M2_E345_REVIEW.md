# Crucible 6.0 — independent review of the E3 / E4 / E5 engineering evidence (workstream F, Track D)

Reviewer: workstream R. Date: 2026-12-06. Under review: the registered E3/E4/E5 procedure (criteria registered in
ACCEPTANCE_MANIFEST at `cfa00557b`, pinned to `docs/status/F.json` at `c6/f 6333b4763`, sha256 `ba09060f...1003`;
E5.8 added by the lead), run at clean `c2581a8f9`; evidence record `c6/f bbc486fc7 crucible6/evidence/E3E4E5.json`;
raw output `/workspace/crucible6-runs/acceptance/E3E4E5/20261206T055622Z-c2581a8f9/`. Method: checksums;
every criterion re-evaluated from the raw JSON by my own script, written from the criteria text rather than from F's
`evaluate_e345.py`; all 7 variants re-executed (2 drawn at random, refractory3 and threshold3, plus the other 5)
from a fresh sparse clone at `c2581a8f9`, instrumented to catch state edits; and a check of whether each control can fail.
CPUs 96-103 only. The clone was deleted afterwards. Scripts and outputs: `docs/reviews/m2_e345_evidence/`.

## Verdicts

| E-id | F | Review |
|---|---|---|
| E3 | PASS | **confirm with scope limits** |
| E4 | PASS | **confirm with scope limits** |
| E5 | PASS | **reject as recorded** (procedural: E5.5 is not met as registered, 0/7). The substance is confirmed; mark E5 PASSED with scope limits only after the lead records the E5.5 deviation (or re-registers E5.5) |

Scope that applies to all three: Track D (scripted controllers that read hidden params and the full state);
7 *designed* v2 worlds; one construction found by a privileged design search (scratch simulation on throwaway
copies); reference backend; horizon 64. This shows that the world **permits** construction, incorporation and
downstream effects. It is not evidence of learned invention, and not evidence that generated worlds afford such
machines (F's own sweep: 2/8 generated worlds under relaxed criteria, open issue F-2).

---------------------------------------------------------------------------------------------------------------------

## 1. Integrity
* `sha256sum -c SHA256SUMS`: all 9 files OK. Every `raw.files_sha256` in the record equals the raw file.
  `registered_F.json` hashes to the pinned `ba09060f...1003`, and so does `F.json` at `6333b4763`.
* Timeline: the criteria were registered at 05:53:01, the evidence commit `c2581a8f9` was made at 05:55:54 (clean,
  `src_dirty: false`), and the run went from 05:56:22 to 05:56:53. Between the pinned commit and the evidence commit,
  `crucible6/src` changed only in `evalx/` and `kernel/store.py`, neither of which the procedure uses.
  `artifacts/`, `ref/` and `gen/` are unchanged.
* Record criteria equal `verdicts.json`. F's evaluator reports no disagreement with the in-code checks.
* **Process caveat:** the same 7 deterministic designed worlds had already passed 7/7 in F's pilot at `1b61c8cab`
  before registration (F.json `pilot_results`). The evidence run is therefore a confirmation of a known outcome.
  Registering first gave no protection against criteria being tuned to these units, for example the effect-size
  threshold of 4 set against a known 12 vs 0. This is acceptable for an engineering capability demonstration, but it
  must not be described as a blind test.

## 2. Criteria recomputed from the raw output (`recompute.py` → `recompute_raw.json`)
16 of the 17 criteria hold in 7/7 variants, with values identical to the record: E3.1-E3.5, E4.1-E4.4, E5.1-E5.4,
E5.6-E5.8. Key numbers, identical in every variant except where noted:
* **Construction:** 569 ticks (577 in threshold3). Actions: ATTACH 20 (28 in threshold3), GRASP 38, RELEASE 38,
  MOVE 387, TURN 83, PUSH 3 of which 1 succeeded (two failures are designed controls), WAIT. Zero invariant failures.
* **E3.4, chamber alone under unbond:** target reactions 12 vs 6 (11 vs 6 in refractory3); O2 diverges at +2.
* **E4:** one merge (id 1 absorbs id 2) at tick 405 by agent 1. Composite parts {1, 2}. The simulator-source hashes
  before and after equal each other and the sha256 of those six files in the clean clone. Edge 1→2 is functional,
  so depth is 1.
* **E5, composite under unbond:** target reactions **12 vs 0**. O2 diverges at +8 and O1 at +46: the 6 harvested
  product units exist only in the factual branch. The idle control gives 0 reactions. Excise gives 12 vs 0.
  Inert-pile excise and inert-pile unbond show no divergence.

**E5.5 fails as registered in 7/7 variants.** The registered text is "loose-matter placebo (**equal-size**, unbond):
O1-O3 do not diverge". The composite footprint is 9 cells, but the placebo removed only **6** cells. `loose_matter_placebo`
silently returns fewer cells when there are not enough, and these worlds contain only 6 loose-matter cells at the
E5 checkpoint. An equal-size loose-matter placebo cannot be built here. Neither F's evaluator nor
the in-code check tests the size: they check only `footprint_cells > 0` and the divergence. Under the registry
rules this is a deviation the lead must record; it cannot be silently waived. Substantively it changes nothing,
because an unbond of loose matter is a no-op of any size (§4).

## 3. Re-execution from a fresh clone, instrumented (`rerun_instrumented.py` → `rerun_instrumented_out.json`)
For all 7 variants, including the two drawn at random, the full per-variant result is **identical** to the raw
`e345_evidence.json["full"][variant]` after dropping only the `wall_s` and `design_wall_s` fields.

Instrumentation, applied to every `TrackDWorld` (the construction world plus its factual, idle and checkpoint forks):
* **No state edits after setup.** Before every tick, the state handed to `ref.step` was bit-identical to the state
  the previous tick produced: 697 ticks per variant (705 in threshold3), 0 mismatches.
* **Plain-replay match.** Replaying the construction world's action log from its setup state with plain
  `crucible6.ref.step` reproduces its final state bit for bit (569 or 577 ticks).
* **Elementary actions only.** The action kinds used were WAIT, MOVE, TURN_L, TURN_R, GRASP, RELEASE, ATTACH, PUSH
  and ACTIVATE. Every action was a valid contract id, which `TrackDWorld.tick` refuses otherwise, and nothing else
  writes the evidenced state: the only state writes in `trackd/` are world setup (`worlds.py`) and the designer's
  throwaway scratch copies (`design._scratch`).
* **Setup.** The setup state holds only 5 supply piles (40 units each) on row 21, none on a layout site. It has no
  bonds, marks or excitation, uniform heat 64, and two agents with 4000 energy. The chamber, wire and pile are
  built from loose matter by actions.

## 4. Can the controls fail?

| control | can it fail here? | evidence |
|---|---|---|
| null removal (empty footprint; E3.4, E5.3, and reused for E5.8) | **no**: identity by construction, so it is only a determinism check | `removal(S0, ∅, mode)` equals `S0` bit for bit for unbond and excise. Reusing it for excise is therefore logically valid, as F notes |
| loose-matter placebo under unbond (E3.4, E5.5) | **no**: loose matter carries no bonds, so the removal is the identity, the same as the null | `removal(S0, F_loose, "unbond")` equals `S0` in 7/7 variants. The cells are also 12 cells from the composite and away from both agents (chosen farthest by design) |
| inert-pile placebo, unbond and excise (E5.4, E5.8) | **effectively no**: an inert material 2x2 pile at rows 14-15, outside every agent's open-loop action path; the bond energy goes to the probe sink, not into heat | no divergence in O1-O5 in either mode |
| idle control (E5.6) | yes | 0 reactions without activation vs 12 with: activation is necessary |
| wire-alone probe (reported) | no: 0 vs 0 reactions, since no chamber exists yet | not a specificity control |

So none of the registered placebos can fail: they are null-equivalent or causally isolated. The verdicts do not
rest on them. The specificity comes from the **unbond design itself** (the same matter stays in place; only the
bonds go, and the target output drops from 12 to 0 and the harvest from 6 to 0) and from the effect size. For
E3.4 the effect is smaller (12 vs 6) but real. **For E5/v2:** use a matched placebo *inside* the activity, such as
unbonding a bonded non-conducting structure adjacent to the wire or chamber, or a bond of the composite off the
conduction path; drop the loose-matter unbond placebo, which is a duplicate null; and size loose placebos by units
or make their size an explicit criterion.

Other limits:
* **The 7 variants are not 7 replications.** The designer found the same construction in all of them, and the
  outcome numbers are identical in 6 and nearly so in threshold3 (F-6). This is one design that is robust to these
  law tweaks. `permuted` only relabels species.
* **The functional test has blind spots.** Unbond can miss function carried by loose contact conductors
  (F-1, `contact_th1`, excluded from the pass rule), and the chamber-alone probe ran without excise (F notes).
  Under D6-19's definition, E3.4 should be re-run with excise.
* **"Without modifying simulator code" (E4.3)** is trivially true at a clean commit; the hash check over 6 files is
  a formality. The substantive content of E4 is that incorporation happened through the generic ATTACH action, with a
  tracker merge record (the tracker only observes) and a functional dependency edge of depth 1. Deeper composition
  (depth ≥ 2) is not shown.

## 5. What I could not check
* The v2 invariant functions (`ref.invariants` on v2 states). I relied on CD's tests; the E3.5/E5.7 numbers are
  those functions' outputs.
* Construction in generated worlds (not part of this evidence) and any learner behaviour.
