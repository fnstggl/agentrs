# Round 4 — independent adversarial review of the Round-3 designs (coordinator, session 2)

Designs: reviews/R3/SYN-VCEN/DESIGN.md (VCEN), reviews/R3/SYN-MECH/DESIGN.md (VMWM), reviews/R3/SYN-SIMPLE/DESIGN.md
(REX), reviews/R3/SYN-WILD/DESIGN.md. No reviewer authored any design or any Round-1 proposal. Each design gets two
reviewers with different lenses:

| reviewer | lens | designs |
|---|---|---|
| ADV-MATH | guarantees, proofs, scope of every claimed invariant; impossibility results | VCEN, VMWM |
| ADV-EMP | executable counterexamples: build the smallest stream/world that breaks each mechanism | REX, WILD |
| ADV-FAIR | pre-registration quality, matched budgets (§27), privileged information, baseline strength, evaluation leakage | VCEN, REX |
| ADV-CAM | implementability, compute/memory at CAM scale, CAM integration path (Part 5 §30, Part 6), failure modes in deployment-like conditions | VMWM, WILD |

For each design write reviews/R4/<REVIEWER>_on_<DESIGN>.md with:
1. Faithful restatement of the design's core claims and the predictions it stakes itself on.
2. Pre-registration audit: verify the frozen-prediction hash where one is given (sha256 of the named file); list
   predictions that are unfalsifiable, trivially satisfied, or changed after data; note every post-hoc amendment.
3. The strongest objections, each backed by a counterexample — executable where possible
   (reviews/R4/checks/<REVIEWER>_on_<DESIGN>_*.py, outputs saved; ≤ 20 CPU-min each, your CPU only, 1 thread).
4. Which guarantees survive, with exact scope (exact / bitwise-reproducible / tolerance / approximate; finite samples
   vs regions; oracle vs end-to-end).
5. The minimal decisive experiment (Round 5) that would separate this design from REX (the minimal design) and from
   MLP+replay at matched total memory, with a pre-registrable success/refutation criterion.
6. Verdict: proceed to Phase-5 prototype as is / proceed with named changes / do not proceed — and which rungs or
   components are worth implementing first.
KB entries (C-/Q-/D-<REVIEWER without hyphen>-n) in reviews/R4/<REVIEWER>_KB_ENTRIES.md. Keep reviews/R4/<REVIEWER>_PROGRESS.md.
Read also: reviews/R2/SUMMARY.md, the Round-2 reviews, reviews/repro/*, theory/ROUTING_IMPOSSIBILITY.md,
theory/FORGETTING_TAXONOMY.md, results/bench_calibration/CALIBRATION.md, results/EVALX-VALIDATION/RESULTS.md,
cam_rehab/B/RESULTS.md, reviews/R3/REQUESTS.md.
