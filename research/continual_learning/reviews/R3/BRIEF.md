# Round 3 — architectural synthesis brief (coordinator draft, session 2; launched after Round 2 lands)

Inputs every synthesis team must read: the six proposals (proposals/*), every Round-2 review (reviews/R2/*, incl.
THEORY-R2.md), theory/ROUTING_IMPOSSIBILITY.md, theory/FORGETTING_TAXONOMY.md, reproduction reports (reviews/repro/*),
E-A1b, lit/CONSOLIDATED_REVIEW.md, kb/*.md, DIRECTIVE Part 5 §12-§23 and §29, Part 6, audit/CAM_LIVE_AUDIT.md.

Competing designs (each by a different team; no team designs two; none of them reviews its own design in Round 4):
- SYN-VCEN — the operator's synthesis hypothesis (Part 5 §12): versioned feature registry + exact local evidence +
  versioned mechanism library + task-agnostic routing + protected residuals + consolidation + renewable capacity;
  the V0-V6 ladder made precise.
- SYN-MECH — mechanism-first world model: the unit of knowledge is a versioned local mechanism with learned
  (not given) parents and latent-cause routing; planning on the composed model; protection secondary.
- SYN-SIMPLE — the strongest deliberately minimal design the evidence supports (e.g. trained encoder + reservoir replay
  + versioned exact readout + periodic consolidation), built to beat the complex designs at matched memory and compute
  or to show where it cannot.
- SYN-WILD — a fundamentally different learning operator or representation grounded in Round 1-2 evidence (the team
  chooses; it must say why the other three are insufficient).

Each team writes reviews/R3/<TEAM>/DESIGN.md:
1. Architecture, state, learning operator, inference path; what is protected, what may change, what is versioned.
2. Every guarantee with its exact assumptions and scope (Part 5 §11 A-H; finite samples vs regions; float vs exact);
   which Round-2 counterexamples it survives and which it does not.
3. Persistent memory and active compute as functions of experiences, tasks, mechanisms (all state counted).
4. Routing: what the learner receives; behaviour under indistinguishable regimes (ROUTING_IMPOSSIBILITY.md).
5. Pre-registered predictions on E-B1…E-B12 (numbers or inequalities vs named baselines) and the refutation criterion
   for each; which Part 5 §29 levels it targets.
6. A minimal implementation plan on src/clr/evalx + src/clr/bench (components, order, tests, compute budget).
7. CAM integration path (Part 5 §30, Part 6).
Round 4: two adversarial reviewers per design, neither an author of any design; counterexamples required.

## Launch notes (coordinator, ~23:00 UTC)
- Start with reviews/R2/SUMMARY.md (digest), then the reviews themselves. R2-GEN's reviews (X1, H2) are being
  finalised: read them last and re-check them before you finalise your DESIGN.md.
- Also read: results/E-A1b/RESULTS.md, results/bench_calibration/CALIBRATION.md (dev-seed calibration of E-B1…E-B12
  with RF ridge and MLP+replay — several findings constrain designs: E-B1 late low-energy directions lost by ridge,
  E-B7 capacity interference, E-B9 negative transfer of cumulative ridge, E-B12 replay ≥ dense-statistics ridge),
  reviews/repro/*, lit/CONSOLIDATED_REVIEW.md, and the in-progress workstreams' PROGRESS.md files
  (src/clr/components — RES-G, src/clr/routing — RES-F, src/clr/mech — RES-E, cam_rehab/A and B).
- Feasibility checks are allowed (≤ 30 CPU-min each, your CPU only, scripts in reviews/R3/<TEAM>/checks/ with outputs);
  pre-registered predictions must be written BEFORE any such check touches the benchmark families they are about.
- Write only in reviews/R3/<TEAM>/. Keep reviews/R3/<TEAM>/PROGRESS.md current. KB entries in reviews/R3/<TEAM>/KB_ENTRIES.md
  (ids C-/Q-/D-<TEAM without hyphen>-n).
