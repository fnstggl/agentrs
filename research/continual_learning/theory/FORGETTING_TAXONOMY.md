# A formal taxonomy of forgetting phenomena (THEORY-R2, session 2)

Answers DIRECTIVE Part 5 §5.1 ("Distinguish optimisation-induced forgetting, capacity-induced interference, representation
drift, routing-induced forgetting, statistical revision, genuine environmental change, retrieval failure, irreversible
destruction") and connects each phenomenon to the metric families A–H of Part 5 §11 and `src/clr/evalx/PROTOCOL.md` §5.
Builds on FORGETTING_THEORY (FT) Def 0.1 and Prop 1.4, RETENTION_GUARANTEES (RG) Thm 1–4, ICL_EXTENSIONS (ICL) Q7.3/Q9,
and ROUTING_IMPOSSIBILITY (RI). Definitions and the decomposition identity are [THM-ours] (elementary); the
classification of existing lab results in §5 cites their artifacts.

---------------------------------------------------------------------------------------------------------------------

## 1. Objects

* **Capabilities.** The evaluator holds capabilities i (PROTOCOL §3 `Capability`) with a learning time t_i, a scoring rule
  s_i, a *time-indexed ground truth* D_i^{(t)} (input law and conditional target law of i's original applicable context
  at time t) and a validity end v_i (`valid_until`; v_i = ∞ if the truth never changes). Higher scores are better.
* **Learner.** S_t is the entire persistent state (FT §0); f_t = Φ(S_t) is the *end-to-end* deployed function, including
  routing, aggregation and preprocessing, evaluated without privileged inputs (RI §6.1).
* **Performance.** R[t, i] = E_{(x,y)∼D_i^{(t_i)}} s_i(f_t(x), y) on fresh sealed samples (Part 5 §11 C), and the current-
  truth version R_cur[t, i] with D_i^{(t)}. Forgetting F_i(t) = max(0, max_{k∈[t_i,t]} R[k, i] − R[t, i]).
* **Counterfactual references** (evaluator-side; each is a learner or evaluation the evaluator can construct):
  - R^or[t, i]: the same state S_t with *oracle selection* (the evaluator supplies the regime/module), all module states unchanged;
  - R^J_c[t, i]: the *joint* learner of the same architecture and capacity c trained on the same multiset of data up to t
    (order-free; exact for analytic learners, RG Thm 3(a); multi-seed full-replay training otherwise);
  - R^J_{c+}[t, i]: the same with larger capacity c+ > c (a capacity sweep);
  - R^B[t, i]: the Bayes/joint reference under the declared world model (FT Def 0.1(e)), with unlimited capacity;
  - R^{z}[t, i]: current heads and routing evaluated on the frozen representation (trunk) of time t_i (FT Prop 1.4);
  - R^rec_β[t, i]: the best performance reachable from the retained authorized state S_t by a declared recovery procedure
    within budget β (re-solve from retained statistics, re-materialise a view, reinstate a context by a cue, re-route,
    ≤ β new samples or update steps); "authorized" excludes evaluator snapshots and checkpoints the learner is not
    allowed to read (Part 5 §11 E).

## 2. Definitions

Fix a capability i, a time t > t_i, a tolerance ε ≥ 0 and a budget β.

**2.0 Validity gate.** If v_i < t (the truth of i's context changed), the phenomena below are evaluated against D_i^{(t_i)}
only on *recurrences* of the old regime (§2.6); otherwise against the unchanged truth.

**2.1 Optimisation-induced forgetting.** F^opt_i(t) = max(0, R^J_c[t, i] − R^or[t, i]): the loss of a learner relative to
joint training of *the same* architecture and capacity on *the same* data, with selection held at oracle so that routing is
not counted twice. Signature: depends on presentation order and optimiser state (FT §1.1, §1.3, §6); identically zero for
commutative evidence learners (X1 G1, X2 A.1 static, X3 T1, H1 T1).

**2.2 Capacity-induced interference.** F^cap_i(t; c, c+) = max(0, R^J_{c+}[t, i] − R^J_c[t, i]) with R^J_{c+}[t, i] ≥
R[t_i, i] − ε: the joint learner of capacity c already degrades i, a larger one does not. Order-free. Mechanisms: FT Thm
5.2–5.4, RG Thm 3(d) E2, H1 T3(b). Under exact protection the same limit appears as *blocked learning* instead of
interference (H2 Prop 2–3 blocked rate, H3 A4 freeze), i.e. in the plasticity family D.

**2.3 Representation drift.** For models f = Σ_m π_m h_m(g(x)) with a shared representation g, the drift component of the
output change is Σ_m π_m[h′_m(g_t(x)) − h′_m(g_{t_i}(x))] (FT Prop 1.4, third term), and drift-induced forgetting is
F^rep_i(t) = max(0, R^{z}[t, i] − R[t, i]) — performance restored by putting back the old representation under the current
heads and routing. It is a mechanism *inside* F^opt (and inside F^cap when the joint reference also drifts), refined by the
three-way split; it is zero whenever the representation is frozen or versioned (X1 ledger, X2 dictionary, X3 feature bank,
H1 fixed φ).

**2.4 Routing-induced forgetting.** F^route_i(t) = max(0, R^or[t, i] − R[t, i]) with every module's dependency closure
unchanged (family A passes): the capability is intact but not selected (FT Prop 1.4 first term, Prop 1.5; RG Thm 4(b,c)).
Lower bounds: RI Thm R1, Q3, Q3.1 (any learner, when regimes are hard to tell apart from the history).

**2.5 Statistical revision.** Truth unchanged (v_i > t). The predictions on i's inputs change because the evidence about
the same truth changed, and the change follows the evidence: f_t − f_{t_i} = f^B_t − f^B_{t_i} on i's inputs (exactly, for
an evidence-retaining learner under its declared model), and R[t, i] ≥ R[t_i, i] − ε up to the sampling fluctuation of the
reference. Not forgetting (Part 5 §11 F, first sentence). Examples: RG Thm 3(d) E3 (outputs move toward the truth, R²
stays 0.994), ICL Q9.2 (pooling is BLUE, freezing estimates is inconsistent), FT Thm 5.6.

**2.6 Genuine environmental change.** v_i < t: D_i^{(t)} ≠ D_i^{(t_i)} on i's applicable context. Lower R_cur for a learner
that keeps i's old behaviour is *correct* behaviour change, not forgetting. Forgetting under change is defined only on
recurrence: if the old regime recurs at t′ > v_i, the learner should retain or rapidly recover R[t′, i] (versioning, X3; X2
forks), and the shortfall is classified by §2.7–2.8. The learner cannot always tell 2.5 from 2.6 (ICL Q9.1 = RI Thm R1(a));
the evaluator can, which is why the evaluator owns `valid_until` (PROTOCOL §3).

**2.7 Retrieval failure.** F^ret_i(t; β) = max(0, R^rec_β[t, i] − R[t, i]) with R^rec_β[t, i] ≥ R[t_i, i] − ε: the capability is
recoverable within the declared budget from retained authorized state but not accessible now. Routing-induced forgetting
(2.4) is the special case in which recovery is re-selection; other cases: re-solving from statistics, cue-based context
reinstatement, fast relearning ("savings": the learner relearns faster than a fresh learner of the same capacity).

**2.8 Irreversible destruction.** R[t_i, i] − R^rec_β[t, i] > ε while i remains valid in its original context: no declared
recovery within β restores it (Part 5 §11 E). Includes overwritten parameters without retained evidence, discarded
statistics, merged-and-downdated subspaces that cannot be split again (ICL Q9.3), corrupted state. Possession of an
unauthorized checkpoint does not count as recoverability.

**2.9 The decomposition identity.** For a valid capability (v_i > t), with all references defined at the same t:

  R[t_i, i] − R[t, i] = [R[t_i, i] − R^J_{c+}[t, i]]   (reference change: statistical revision ≤ 0, or misspecification)
                      + [R^J_{c+}[t, i] − R^J_c[t, i]]   (capacity-induced, 2.2)
                      + [R^J_c[t, i] − R^or[t, i]]       (optimisation-induced, 2.1; contains representation drift, 2.3)
                      + [R^or[t, i] − R[t, i]]           (routing-induced, 2.4)

*Proof.* Telescoping sum. ∎ The terms can be negative (backward transfer, a lucky continual run); the positive parts define
the phenomena above. Each term is then split *orthogonally* by recoverability: the part recovered within β is retrieval
failure (2.7), the rest irreversible destruction (2.8). Environmental change (2.6) is the validity gate, not a term.

## 3. Mapping to the metric families A–H (Part 5 §11) and PROTOCOL §5

Part 5 §5.1 lists *causes*; Part 5 §11 lists *measurement families*; they are not the same kind of object, so the honest
structure is an incidence matrix (which family detects or discriminates which phenomenon). The one-to-one mapping requested
in the brief is given as a perfect matching in that matrix, with each pair marked **def** (the family is the operational
definition of the phenomenon), **disc** (the family is the decisive measurement separating it from its nearest confounder)
or **weak** (the pairing is a choice; the phenomenon's defining test lives in another family).

**3.1 One-to-one assignment.**

| phenomenon (§2) | family | strength | why this family | PROTOCOL §5 requirement it implies |
|---|---|---|---|---|
| 2.4 routing-induced forgetting | **A** protected-computation integrity | disc | routing forgetting is exactly "A passes on the module closure, fails on the closure that includes the router" (RG Thm 4(a,b)) | report A twice: module closure, and module + router closure; record routing decisions (`diagnostics()`) |
| 2.3 representation drift | **B** numerical functional drift | def | B's drift D = max‖f_new(x) − f_old(x)‖, applied to internal representations g and to frozen heads, is the drift term of FT Prop 1.4 | evaluator keeps frozen trunk snapshots and evaluates current heads on them (R^{z}) |
| 2.1 optimisation-induced forgetting | **C** old-task generalisation | def | C on fresh samples, referenced to the same-capacity joint learner (R^J_c) | a joint reference run per architecture (order-shuffled replicates for non-commutative learners) |
| 2.2 capacity-induced interference | **D** learning and plasticity | disc | capacity limits show as falling acquisition / blocked learning at fixed capacity and vanish in a capacity sweep; this separates them from optimisation effects, which leave plasticity intact | capacity sweep (c, 2c, 4c) of the joint reference; free-capacity diagnostics (rank, locked fraction, dormant units) |
| 2.7 retrieval failure | **E** irreversible forgetting | def | E's split "accessible now vs recoverable within a declared budget" defines retrieval failure as the gap | declared recovery procedures and budgets β per learner; savings vs a fresh learner |
| 2.6 genuine environmental change | **F** knowledge revision | def | F measures current-regime and recurring-old-regime accuracy separately; PROTOCOL excludes `valid_until`-revised cells from C and reports them under F | generators with recurring regimes and `valid_until`; recurrence probes |
| 2.5 statistical revision | **G** cumulative generalisation | weak | correct revision pools evidence on shared mechanisms and shows as positive backward/forward transfer and sample efficiency on tasks reusing them (ICL Q9.2); its defining test is C against R^B (no drop on fresh samples while old predictions move toward the reference) | Bayes/joint reference R^B for analytic settings; mechanism-reuse splits (`novel_combination`) |
| 2.8 irreversible destruction | **H** twelve-nines retention | disc | H reports the per-update, per-query, task-level and lifetime *rates* of destruction events with their trial counts; the event itself is defined by E's unrecoverability; by-construction invariants (A) bound it structurally (RG Thm 1, FT Prop 5.8) | trial counts and the rule-of-three bound per granularity; never extrapolate |

**3.2 Full incidence matrix** (def = defining, disc = discriminating, sym = shows a symptom, — = not informative).

| phenomenon \ family | A | B | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|
| optimisation-induced | — | sym (parameter/function drift) | **def** | — (plasticity intact) | disc (recoverable?) | — | sym | — |
| capacity-induced | — | — | sym (joint reference also drops) | **disc** | disc | — | sym | — |
| representation drift | disc (closure includes trunk) | **def** | sym | sym (shared trunk loses rank, FT Prop 1.7) | disc | — | sym | — |
| routing-induced | **disc** | — (modules bitwise intact) | sym | — | disc (re-selection) | — | sym | — |
| statistical revision | — (closure changes by design) | sym (outputs move) | def (no drop vs R^B) | — | — | disc (truth unchanged) | **weak** | — |
| environmental change | — | sym | excluded (revised cells) | sym (new-regime acquisition) | disc (on recurrence) | **def** | disc (recombination of old versions) | — |
| retrieval failure | disc (intact closure) | — | sym | — | **def** | sym (recurrence) | sym | — |
| irreversible destruction | disc (closure changed) | sym | sym | — | def | sym | sym | **disc (rates)** |

Families D, G and H are not forgetting phenomena themselves (plasticity, transfer, reliability); in the assignment they serve
as discriminators. A learner can pass every row by not learning; family D exists to make that visible.

## 4. How an experiment distinguishes each phenomenon from the others

**4.1 Decision procedure for a measured drop of capability i at time t** (evaluator-side; every step is a computable
comparison of §1 references):

1. *Validity.* Is v_i < t? → environmental change (2.6). Report R_cur (current regime) and, on recurrence, R (old regime)
   under F; classify any shortfall on recurrence by steps 6–7. Stop.
2. *Drop on fresh samples?* If F_i(t) ≤ ε but i's old *training-input* predictions changed → statistical revision (2.5) if
   the change matches the joint/Bayes reference (f_t − f_{t_i} ≈ f^B_t − f^B_{t_i}); otherwise investigate as a drift that
   happened not to hurt (record under B).
3. *Oracle selection.* If R^or[t, i] ≥ R[t_i, i] − ε while A passes on every module closure → routing-induced (2.4). Report
   routing accuracy against RI's lower bound min(π)(1 − TV̂) (RI §6.3).
4. *Same-capacity joint reference.* If R^J_c[t, i] ≥ R[t_i, i] − ε but R^or[t, i] < R[t_i, i] − ε → optimisation-induced (2.1).
   Refine with the FT Prop 1.4 split on fresh samples: if R^{z}[t, i] recovers → representation drift (2.3); else head
   interference.
5. *Capacity sweep.* If R^J_c also drops but R^J_{c+} does not → capacity-induced (2.2); D should show saturation (rank,
   locked fraction, blocked rate, acquisition). If no capacity helps → incompatibility or misspecification: indistinguishable
   regimes (RI Thm R1; resolve with legitimate context) or a model class that cannot represent i.
6. *Recoverability (orthogonal to 3–5).* Run the declared recovery procedures within β: recovered → retrieval failure (2.7)
   (with savings vs a fresh learner as a secondary measure); not recovered → irreversible destruction (2.8).
7. *Reliability.* For protected capabilities, count destruction events per update / query / task / lifetime with their
   trial counts (H); a structural invariant (A) is the only route to claims beyond the rule-of-three bound.

**4.2 Controls that isolate each phenomenon** (one manipulation each; usable as unit tests of an evaluator).

| phenomenon | manipulation that creates it alone | control that removes it | signature |
|---|---|---|---|
| optimisation-induced | sequential SGD/Adam on compatible tasks, ample capacity, fixed features | exact evidence solve on the same features (X1 §6.1: ~80× less forgetting) or full replay | order dependence; R^J_c retains |
| capacity-induced | random facts beyond rank on fixed features (FT Thm 5.2; H1 T3(b): N > D) | double the features (c+) | order-free; the joint learner drops too; acquisition falls (D) |
| representation drift | shared trainable encoder below frozen heads (RG/FT ⟦c04:T2.3-e⟧: change 2.07) | version or freeze the encoder | R^{z} recovers; heads bitwise intact |
| routing-induced | re-fit a learned router without old routing data (RG Thm 4(b), E6: 39.5% re-routed) | frozen refinement router (RG Thm 4(d)) or oracle routing | A passes on modules; R^or recovers |
| statistical revision | more samples of an unchanged noisy truth (RG Thm 3(d) E3) | none needed (it is correct behaviour) | old predictions move toward the truth; fresh R non-decreasing |
| environmental change | switch a mechanism and later restore it (X3 E1 recurrence; X2 Exp B) | evaluate against the current truth | current-regime accuracy vs recurring-old-regime accuracy (F) |
| retrieval failure | context-keyed modules queried without the key (H3 `kns` with a degraded router) | supply the cue / re-route / re-solve within β | R^rec_β recovers; savings vs fresh learner |
| irreversible destruction | overwrite a module without retained evidence; downdate a merged subspace (ICL Q9.3) | retain segment statistics / archives | no recovery within β; closure hash changed (A fails) |

**4.3 Confounders the procedure guards against.** (i) Measuring against an old snapshot instead of R^B penalises correct
revision (FT Thm 5.6 consequence (ii)); step 2 prevents it. (ii) Oracle routing hides routing-induced forgetting (RI §6.2);
step 3 reports it separately. (iii) A frozen learner passes A, B, C and E trivially; D exposes it. (iv) Bitwise retention of
protected probes (A, B) says nothing about fresh samples (FT Summary 2.10; H3 −13…−35 points); C is always computed on fresh
sealed samples. (v) Repeated probes are not independent trials (Part 5 §11 H); H's trial counts must be of independent
representative trials.

## 5. Classification of results already in the lab

| result | phenomenon | evidence |
|---|---|---|
| RG Thm 3(d) E1: y = x then y = −x on the same inputs; the learner equals joint ridge, task-1 R² 0.99999 → −26.1 | incompatibility under indistinguishable regimes (RI Thm R1, Cor R1.3): no capacity or optimiser fixes it; environmental change if task 1 is no longer valid, routing-type otherwise | RG §3.3 |
| RG Thm 3(d) E2: random facts on 65 features, task-0 R² 1.000 → 0.195, identical to joint ridge | capacity-induced | RG §3.3 |
| RG Thm 3(d) E3: realisable shared map, 0/128 outputs bitwise retained, R² 0.9938–0.9939 | statistical revision | RG §3.3 |
| X1 §6.1: SGD vs exact solve on identical features, ~80× less forgetting | optimisation-induced (removed by the exact operator) | X1 §6.1 [EMP-src: X1] |
| X1 §6.2: exact learner on random views, max forgetting 0.47–0.83 | capacity-induced (adequacy, not operator) | X1 §6.2 |
| H3 §4.3: protected probes within tolerance, worst task −13…−35 points | optimisation-induced off the protected set plus capacity (A3 leverage, §7.5 of THEORY-R2; A4) — A passes, C fails | H3 §4.3 |
| H2 §7: bit-exact probes, generalisation 0.33 vs 0.99 analytic | not forgetting: low acquisition/transfer (D, G) under exact isolation | H2 §7, DIRECTIVE Part 5 §5.4 |
| AUDIT-1 run 22: frozen-backbone decisions, near-zero-information LCL steps 81% of step length, promotion gate blind across warm starts | optimisation-induced drift without informative targets (D: no measured plasticity), plus a measurement failure (no C on fresh samples) | audit/CAM_LIVE_AUDIT.md, DIRECTIVE Part 5 §6 |
| X3 T7 / X1 F2: commutative evidence averages contradicting regimes | routing-induced in the generalised sense (no legitimate selector, RI Cor R1.1) or environmental change, depending on validity | X3 App. A, X1 §4 |
| ICL Q9.3: a merged subspace cannot be down-dated | irreversible destruction of the ability to revise (segment statistics avoid it) | ICL §9 |

## 6. What this changes for the evaluator (proposals to EVAL-HARDEN / BENCH, [PLANNED])

1. Add R^J_c (same-capacity joint reference) and a capacity sweep R^J_{c+} to every pre-registered comparison: without
   them C conflates optimisation-induced and capacity-induced forgetting.
2. Report A on two closures (modules; modules + router) and R^or next to R; add the RI §6.3 leak detector (indistinguishable
   regime pairs) as a negative control.
3. Keep frozen representation snapshots on the evaluator side so that B covers internal representations (R^{z}).
4. Require each learner to declare its recovery procedures and budget β (E), and report savings vs a fresh learner.
5. Mark every revised cell with the reason: `valid_until` (environmental change, F) versus unchanged truth (statistical
   revision, checked against R^B where a reference model exists).
