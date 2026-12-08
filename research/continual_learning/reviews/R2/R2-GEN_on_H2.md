# R2-GEN on H2 (Protected Slot Memory): generalisation and baseline-fairness cross-examination

Reviewer: R2-GEN (session 2, Round 2). I authored no proposal. Lens: generalisation to fresh samples, boundary
regions, unseen inputs and novel combinations; fairness of baselines. Target: `proposals/H2/` (PROPOSAL.md, proto/,
proto/results/ at worktree HEAD `905b8d2d8`). Checks: `reviews/R2/checks/R2-GEN_on_H2_*.py` with outputs saved next to
them. One thread, pinned (CPU 50 after the coordinator's lane change).

STATUS: complete (all checks finished; numbers final).

## 0. Verdict (R2-GEN)

**Theorem 1 is sound and survives everything I threw at it, including frozen learned address maps (4 398/4 398 probes
bit-identical).** As a knowledge substrate PSM fails on generalisation, and my checks locate the failure more precisely
than H2 does: it is mostly the *function class of sparse, local, frozen lookup* in a 16-D input (an exactly solved
PSM read-out reaches R2 0.43 vs 0.79 for random-feature ridge), not protection and not mainly the write rule; a
causally learned frozen map does not fix it, an oracle-learned one still loses to the representation it came from,
and Q-H2-1 (learned map on a new bank) is a modest positive (held-out 0.17 → 0.33). Point protection covers ~1e-17
of a task's input distribution. Keep the protected-computation *discipline* (frozen hashed maps, write masks,
batch-invariant kernels, state digests); do not carry the slot substrate forward unless it beats a hash map as an
exception layer (E-GEN-H2, §4). Top objections: O1 (attribution), O3 (point ≠ region, quantified), O6 (baseline
fairness: broken ci baseline).

## 1. Central claims and guarantees, restated with their exact assumptions

| id | claim (condensed) | exact assumptions | type |
|---|---|---|---|
| Thm 1 | a probe p protected at epoch v gives bit-identical R(p; Θ_t) for all t ≥ v under every sequence of U1–U3 | OC1 same read program and address-map hashes; OC2 IEEE binary64 + same ufuncs (exp) on the same CPU dispatch; OC3 intact state; OC4 only U1–U3 mutate; OC5 no memory corruption. Covers **registered probes only** | [THM-ours]; proof read: sound for the code as written |
| Cor 1 | any input x whose gate closes before the newest bank, or whose newest-bank footprint is fully locked, is frozen from then on (run-time certificate) | as Thm 1 | [THM-ours], sound |
| Prop 2 | a new fact is learnable iff its footprint holds ≥ 1 unlocked slot with non-zero weight | bitwise mode, λ → 0 | [THM-ours] + measured blocked == not-learned |
| Prop 3 | durable protected facts per bank saturate at (N/m)·H_m | footprints i.i.d. uniform, independent of locks (A1, admitted false for product keys) | [THM-ours], ±20% empirically |
| Cor (no free lunch) | durable capacity ≤ N per bank + facts already predicted correctly; #addressing patterns irrelevant | — | [THM-ours], sound |
| (c) | generalisation FALSIFIED for slot memory with random addressing; "generalisation in a slot memory *is* slot sharing; protection *is* freezing shared slots" | E3 streams; H2 hyper-parameters | [EMP-ours] + structural argument |

What Theorem 1 does not give (H2 says so in §2): correctness of the frozen output; anything about unregistered inputs
unless certified; identity across CPU dispatch targets / library versions.

## 2. Strongest objections

**O1. H2's attribution of the generalisation failure is only partly right: it is mostly a property of sparse, local,
frozen lookup in a 16-D input, not of protection and not mainly of the write rule; and learned addressing does not
rescue it.** H2 states (§0(c), §12.6) that "generalisation in a slot memory *is* slot sharing; protection *is* freezing
shared slots", and that the fix is learned-then-frozen addressing (Q-H2-1). Check H2-a decomposes the gap on H2's own
comp stream family (T = 50; H2's code, addresser and comp hyper-parameters; 3 seeds; ridge λ chosen on dev seed 100)
[EMP-ours]:

| row (R2 floored at −1; mean (sd), seeds 0–2) | final, trained tasks | held-out combinations | just-trained |
|---|---|---|---|
| analytic ReLU random features d = 1024 (H2's baseline) | 0.786 (0.003) | 0.755 (0.031) | |
| **exact joint ridge over PSM's own read-out features**, H2 random addressing (single bank, N = 16 384, 64 reads/row) | **0.430** (0.011) | 0.240 (0.046) | |
| H2's sequential PSM-none (same addresser, local min-norm residual writes, refit 2) | 0.380 (0.032) | 0.196 (0.033) | 0.448 (0.009) |
| joint ridge over PSM features, random AFFINE query (scale invariance removed) | 0.482 (0.003) | 0.343 (0.025) | |
| joint ridge over PSM features, frozen LEARNED query (MLP on tasks 0–9 only, causal) | 0.477 (0.061) | 0.329 (0.077) | |
| sequential PSM-none with that causal learned query | 0.203 (0.130) | 0.097 (0.149) | 0.561 (0.044) |
| joint ridge over PSM features, frozen ORACLE-learned query (MLP saw all training tasks; reference only) | 0.688 (0.003) | 0.630 (0.041) | |
| the oracle MLP itself (where that generalisation lives) | 0.847 (0.008) | 0.801 (0.011) | |
| the causal MLP itself (tasks 0–9) | 0.507 (0.048) | 0.400 (0.104) | |
| analytic on x/‖x‖ (estimated ceiling of any ray-constant predictor) | 0.729 (0.003) | 0.695 (0.013) | |

Decomposition of the 0.786 → 0.380 gap of unprotected PSM: **≈ 88% (0.356) is the function class of the address map**
(the best possible values for this map, solved jointly and exactly, reach only 0.430), ≈ 12% (0.050) is the
sequential local write rule. Protection then costs a further ≈ 0.2 on H2's own T = 200 numbers (0.43 → 0.21).
Learned addressing: a map learned causally from early tasks gives nothing over a random affine map (0.477 vs 0.482),
and under local writes it *raises* within-task generalisation (just-trained 0.56 vs 0.45) while *raising* forgetting
(final 0.20): more slot sharing means more overwriting, exactly H2's conflict, now visible without any protection.
Even an oracle-learned map leaves the slot layer (0.688) below plain random-feature ridge (0.786) and well below the
network the map came from (0.847): **a frozen sparse lookup on top of a good representation is a lossy cache of that
representation, not a generaliser.** This answers Q-H2-1 negatively for this stream family [EMP-ours, 3 seeds, T = 50].
The mechanism is the curse of dimensionality of local methods (the same F1 that X1 states for its tiles): 64 of 16 384
slots per input in a 16-D input with 64 samples per task means few training samples share a test point's slots.

**O2. An addressing artefact: H2's default address map is exactly scale-invariant.** The query is a bias-free random
linear map and each head's two half-queries are L2-normalised (`slotmem.py:Addresser.address`), so
address(a·x) = address(x) for every a > 0 — bit-identically for a = 0.5 and 2 (powers of two), same slots for a = 10
(check H2-a, 100% of rows) [THM-ours: immediate from the normalisation; EMP-ours]. The PSM function class is therefore
constant along rays from the origin. It is a real but secondary cost here: removing it (random affine query) gains
+0.05 final / +0.10 held-out, and a ray-constant analytic learner loses only 0.06 (0.729 vs 0.786) because 16-D
Gaussian norms concentrate. It would matter much more on low-dimensional or magnitude-coded inputs (rewards,
counts, positions). Fix: append a constant to the query input (does not affect Theorem 1).

**O3. Point protection vs region protection, quantified** (DIRECTIVE §25 E-B3; check H2-b). H2's PSM-bitwise (its
code and comp hyper-parameters, growth on, T = 40) records, for every protected probe, perturbed copies at relative
radius δ (perturbation norm δ·√8 on the 8 state coordinates; descriptor unchanged) and 32 fresh test inputs of the
same task, and re-evaluates them at the end of the stream [EMP-ours; 3 seeds per arm; one T = 100 run per arm on
seed 0 below the table]:

| δ (relative to the typical input norm) | random addressing (H2 default): bit-identical (certified), seeds 0/1/2 | frozen learned map (MLP on tasks 0–9, all banks), seeds 0/1/2 | Q-H2-1 causal: bank 0 random, new banks learned from a 512-sample reservoir, seeds 0/1/2 |
|---|---|---|---|
| 0 (the probe itself) | **1.000** (960 probes) | **1.000** (901) | **1.000** (960) |
| 1e-3 | 0.93 / 0.89 / 0.90 | 0.97 / – / – | 0.94 / – / – |
| 3e-3 | 0.76 / 0.71 / 0.71 | 0.90 / 0.95 / 0.90 | 0.77 / 0.70 / 0.72 |
| 1e-2 | 0.37 / 0.32 / 0.34 | 0.70 / 0.81 / 0.77 | 0.39 / 0.32 / 0.37 |
| 3e-2 | 0.08 / 0.08 / 0.09 | 0.40 / 0.52 / 0.50 | 0.13 / 0.11 / 0.13 |
| fresh test inputs of protected tasks: certified at the end | **0 / 3 840** | 29 / 3 840 (0.8%) | **0 / 3 840** |
| their distance to the nearest protected probe (median) | 0.92–0.93 | 0.95 | 0.92 |
| fresh-sample R2 just-trained → final (mean over seeds) | 0.365 → 0.343 | 0.449 → 0.416 | 0.379 → 0.411 |
| held-out combinations (mean (sd)) | 0.170 (0.026) | 0.137 (0.126) | **0.328** (0.041) |
| T = 100, seed 0: banks / final / held-out / certified fresh | 4 / 0.374 / 0.121 / 0% | — | 2 / 0.418 / 0.268 / 4.0% |

(Rows 1e-3 for seeds 1–2 of the learned/causal arms are in the JSON; omitted for width.) For reference, random-feature
ridge reaches ≈ 0.79 final / 0.76 held-out on this stream family (check H2-a, T = 50).

Reading: (i) Theorem 1 holds in every arm, including both kinds of learned address map — 2 821 probes at T = 40 and
1 577 at T = 100, all bit-identical (**supports H2**, and confirms that frozen learned maps are admissible). (ii) The protected set is a
neighbourhood of radius r50 ≈ 0.005–0.007 (random addressing) to ≈ 0.02–0.03 (learned map) around each probe, while
fresh inputs of the very same task lie at median 0.92–0.95 — 30–180× farther. (iii) Elementary volume arithmetic
[THM-ours]: in the 8 state dimensions (x ~ N(0, I)), a ball of radius 0.007·√8 around a typical point (‖p‖² = 8)
carries probability mass ≈ 1.1e-18 (≈ 5e-15 at radius 0.02·√8). With ≤ 8 probes per task, protection by footprint
identity covers ~1e-17 of a task's input distribution under random addressing, consistent with the measured 0/3 840
certified fresh inputs (≤ 0.08%, one-sided 95%). Covering half of one task's input mass at that radius would need
~10^17 probes, each consuming ≥ 1 fresh slot (H2's capacity corollary): **point protection is not region protection,
by ~17 orders of magnitude in measure, for structural (dimensional) reasons.** A learned map changes the picture
only modestly: it collapses inputs onto a lower-dimensional address manifold, so certification by *coverage*
(Cor 1 (ii): footprint fully locked by other probes) becomes possible — 0.8% of fresh inputs at T = 40 and 4% at
T = 100 — still 25–100× short of protecting a task. (iv) Q-H2-1 (learned map attached to a new bank) is a consistent, modest positive: across 3 seeds it raises final
R2 0.343 → 0.411 and held-out combinations 0.17 → 0.33 and turns forgetting slightly negative (the new bank adds
information for old inputs); at T = 100 it also slows growth (2 banks vs 4: a learned map concentrates footprints) and
certifies 4% of fresh inputs. It remains far below random-feature ridge (≈ 0.79) — consistent with check H2-a's
finding that even an oracle-learned frozen map leaves the slot layer below the analytic learner.

**O4. What is protected is the weakest possible target: memorised training inputs.** Probes are *training* inputs of
the current task that pass a verification tolerance (comp/mech: L2 residual ≤ 0.25 on targets of sd ≈ 0.9; ci: correct
class), at most 8 (4 on ci) per task — the very points the residual writes just fitted. Theorem 1 then guarantees that
these memorised answers are reproduced bit-exactly. DIRECTIVE Part 5 §5.2: "Any architecture that only preserves its
explicitly stored samples has not solved our target problem." H2 says this itself (§10 "Unregistered inputs: no nines at
all"); the 895 063 failure-free re-evaluations are re-evaluations of ≈ 10^4 distinct deterministic probe computations,
not representative trials of task-level retention (DIRECTIVE §11 H).

**O5. Bit-exactness of probes is bought partly with the retention of every other input.** New banks are added to the
read of every input whose footprint signature is not a protected one; with random addressing that is essentially every
fresh input (certified test fraction 0.000 on all streams), so growth itself is a source of interference ("routing
own-mass" falls from 0.35–0.74 for PSM-none to 0.04–0.12 for PSM-bitwise; H2 §7). On ci, PSM-none forgets *more*
than PSM-bitwise (0.60 vs 0.54) but on comp PSM-bitwise forgets more than PSM-none (0.18 vs 0.08) — protection plus
growth is not even monotone in the forgetting of unprotected inputs. The region-gate fix (P12) freezes everything.

**O6. Baseline fairness.** (a) On ci the "MLP + replay" baseline is broken, not weak: 2 batches × 4 Adam steps per task
at lr 1e-3, just-trained accuracy 0.009 *with all 6 000 samples in its 24 890-slot buffer*; IMPL-N's tuned replay on
the same stream family reaches 0.65 with a 200-sample buffer (results/baselines_sanity, T = 20). No conclusion about
PSM vs replay on ci is possible from E3. (b) Tuning budgets favour PSM: three PSM grids (16 configurations) on the dev
seed vs zero for the MLP — and PSM still loses on comp/mech. (c) Memory is not matched in PSM's favour on ci: PSM-bitwise
persists 26.3 MB vs 10.0 MB (analytic_1k) and 6.6 MB (bytes-matched analytic, 0.986). (d) On comp/mech the analytic
learner uses 8.4 MB vs PSM 2.3/1.3 MB; H2's own ci analytic_m row suggests this does not change the ranking, but it was
run for one seed and one stream. (e) E1's analytic and MLP baselines are not memorisation methods; the honest
comparison is the hash map H2 itself computes (~10× more compact, never blocks). (f) mech ran with T = 100, not 200.

**O7. Growth and active compute are linear in protected items, and capped.** Each probe locks k·H = 64 slots on comp;
200 tasks used 7 banks (1 600 probes); `max_banks` = 16 in E3 (8 in E1/E4). At 10^4 shifts this extrapolates to
≈ 350 banks; active FLOPs per query scale with the number of open banks (518 k at 7 banks vs 26 k for the MLP).

## 3. Counterexamples and executable checks

Scripts in `reviews/R2/checks/`, one thread on CPU 50, outputs `.out` / `.json` next to them; queue log
`R2-GEN_queue.log`. H2's only mathematical guarantee (Theorem 1 + Cor 1) is about registered probes and certified
inputs; its assumptions that my lens can violate are (a) "frozen address map" when the map is *learned* (the route H2
proposes), and (b) the implicit reading of Theorem 1 as task retention. Both are checked.

| check | claim probed | assumption at risk | result | verdict |
|---|---|---|---|---|
| H2-a `R2-GEN_on_H2_decomp.py` (3 seeds + dev seed, ≈ 5.5 min) | §0(c): failure is due to random addressing; protection–sharing conflict is the cause; learned frozen maps are the fix (Q-H2-1) | — | joint-ridge ceiling of the PSM read-out 0.430 vs analytic 0.786; local writes −0.05; scale invariance −0.05; causal learned map +0.00 (joint) / −0.18 final under local writes; oracle-learned map 0.688 < analytic | counterexample to the attribution; the function class is the binding constraint; Q-H2-1 answered negatively here |
| H2-a (same script) | default addresser is a general function class | scale information preserved by the query | address(a·x) = address(x), 100% of rows | counterexample (artefact; cheap fix) |
| H2-b `R2-GEN_on_H2_region.py` randlin / learned / causal × seeds 0–2 (T = 40), + randlin / causal at T = 100 (≈ 0.5–2 min each) | Thm 1 with learned frozen maps; region retention; Q-H2-1 | frozen map learned from data; probe ≠ region | 4 398/4 398 probes bit-identical in all arms (**supports H2**); r50 ≈ 0.005–0.007 (random) / 0.02–0.03 (learned) vs fresh inputs at median 0.92–0.95; certified fresh inputs 0/3 840 (random), 29/3 840 (learned), 0/3 840 (causal, T = 40), 4% (causal, T = 100); Q-H2-1 raises final 0.34 → 0.41 and held-out 0.17 → 0.33 | Thm 1 confirmed incl. learned maps; point-vs-region gap ≈ 17 orders of magnitude in measure (random); Q-H2-1 modest positive, still ≪ analytic |

Mathematical counterexamples / arguments:
- **Scale invariance** [THM-ours]: with q = Wx (no bias) and per-half normalisation q_p/‖q_p‖, every score
  ⟨q_p/‖q_p‖, k⟩ is invariant to x → a·x, a > 0; so is the top-k set and the softmax weights; hence R(a·x) = R(x).
- **Protection ball mass** [THM-ours, elementary]: the set of inputs certified *because their footprint equals a
  probe's* is contained in the cell {x : top-k sets equal p's in every head and bank}, which contains a ball of radius
  ≥ (min top-k score margin)/(Lipschitz constant of the scores) and, empirically, has radius ≈ r50. Its mass under a
  d-dimensional input distribution scales as r^d; for d = 8 and r = r50·√8 the mass is 1e-18–5e-15 per probe.
- **Theorem 1 is not a statement about tasks**: by the capacity corollary, a bank can certify at most N slots' worth of
  footprints; region certification at radius r of a d-dimensional task needs ~(σ/r)^d footprints — exponential in d.

## 4. The most decisive experiment (pre-registrable)

H2's own verdict places PSM as "a protected exception or fact layer beside a generalising learner". The decisive
question is therefore whether a *parametric* slot memory buys anything over the trivial alternative in that role.

**E-GEN-H2: exception layer vs hash map, with neighbourhood re-queries.**
- *Stream*: interleave (i) a smooth generalising stream (compositional_nonlinear, 1 000 shifts, held-out
  combinations) and (ii) 10^4 independent exception facts that contradict the smooth function at isolated inputs;
  re-query each fact later both exactly and at perturbations of radius δ ∈ {1e-6, 1e-3, 1e-2, 0.1} (measurement
  noise on a re-observed state), with the pre-registered convention that the exception should hold within δ ≤ 0.01.
- *Learners* (matched total persistent bytes at three budgets): analytic RF ridge alone; MLP + reservoir replay (equal
  dev tuning budget, ≥ 8 configs); analytic + PSM exception layer (writes only the analytic residual; signature gate);
  analytic + 64-bit-hash map of exceptions (exact key) ; analytic + kNN exception store with radius θ; plus the five
  other proposals' best variants.
- *Metrics*: exact-fact recall and bit-identity; δ-neighbourhood recall; fresh-sample and held-out-combination
  retention of the smooth tasks (DIRECTIVE §11 C); bytes per durable fact; active FLOPs per query.
- *Pre-registered criterion*: PSM earns its place iff analytic + PSM beats analytic + hash map on δ-neighbourhood
  recall at δ = 0.01 by ≥ 10 points at matched bytes, while not lowering smooth-task retention by more than 0.01 R2.
  Otherwise the hash map (or kNN store) dominates and PSM should not be carried forward.
- My prediction [HYP]: from check H2-b's protection radius, PSM's neighbourhood recall at δ = 0.01 is close to a
  hash map's (zero) and the hash map wins on bytes, so PSM is dominated; the bit-exact *discipline* survives, the
  *substrate* does not.

## 5. What is genuinely complementary (what I would adopt)

- **The protected-computation discipline is the best engineering of DIRECTIVE §11 A in the lab** and should be
  adopted for every frozen component of every proposal (X1's finished families with persisted W, H3's frozen heads,
  any analytic readout declared "finished"): frozen and content-hashed address/feature maps, write masks, row-local
  batch-invariant read kernels, refusal to load on hash mismatch, and **state digests rather than output probes**
  (C-H2-9: probes miss ~half of 1-ulp tampers).
- **The C1–C6 counterexample list** (AdamW weight decay writes all rows; momentum keeps moving rows; BLAS GEMM is not
  batch-invariant; trainable addressing re-routes 99.5% of probes; shared post-memory layers break protection) is a
  checklist every proposal claiming retention must pass.
- **The capacity corollary** (durable bit-protected facts ≤ exclusively owned slots; addressing patterns are
  irrelevant) is a clean, correct counting argument that disposes of "combinatorial capacity" claims.
- **The per-query certificate** (Cor 1) is a cheap run-time signal ("this answer is frozen") that a router or a
  planner could use as a confidence/provenance bit.
- I would *not* adopt slot memory as a knowledge substrate: check H2-a shows that even with an oracle-learned frozen
  address map it generalises worse than the representation it is built on.

## 6. DIRECTIVE Part 5 §10 — the 17 questions

1. **What exactly is preserved?** The output bits of each *registered* probe (a verified training input, ≤ 8 per task
   on comp/mech, ≤ 4 on ci), under OC1–OC5, and of any input certified by Cor 1 [THM-ours, sound; EMP-ours 0 failures in
   895 063 re-evaluations]. Not preserved: fresh samples of the same task (forgetting 0.18 mean on comp; ci 0.54),
   which is what DIRECTIVE §11 C measures.
2. **What may change?** Unlocked values of the newest bank; new banks (zero-initialised, new frozen address map);
   lock bitmaps (only by adding locks); signature sets of the newest bank.
3. **Mathematical guarantees.** Thm 1 and Cor 1 (closure invariance; same structure as RET-G Thm 1), Prop 2
   (learnability iff a free slot), the capacity corollary (≤ N durable facts per bank).
4. **Numerical approximations.** None for bitwise mode within OC2 — the guarantee is bit-level by construction on one
   CPU dispatch target; cross-CPU `exp` and GPU paths untested (Q-H2-3). Null-space mode is tolerance-exact only.
5. **Privileged routing?** None: banks are gated by footprint signatures of frozen state; no task id at test. The
   hyper-parameters (N, heads, k, τ, protect budget, verify tolerance) were tuned per stream on a dev seed — fine.
6. **Unseen examples?** Poor: just-trained R2 on comp 0.32 (fresh samples of the task just learned) vs 0.81 for the
   analytic learner; held-out combinations 0.09 vs 0.81. Protection radius r50 ≈ 0.006 of the input norm vs fresh
   task inputs at 0.92 from the nearest probe; 0/3 840 fresh inputs certified (check H2-b).
7. **Contradictory evidence?** A protected wrong-but-verified output cannot be revised without an explicit versioned
   migration (§4.4, unbuilt); a contradicting new sample whose footprint is locked is *blocked*, i.e. silently not
   learned. Unprotected neighbours are overwritten by the latest write (local residual writes have no memory of old
   evidence).
8. **Mechanism changes and returns?** Not tested. Old protected probes keep the old regime's answers bit-exactly
   (useful for recurrence), but the new regime cannot be learned on locked footprints and has to go to a new bank,
   which the old probes' signatures gate off — so the same input gets the *old* answer forever unless its signature
   differs (any input whose footprint matches a protected probe's is pinned to the old regime).
9. **Saturation?** Measured and predicted well: durable facts ≈ (H_m/m)·N per bank; blocking rises with the
   usage-weighted locked fraction; growth by sealing restores plasticity until `max_banks` (16 in E3, 8 in E1/E4).
   Beyond the cap nothing new can be protected and blocking returns.
10. **Noisy observations?** Verification tolerance (0.25 on comp/mech) protects outputs that may be off by up to
    0.25 in L2 (targets sd ≈ 0.9–1.0); noise in a verified training label is frozen bit-exactly. Local residual
    writes fit each batch's noise (no averaging over samples sharing slots unless refit sweeps revisit them).
11. **1 000 / 10 000 shifts?** E1 ran 1 000 shifts of random facts (2 banks at N = 2^16). On comp, 200 shifts used
    7 banks (1 600 probes × 64 slots locked); extrapolating linearly, 10^4 shifts need ≈ 350 banks of 16 384 slots
    — far above `max_banks` = 16 — and every query would read up to all of them.
12. **When shared representations must change?** They cannot: address maps are frozen per bank by design (C1). A
    better (e.g. learned) map can only be attached to a new bank; inputs already pinned by old signatures keep
    reading the old banks.
13. **Persistent memory complexity.** Θ(#banks · N · out) values + bitmaps + 8 B per protected signature; banks grow
    linearly in protected items (≥ 1 fresh slot per durable fact; in practice m = k·H = 64 slots locked per probe on
    comp). For exact recall a hash map is ~10× more compact (H2's own measurement).
14. **Active computation.** O(#open banks × (query map + 2·H·n·d_k/2 key scores + sort)) per query: 518 k FLOPs at 7
    banks on comp vs 26 k for the bytes-matched MLP — linear in the number of banks, i.e. in protected items.
15. **Outperforms simple replay?** On memorisation of independent facts, yes, by a wide margin (E1). On every
    generalisation stream, no (comp 0.21 vs 0.82, mech 0.17 vs 0.95) — and on ci the replay baseline is broken
    (just-trained 0.009 with ALL 6 000 samples in its buffer), so no conclusion there.
16. **Novel combinations?** No (held-out combos 0.09 ± 0.63 vs 0.81 analytic).
17. **Truly learns neural parameters?** It learns persistent parametric slot values read by a fixed sparse
    kernel-like map; no retrieval index of raw inputs. It is parametric memory, but not representation learning:
    the representation (address map) is random and frozen, and every generalising capacity has to come from it.

## 7. Proposed KB entries

The full text (kb/SCHEMA.md format) is in `reviews/R2/R2-GEN_KB_ENTRIES.md`; the entries for this target are
C-R2GEN-5, -6, -7, -8, -9, -11, Q-R2GEN-2, Q-R2GEN-3, D-R2GEN-2. They are reproduced here for convenience.

- [C-R2GEN-5] H2's default product-key address map is exactly scale-invariant: the query is a bias-free random linear
  map and each half-query is L2-normalised, so address(a·x) = address(x) for all a > 0 (bit-identical weights for
  a = 0.5, 2; identical slots for a = 10; 100% of rows); a random affine query removes it (+0.05 final R2, +0.10
  held-out on comp) — [CODE proposals/H2/proto/slotmem.py Addresser.address@905b8d2d8]; [EMP-ours]
  reviews/R2/checks/R2-GEN_on_H2_decomp.{py,json,out}
- [C-R2GEN-6] On compositional_nonlinear (T = 50, H2's comp hyper-parameters), exact joint ridge over PSM's own
  single-bank read-out features (N = 16 384 slots, 64 reads per input) reaches only R2 0.430 ± 0.011 (held-out
  combinations 0.240) vs 0.786 for ReLU random-feature ridge and 0.380 for H2's sequential unprotected PSM: ≈ 88% of
  unprotected PSM's gap to the analytic learner is the address map's function class, ≈ 12% the local write rule —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_H2_decomp.{py,json,out}
- [C-R2GEN-7] A frozen learned address map does not make slot memory a generaliser on compositional_nonlinear: learned
  causally (MLP on tasks 0–9) it matches a random affine map under joint ridge (0.477 vs 0.482) and, with H2's local
  writes, raises just-trained R2 (0.56 vs 0.45) but lowers final R2 (0.20 vs 0.38, more overwriting); learned with
  oracle access to all training data it reaches 0.688, below random-feature ridge (0.786) and below the oracle MLP
  itself (0.847) — [EMP-ours] reviews/R2/checks/R2-GEN_on_H2_decomp.{py,json,out}
- [C-R2GEN-8] H2 Theorem 1 holds with frozen learned address maps: 0 bit failures over 4 398 protected probes in three
  arms (random; one learned map for all banks; Q-H2-1 causal learned new bank) × 3 seeds at T = 40 plus T = 100 runs.
  But the protected set around a probe has radius r50 ≈ 0.005–0.007 (random) / 0.02–0.03 (learned) of the typical
  input norm while fresh inputs of the same task lie at median 0.92–0.95 from the nearest probe; 0/3 840 fresh task
  inputs are certified under random addressing (29/3 840 with a learned map; 4% with the Q-H2-1 bank at T = 100);
  ball-mass arithmetic puts footprint-identity protection at ~1e-17 of an 8-D task input distribution —
  [EMP-ours] reviews/R2/checks/R2-GEN_on_H2_region.{py,json,out}; [THM-ours, elementary] mass of an 8-ball under N(0, I)
- [C-R2GEN-11] H2's Q-H2-1 (learned-then-frozen address map attached only to a new bank, trained on a 512-sample
  reservoir) is a modest, consistent improvement on compositional_nonlinear (3 seeds, T = 40): final R2 0.343 → 0.411,
  held-out combinations 0.17 → 0.33, protection intact; far below random-feature ridge (≈ 0.79) — [EMP-ours]
  reviews/R2/checks/R2-GEN_on_H2_region.{py,json,out}
- [C-R2GEN-9] H2 E3's MLP + replay baseline on ci is non-functional (8 Adam steps per task at lr 1e-3; just-trained
  accuracy 0.009 with all 6 000 samples in a 24 890-slot buffer), so E3 supports no PSM-vs-replay conclusion on ci;
  PSM-bitwise used 26.3 MB there vs 10.0 MB (analytic) — [CODE proposals/H2/proto/baselines.py MLPReplay,
  exp_general.py@905b8d2d8]; [EMP-ours, H2 team run, read from proposals/H2/proto/results/general_ci_*_s0.json]
- [Q-R2GEN-2] For any local / slot / tile substrate (X1, H2, H1-routed), what is the measured retention on fresh,
  tail, held-out-region and held-out-combination inputs at matched persistent memory against MLP + reservoir replay
  with an equal tuning budget? (E-GEN-X1 / E-GEN-H2 in the reviews; DIRECTIVE §25 E-B3/E-B9/E-B12.)
- [Q-R2GEN-3] Does a parametric slot memory beat a hash map (or kNN exception store) as the exception layer beside an
  analytic learner on δ-neighbourhood recall at matched bytes? If not, PSM's bit-exact discipline should be kept and
  its substrate dropped (R2-GEN_on_H2 §4).
- [D-R2GEN-2] H2 ("generalisation in a slot memory is slot sharing, protection is freezing shared slots: a structural
  conflict; learned frozen addressing is the route forward") vs R2-GEN ("the binding constraint on these streams is the
  local lookup function class, not protection: even unprotected, exactly solved PSM features reach 0.43 vs 0.79, and an
  oracle-learned frozen map still loses to the representation it came from", C-R2GEN-6/7) — open; partial agreement
  that protection and sharing conflict (C-R2GEN-7 local-write arm).
