# R2-CAUSAL on X2 (LACE) — Round 2 cross-examination (session 2)

Reviewer: R2-CAUSAL. Lens: discovering mechanisms without privileged structure, change detection, causal
identification vs predictive association, reuse of mechanisms across tasks, planning with accumulated mechanisms.
I authored no proposal. Target: `proposals/X2/PROPOSAL.md` and `proposals/X2/proto/` as committed in `3fcd2bf02`
(read-only; X2's code was imported unchanged, never edited, and no bytecode was written into its directory).
Checks: `reviews/R2/checks/R2-CAUSAL_on_X2_*.py`. Each has its stdout in `.out` and its data in `.json`. All ran
sequentially through `checks/R2-CAUSAL_queue.sh` with `taskset -c 50`, 1 BLAS thread, ≤ 7 CPU-min each. Every number
tagged [EMP-ours] below is from these files. Numbers from X2's own runs are tagged [EMP-ours X2].

STATUS: complete (all X2 checks finished; per-seed data in the JSON files).

---

## 0. Verdict

**The substrate is sound. The claims about discovering mechanisms and handling change hold only in X2's favourable
regime.**

What is sound:
- LACE's fixed-partition core is exact and reproducible as claimed. I re-observed bitwise order invariance [EMP-ours].
- Its Dirichlet evidence selects causal parents over imperfect proxies and corrects itself retroactively. This
  review's checks **support** X2 on that point (§3.5).

What fails, through the causal / change lens:
1. **The context fork that would discover recurring mechanisms is a memoryless per-block test against an empty
   model.**
   - On an E-B4-style stream it gets the count roughly right only with aligned switches at low noise: 3.17 contexts
     for 3 versions, purity 0.82.
   - Misaligned switches give 1.56× the true count.
   - Noise 0.3, a noise-rate jump or label bursts create 1–5 spurious "mechanisms" on outputs that never changed.
   - Partial changes (15% of cells) are averaged (changed-cell accuracy 0.28, the same as static).
   - Drift produces delayed chains of forks.
   - A plain discounted learner beats the fork everywhere except exact recurrence (§3.1–3.3).
2. **Greedy evidence-driven promotion cannot reach synergistic or derived-variable mechanisms**, although the data
   suffice: parity stays at 0.335 while the order-4 dictionary reaches 1.000; a count mechanism reaches 0.756 vs 1.000
   for one-hot ridge (§3.4).
3. **The forking learner is not order-invariant in what it believes the mechanisms are** (§3.6). T1 covers only the
   fixed-partition core.
4. **No planner and no causal (interventional) evaluation exist.** "Causal mechanism discovery" is predictive
   association under X2's randomised-input worlds (§3.7).

Recommendation:
- Adopt the ledger + integer fold and the Dirichlet evidence.
- Do not adopt ForkLACE's change rule or the single-group readout as they are.
- Do not describe LACE's output as causal mechanisms without interventional data.

---

## 1. Central claims and guarantees, restated with their exact assumptions

| id | X2's claim (where) | exact conditions under which it holds | status after this review |
|---|---|---|---|
| T1 | An additive state (abelian group of integer counts) makes the learner invariant to stream order, mergeable across shards, exactly retractable, and equivalent to joint training (§3, App. A.1). Verified bitwise in `check_exact.py`. | (i) A fixed dictionary. (ii) A fixed partition of the evidence into contexts, i.e. plain LACE or `static` mode. (iii) Integer counts. (iv) The predictor is a deterministic function of the counts. **It does not hold for ForkLACE as a whole.** The block→context assignment is a greedy online decision that depends on the state built so far, so the partition itself depends on the order. | Holds for plain LACE (re-observed bitwise [EMP-ours]). For ForkLACE it holds only *conditional on the assignment*; the partition changes with the order in 9 of 24 comparisons (§3.6) |
| T3 | Lazy instantiation is exact: zero-padding a new feature is exact iff that feature vanished on every past input (A.3). | A data-independent dictionary instantiated on first activation. | Not contested. Outside my lens; see R2-CAP and THEORY-R2. |
| T4 | Retroactive structure learning: the evidence `L_S` of every group is an exact function of the counts, and the prequential sum equals the marginal likelihood (A.4). | A Dirichlet(β = 0.5) per cell (K2-style, not BDeu-equivalent), uniform prior over all groups of order ≤ k, i.i.d. cells within a group. The structure that is learned is the **predictively** best single group. X2 says so itself (§3: "not guaranteed: that structure posteriors are causal"). | The mathematics is correct [THM-ours X2, conjugacy]. Its scope is predictive, not causal: §3.5 |
| P4 | Locality: with a fixed structure, data that touch no cell of x leave p(·\|x) bitwise unchanged (A.5). | A fixed MAP structure. The structure posterior is a global channel. | Not contested. |
| P5 | Fork delay ≈ log(n_κ/α)/δ contradicting samples. Novelty does not fork (A.6, "heuristic, expectation argument"). | The rule tests per output and per block of W = 10 samples. It compares **an empty context** with each existing context under a CRP prior. Evidence is not carried across blocks. Exp B satisfies every favourable condition: abrupt switches, **total** switches (B differs from A on every cell), switches aligned with block boundaries, constant noise, long segments of 20–30 tasks. | Holds under those conditions [EMP-ours X2]. It fails when any one of them is relaxed: §3.1–3.3 |
| E4 | The active model is proportional to the number of mechanisms and flat in the number of tasks (§6.2 growth table). | "Mechanism" here means one MAP group per output. The active size is d_out × cells(MAP group) **by construction**. | True, but it is not evidence of mechanism *discovery*: §2 O1 |
| E5/H2 | Evidence-based promotion with ledger backfill recovers interactions of order k+1 (A2: 10/10 promotions, 1.000 accuracy). | A2's mechanisms are random tables. These carry strong lower-order marginal signal, so the greedy path "MAP(3) → MAP(3) + one variable" exists. | Fails on synergistic and derived-variable mechanisms: §3.4 |
| E6 | A fork recalls a recurring regime at 97% in its first 50 samples. The decay and static variants do not. Unaffected outputs are untouched. | Exp B conditions as for P5, with two versions per output. | Degrades with three partially overlapping versions, short segments, misaligned switches or noise 0.3: §3.1 |
| E3 | Zero-shot accuracy on unseen task combinations is ≥ a joint MLP and ≥ RF ridge at equal data. | Worlds designed by X2 whose mechanisms are low-order tables **inside the dictionary**. Tasks decorrelate the inputs by design. | Not contested inside that class. Outside it (count / additive structure), LACE is far below ridge: §3.4 |
| H3/E8 | Planning over a LACE world model gives positive forward transfer to unseen objectives. | [PLANNED]. No planner exists. | Untested |

---

## 2. Strongest objections (lens: mechanisms, change, causation, reuse, planning)

**O1. In LACE, "mechanism" means one evidence-selected parent group per output, plus one CPT per (output, context).
That definition makes several reported mechanism results true by construction.**
- The "active model ∝ #mechanisms, flat in #tasks" result (E4) holds because LACE keeps exactly one MAP group per
  output. In Exp A the number of outputs equals the number of mechanisms by the world's design.
- LACE has no notion of one mechanism shared by several outputs, e.g. the same law acting on different objects or
  variables. "Reuse across tasks" therefore means reuse of the *same output's* statistics, which every per-output
  model has.
- The only place where LACE could *discover* how many mechanisms exist is the context fork. That is where
  DIRECTIVE §25 E-B4 applies, and it is tested in §3.1.

**O2. The fork rule detects contradiction one block at a time and keeps no memory across blocks.**
- Each 10-sample block, per output, is tested against an *empty* model under a CRP prior. Evidence does not accumulate
  across blocks.
- Consequence 1: a change that affects only a fraction of the cells may never fork. Its contradicting samples are
  then absorbed and averaged, which is the static failure that X3's T7 describes.
- Consequence 2: a change in observation reliability is indistinguishable from a mechanism change, because LACE has
  no noise model. Examples are a noise-rate jump and a burst of corrupted labels.
- Consequence 3: a switch that falls inside a block splits that block's evidence.
- Consequence 4: forks never merge, so spurious and duplicate contexts accumulate. X2 admits this (F5c).
- Consequence 5: a new context starts empty (F5b), so cells that did not change are relearned.
- Exp B tested none of these conditions. See §3.1–3.3.

**O3. Forking breaks the property that the proposal rests on.**
- T1 (order invariance, shard merge, joint equivalence, "every state reproducible from the log") is proved and
  verified for a fixed partition only.
- ForkLACE's partition is the output of a greedy sequential clustering of blocks. The same multiset of experience in
  another order can produce different contexts, and so different believed mechanisms.
- The claim that "a mis-assigned block can be moved exactly" holds for the arithmetic of moving it. *Deciding* which
  blocks to move is a combinatorial clustering problem. The prototype has no procedure for it.
- So X2's headline substrate (§7.1: "commutative, integer-exact fold … makes order invariance automatic") does not
  extend to the component that handles change. See §3.6.

**O4. Structure learning finds only what a greedy, monotone evidence path leads to.** Promotion tries
"MAP group + one variable".
- When the mechanism is synergistic (no proper subset of its parents carries information, e.g. a modular sum), the
  MAP order-≤3 group is the *empty* group and nothing is promoted. The information is nevertheless in the data: an
  order-4 dictionary finds it.
- When the mechanism depends on a derived variable (a count or sum over many inputs), the single-group BMA readout
  needs one group of order |support|. A ridge regression on the order-1 one-hot features, i.e. X2's own DictRidge with
  order 1, represents it almost exactly.
- See §3.4. The A2 success depends on random tables having informative lower-order marginals. That is a favourable
  case.

**O5. The structure LACE selects is predictive, and only X2's world design makes it look causal.**
- In X2's worlds every input is drawn independently within each task. This is a randomised design, so the best
  predictive parent set equals the causal one by construction.
- With a correlated proxy of a true parent, the MAP group can select the proxy. Predictions under an intervention that
  breaks the correlation then fail.
- X2 states the limitation (F7) and claims that retroactive correction is exact once decorrelating data arrives.
  §3.5 measures both effects. It also asks whether decorrelating inputs (a change in the input distribution, with the
  mechanism unchanged) are mistaken for a mechanism change by the fork rule.

**O6. Planning with accumulated mechanisms is not demonstrated.**
- E8 is [PLANNED]. There is no planner, no reward model and no objective-transfer experiment.
- F8 itself says values are not additive.
- A tabular CPT world model also predicts the prior on every unvisited cell (F6). A planner over it must handle
  epistemic uncertainty, and nothing in the proposal does.
- The lens question "planning with accumulated mechanisms" therefore has no evidence for X2. It cannot be compared
  with X3's 0.93 (itself qualified in R2-CAUSAL_on_X3 §3.1).

**O7. Every world was designed by X2 and matches its inductive bias.** The worlds are discrete, low-order, in the
dictionary, and use independent inputs; X2 says so itself (§6.5). All of Exp B's switches are block-aligned, at
multiples of 100 samples with W = 10. This review's checks deliberately leave that bias.

---

## 3. Counterexamples and executable checks

Each guarantee whose assumptions can fail gets an executable check. Every check reuses X2's world and learner code
unchanged. The checks where X2 is supported are reported as such (§3.5).

### 3.1 Hidden recurring mechanisms, E-B4 style (`R2-CAUSAL_on_X2_recurring.py`) — against P5/E6 and the "mechanism count" question

Setup:
- d = 4. Variables 0 and 1 each have M = 3 hidden versions: X2's base tables and two `new_regime` redraws. Versions 1
  and 2 disagree on only 37–67% of cells (`version_disagreement` in the JSON). Variables 2 and 3 never change.
- At the start of every task, each affected variable independently switches to another version with probability 0.5.
  There are 60 tasks; every task is a new input region, as in Exp B.
- Learner: X2's ForkLACE, unchanged. 3 seeds per configuration.
- "Junk" = contexts holding ≤ 2 blocks. "Duplicate" = an extra non-junk context for an already-covered version.
- Recurrence = prequential accuracy in the first 20 samples after a switch to a previously seen version.

| config | contexts / affected output (truth 3) | purity | junk ctx | duplicate ctx | recurrence acc, first 20 | contexts of never-changing outputs (truth 1) | prequential acc, affected |
|---|---|---|---|---|---|---|---|
| aligned (task = 50 = 5 blocks), noise 0.1 | 3.17 | 0.82 | 0.33 | 0.00 | 0.82 | 1,1,1,1,2,1 | 0.870 |
| misaligned (task = 55), noise 0.1 | 4.67 | 0.83 | 1.17 | 0.83 | 0.76 | all 1 | 0.875 |
| aligned, noise 0.3 | 4.17 | 0.74 | 1.00 | 0.33 | 0.70 | 2,5,2,2,2,3 | 0.755 |

[EMP-ours; per-seed contingency tables (context × true version) in the JSON.]

Reading:
- **Count.** With aligned switches and X2's noise level, the context count is close to the true number of versions
  (3.17 vs 3). This **supports** X2's mechanism-count behaviour in its own regime.
- **Purity.** The count hides impure assignments: purity is 0.82. In seed 1, variable 1 has *two* contexts for
  three versions (purity 0.68). The two partially overlapping versions were merged into one context and are averaged
  on the cells where they differ.
- **Misaligned switches.** Count 1.56× truth, about one duplicate context per output.
- **Noise 0.3.**
  - Outputs whose mechanism never changed fork 1–4 times.
  - Recurrence recovery drops from X2's 0.973 (Exp B: two disjoint versions, long segments) to 0.70–0.82.
  - First exposures to a version score 0.5–0.68 in their first 20 samples, so forks start empty.
- **Conclusion.** X2's P5/E6 evidence holds for total, block-aligned, low-noise switches between two versions. Under
  E-B4 conditions, the learned context count is a noisy over-estimate. A context is not reliably one mechanism.

### 3.2–3.3 What triggers a fork? Reliability changes, partial change, gradual drift (`R2-CAUSAL_on_X2_change_detection.py`) — against P5 and F5

Setup:
- d = 4, 40 tasks × 50 samples, each task a new region. 3 seeds.
- X2's ForkLACE modes fork / static / decay (γ = 0.95), unchanged.
- Accuracy is prequential, against the *current* noise-free mechanism.
- "After" = after the manipulation begins (task 20; task 10 for bursts and gradual).
- Fork delay is counted in blocks of 10 samples.

| scenario | true change | fork: contexts per output (truth) | fork: acc after (var0 / unaffected) | static | decay | notes |
|---|---|---|---|---|---|---|
| noise_jump 0.02 → 0.35 | none (reliability only) | 2–4 on **every** output (1) | 0.962 / 0.963 | 1.000 / 1.000 | 0.994 / 0.994 | 8–32 context switches per output; noise read as mechanism change |
| noise_bursts (1 corrupted block every 4th task) | none | 2–6 on every output (1) | 0.976 / 0.973 | 0.999 / 0.999 | 0.997 / 0.998 | 12–20 switches per output |
| partial f = 0.15 (4 of 27 cells of var0) | var0 changes partly | 1–2 for var0 (2) | changed cells **0.283**, unchanged 0.998 | changed 0.293 | changed **0.914** | a fork opens in 2/3 seeds (after 0 and 45 blocks) but is transient: exactly 2 assignment switches, away and back. Contradicting blocks keep flowing into the old context, so fork ≈ static, i.e. averaged |
| partial f = 0.4 (11 cells) | var0 changes partly | 2 for var0 (2) | changed 0.712, unchanged 0.977 | changed 0.185 | changed 0.886, unchanged 0.999 | fork after 0–7 blocks; the new context starts empty, so unchanged cells are relearned |
| gradual (1 cell per task for 27 tasks) | var0 drifts | 2–4 for var0 (chain of forks) | var0 0.795 (changed 0.648) | 0.590 | **0.920** | first fork only after 25–53 blocks |

[EMP-ours; per-seed rows and assignment churn in the JSON]

Reading:
1. **Reliability changes.**
   - A change in *observation reliability*, with no mechanism change, creates 1–5 extra contexts on every output.
     These contexts churn and cost accuracy.
   - Directive §15's first step ("check observation reliability") is missing from LACE.
   - This is not a corner case: label noise in CAM's outcome signals is exactly this kind of thing.
2. **Partial changes (f = 0.15).**
   - Below threshold, the contradicting samples in one block never beat log(n_κ/α) against an *empty* model. The
     changed cells are averaged, and their accuracy (0.28) equals static's.
   - Evidence does not accumulate across blocks, so this holds at any horizon.
   - A plain discounted learner gets 0.91.
3. **Larger partial changes (f = 0.4).** The fork does fire, but its empty new context pays for relearning the
   unchanged cells (X2's F5b). Overall var0 accuracy: fork 0.868 vs decay 0.953.
4. **Gradual drift.** It yields a delayed chain of forks. Decay dominates.
5. **Where ForkLACE wins.** Only on what Exp B measured: exact *recurrence* of a total change. These results do not
   refute P5 inside its stated conditions. They show that the conditions exclude most non-stationarity an agent will
   meet, and that a context count is not a mechanism count.

### 3.4 Structure learning beyond order k: synergistic and derived-variable mechanisms (`R2-CAUSAL_on_X2_structure_limits.py`) — against H2/E5

Setup:
- d = 10 ternary inputs plus a ternary action; uniform full-support inputs; 10% label noise.
- 40 tasks × 100 samples; test on 2,000 fresh samples against clean labels; 3 seeds.
- Learners: X2's code, unchanged.

| mechanism | lace (k=3) | lace_p (k=3 + promotion, ledger backfill) | lace4 (k=4 dictionary) | ridge1 (X2 DictRidge, order 1) | mlp_joint (X2 MLP) |
|---|---|---|---|---|---|
| parity: y = (x_p1+x_p2+x_p3+x_p4) mod 3 | 0.335 ± 0.002 | 0.335 ± 0.002 (0 promotions; MAP = empty group for 10/10 outputs) | **1.000** | 0.331 | 0.501 |
| count: y = 1[#{i∈S_j: x_i = 2} ≥ 3], \|S_j\| = 8 | 0.707 ± 0.006 | 0.756 ± 0.003 (10–11 promotions; MAP order 4; MAP ⊇ parents 0/30) | – | **1.000** | 0.999 |

[EMP-ours; per-seed rows in `.json`]

Reading:
- **Parity.** The information is in the data: the order-4 dictionary reaches 1.000 after 5 tasks. Yet greedy
  evidence-driven promotion never starts, because no proper subset of the parents carries evidence. The MAP group
  stays the empty group and "MAP + one variable" has nothing to extend.
- **X2's A2 success** relied on random tables, whose lower-order marginals are informative. That is the favourable
  case for greedy Bayesian-network search. This is a known limitation of greedy structure search on synergistic
  dependencies, not a LACE bug. It does, however, falsify the general reading of H2 ("promotion finds needed
  higher-order groups").
- **Count.** This is a derived variable that is *linear* in the order-1 one-hot features. LACE's single-group
  readout cannot represent it without a group of order 8. Promotion climbs to order 4 (0.756) and stops paying for
  itself. The additive ridge on 34 one-hot features is exact.
- **Implication for mechanism discovery.** LACE's notion of a mechanism (one conjunctive parent group) excludes
  additive structure, which is the most common kind of structure in physical and economic effect variables.
  X2 F9 names the additive readout as the robust alternative but leaves it untested at bounded cost.
- **Sanity note.** X2's MLP does not learn parity in this budget (0.50). The comparison that matters is lace_p vs
  lace4: same data, same evidence; only the search is greedy.

### 3.5 Causal identification with a correlated proxy (`R2-CAUSAL_on_X2_confound.py`) — X2 is SUPPORTED here

Setup:
- d = 6, X2's world.
- In training, a non-parent q copies a true parent p with probability ρ. Phase 1: 30 tasks. Phase 2: 10 tasks
  with x_q independent.
- Accuracy is measured on affected outputs under the confounded law ("obs") and under do(x_q) ("do").
- 3 seeds.

| ρ | phase 1: MAP uses proxy instead of parent | phase 1 acc obs / do | after 10 decorrelated tasks: MAP true | acc do | ForkLACE contexts after decorrelation |
|---|---|---|---|---|---|
| 0.8 | 0 / 7 outputs | 1.000 / 1.000 | 7 / 7 | 1.000 | no new forks |
| 0.95 | 0 / 7 | 1.000 / 1.000 | 7 / 7 | 1.000 | no new forks |
| 1.0 (unidentifiable) | 0.5, 1.0, 1.0 (seeds 0,1,2) | 1.000 / 0.76–0.80 | 7 / 7 | 1.000 | no new forks (one unrelated phase-1 fork, seed 2) |

[EMP-ours]

Reading:
- With 5–20% decorrelating samples, the Dirichlet evidence picks the causal parent every time.
- With a perfect proxy the structure is unidentifiable (any observational learner fails) and do-accuracy drops to
  ≈ 0.78.
- Once decorrelating data arrive, the correction is retroactive and complete. ForkLACE treats the shift in the input
  distribution as novelty, not contradiction, and does **not** fork.
- This **supports X2's F7 claim** and its novelty-vs-contradiction design in the favourable case of a *proxy of an
  observed parent*.
- The adversarial case is a hidden *common cause*. There the observational conditional differs from the
  interventional one, and no observational learner can tell them apart (§3.7). X2 does not claim otherwise.

### 3.6 Order invariance of ForkLACE (`R2-CAUSAL_on_X2_order.py`) — against T1 as applied to the forking learner

Setup:
- The same multiset of blocks (an A → B → A → B stream; d = 4, 40 tasks × 50 samples; total, block-aligned switches,
  i.e. X2's favourable conditions) is fed in forward, reversed and shuffled task order.
- Learners: plain LACE and ForkLACE. 3 seeds.

Results [EMP-ours]:
- Plain LACE: count tables are bitwise identical in every order. This reconfirms X2's T1.
- ForkLACE: the counts summed over contexts are identical (the multiset is the same), and in every order the two
  true regimes are each captured by a context that predicts them perfectly (best accuracy 1.000 for A and for B on
  every output).
- **But the partition differs.** The number of contexts per output differs from the forward run in 9 of 24
  (output × order) comparisons. Examples: seed 1 has [2,3,1,1] forward, [3,2,2,1] reversed and [2,2,1,1] shuffled.
  The extra contexts are 1–3-block spurious forks, including on outputs whose mechanism never changes (seed 0
  output 2, forward: contexts of 3 and 197 blocks).
- Where a context exists in one order and not in the other, the mismatch of context-conditional predictions reaches
  0.57–0.64 of probe inputs.

Reading:
- T1's guarantees (order invariance, "every state reproducible from the log", shard merge) do **not** carry over to
  the forking learner's belief about *what the mechanisms are*.
- In this easy regime the damage is confined to spurious contexts. Under the harder conditions of §3.1–3.3 the
  partition is where all the errors live.
- Shard merge is also undefined for ForkLACE. Contexts learned in two processes have no identity correspondence;
  merging them is the same clustering problem.
- Remedy: store assignments in the ledger and make re-partitioning an explicit, audited, offline step (e.g. Gibbs /
  split-merge over blocks, which the group structure makes cheap). Report its order sensitivity.

### 3.7 Hidden common cause: observational mechanism ≠ causal mechanism (mathematical counterexample)

The construction:
- Let h ~ Uniform{0,1,2} be unobserved. Let the observed input be x_q = h, and the output y = h. Let every other input
  be independent noise.
- Observationally, p(y | x) = 1[y = x_q]. LACE's evidence selects the group {q} (and its supersets) and predicts y
  perfectly.
- Under do(x_q = v), y stays h and is independent of v, so p(y | do(x_q)) is uniform. The learned "mechanism"
  predicts the intervention outcome with accuracy 1/3.
- A second world with y := x_q as a *causal* mechanism has exactly the same observational law. So no learner that
  sees only observational data can distinguish the two worlds [THM-ours, elementary].

Consequences:
- LACE's mechanism discovery is predictive association unless the data are interventional, or randomised as in
  X2's worlds.
- An agent that plans through a mechanism selected this way acts on a non-existent causal path.
- X2 states the limitation (§3). The review's point is that the words "mechanism discovery" and "causal world" in
  the proposal need this qualification attached.
- The empirical counterpart for the shared learner type (exact Bayesian per-variable models selected by evidence)
  is R2-CAUSAL_on_X3 §3.2. IMPL-W's finding is the same kind of evidence: observational edge AUROC 0.74 and do-R²
  0.33 with no gain from more data, against interventional AUROC 0.99 [EMP-ours IMPL-W, results/worlds/REPORT.md].

---

## 4. Most decisive discriminating experiment (pre-registrable)

**"Hidden mechanism library with partial, misaligned, noisy change" (E-B4 + E-B6 + E-B5 in one stream). The world is
generated by BENCH or IMPL-W, not by X2 and not by this reviewer.**

World:
- Factored discrete or quantised world with d ≥ 8 output variables.
- Each variable has a hidden library of M ∈ {2, 3, 5} versions. Versions differ on a fraction f ∈ {0.15, 0.4, 1.0}
  of cells.
- Some variables have synergistic or additive mechanisms (as in §3.4).
- Switches happen at Poisson times, never aligned with any learner's block size, as sparse shifts (1–2 variables).
- Label noise varies over time: 0.05 / 0.3, plus bursts.
- One input pair is confounded, plus one hidden common cause.
- 1,000 switches in total.

Learners, all at matched persistent-memory budget and with no task labels or boundaries:
- ForkLACE as specified;
- LACE plus per-output BOCPD/CUSUM with parent-inheriting contexts (the remedy X2 names in F5b);
- X3 VFML (per-variable versions);
- analytic RF ridge with discounting;
- MLP + reservoir replay (tuned on a dev seed);
- an oracle-version LACE (upper bound).

Pre-registered metrics:
- ARI and purity between learned contexts and true versions;
- learned/true count ratio;
- samples to 90% of asymptotic accuracy after a recurrence vs after a first exposure;
- accuracy on unchanged cells after a fork;
- contexts created on never-changing variables;
- accuracy under do() on the confounded pair;
- per-sample compute at switch 1,000.

Pre-registered success criterion for ForkLACE, required on ≥ 2 of 3 seeds:
- count ratio ≤ 1.5;
- purity ≥ 0.9;
- recurrence recovery ≤ 0.25 × first-exposure recovery;
- ≤ 0.1 spurious contexts per never-changing variable per 100 switches;
- prequential accuracy ≥ discounted ridge + 0.05 and ≥ replay-MLP + 0.05.

Refutation: any criterion failing at f ≤ 0.4 or noise 0.3.

Discrimination: the same stream ranks X2's per-block fork against X3's change-point-aware per-variable versions on
exactly the axes where §3.1–3.3 found them to differ.

---

## 5. What is genuinely worth adopting

- **The substrate: an append-only ledger plus a commutative integer-exact fold.** Use it for every *fixed* partition:
  order invariance, shard merge, exact retraction and bitwise restart come for free [EMP-ours X2, T1]. Any design
  with forks or versions should keep *assignments* in the ledger as well, so that partitions can be re-derived and
  audited (§3.6).
- **Dirichlet / BDe evidence as a retroactive structure score.** Structure is re-read from the counts, never
  re-optimised. My confound check (§3.5) found it correct and self-correcting when proxies are imperfect.
- **The novelty vs contradiction distinction.** A fresh hypothesis is compared on visited cells only, and
  novelty alone never forks: no fork on decorrelated inputs in §3.5.
- **The per-output factorisation of change**, also present in X3 (unaffected outputs untouched in Exp B).
- **Honest misspecification reporting** (A2), including the observation that joint equivalence ≠ no forgetting
  under misspecification.

Not to adopt as is:
- the single-group BMA readout as the *only* readout (§3.4);
- the memoryless per-block fork rule (§3.1–3.3). Replace it with a sequential change-point statistic with exact
  boundaries, as X3 does, plus an explicit noise / reliability hypothesis.

---

## 6. The 17 questions of DIRECTIVE Part 5 §10

1. **What exactly is preserved?**
   - The integer count tables N[κ, j, S, c, ·] of every instantiated cell, every context, every output, plus the
     append-only ledger when promotion is enabled.
   - Counts only ever grow, so every past observation is preserved exactly as evidence [THM-ours X2, T1].
   - Predictions are **not** preserved. They are recomputed from the counts and can change through the structure
     posterior (P4) or through context assignment.
2. **What is allowed to change?** Several things:
   - which group is MAP for each output (retroactively, by evidence);
   - BMA weights;
   - which context is active for each output (block by block);
   - the set of contexts (append-only);
   - promoted groups (sleep phase).
3. **Which guarantees are mathematical?**
   - T1 for a fixed partition (order invariance, merge, retraction).
   - T3 (lazy instantiation).
   - T4 (evidence is an exact function of the counts; the chain rule).
   - P4 (locality under a fixed structure).
   - T6 (a Fano capacity bound).
   - P5 is explicitly a heuristic (an expectation argument).
4. **Which are numerical approximations?**
   - The counts are exact integers.
   - The evidence and predictive are float64 `gammaln` sums. They are deterministic on one platform, but not bitwise
     across BLAS or ordering of reductions. They are reproducible, not exact, which X2 notes.
   - Prediction uses only the top-8 groups, an approximation of the BMA that X2 states.
5. **Which claims rely on privileged routing?**
   - None of LACE's results uses task identity.
   - ForkLACE uses no task labels. Its *successes* in Exp B rely on switch times aligned with block boundaries (every
     100 samples, W = 10), which is a mild privilege.
   - Misaligned switches: contexts 4.67 per affected output vs 3.17 aligned (truth 3), duplicates 0.83 vs 0.0
     (§3.1) [EMP-ours].
6. **What happens on unseen examples?**
   - Inside the dictionary's inductive bias it generalises compositionally to unseen joint configurations whose
     relevant sub-cells were seen [EMP-ours X2, E3].
   - Unseen *cells* get the prior.
   - Mechanisms outside the single-group class are not learned at all, even with ample data:
     - synergistic (parity) mechanisms stay at chance, 0.336, against 1.000 for the order-4 dictionary;
     - additive (count) mechanisms plateau at 0.707 / 0.756 with promotion, against 1.000 for one-hot ridge (§3.4)
       [EMP-ours].
7. **What happens under contradictory evidence?**
   - It forks a new, empty context per output when one block (W = 10) of contradiction beats log(n_κ/α).
   - Total contradiction forks within 1 block [EMP-ours X2].
   - Partial contradiction (15% of cells) is not versioned. In 2 of 3 seeds a transient one-context excursion
     occurs, then the old context absorbs the contradicting blocks. Changed-cell accuracy is 0.28, against 0.91 for a
     decay learner [EMP-ours, §3.3].
8. **What happens when a mechanism changes and later returns?**
   - With two disjoint versions and long segments it recalls the old context at 0.973 in the first 50 samples
     [EMP-ours X2].
   - With three partially overlapping versions and short segments it recalls 0.82 / 0.76 / 0.70 in the first 20
     samples (aligned / misaligned / noise 0.3) [EMP-ours, §3.1]. Context purity is 0.82 / 0.83 / 0.74.
9. **What happens when representations saturate?**
   - The dictionary is fixed; counts saturate in size and keep integrating evidence.
   - "Saturation" here means *misspecification*: the needed group order exceeds k. LACE then plateaus (A2: 0.669).
     Its measured forgetting rises to 13.7 pp worst because the MAP group oscillates [EMP-ours X2].
   - Promotion repairs this only along greedy evidence paths (§3.4).
10. **What happens under noisy observations?** The fork rule has no noise model:
    - Noise 0.3 makes outputs whose mechanism never changed fork: 2–5 contexts where the truth is 1 (§3.1).
    - A noise-rate jump (0.02 → 0.35) or label bursts on *stationary* mechanisms create 2–6 contexts per output and
      cost 2–4 accuracy points against static (§3.3) [EMP-ours].
11. **What happens after 1,000 or 10,000 task shifts?**
    - Untested by X2 (Exp B has 3 switches).
    - Per-sample cost grows linearly with the number of contexts. Contexts never merge, so spurious ones accumulate,
      e.g. 1.17 junk contexts per affected output per 60 tasks in the misaligned case [EMP-ours].
    - Fork thresholds grow as log(n_κ/α), so forks slow logarithmically [THM-ours X2, P5]. Contradictions that are
      sub-threshold within one block are never versioned, at any horizon.
12. **What happens when shared representations need to change?**
    - The dictionary never changes.
    - New variables need a frozen, versioned encoder release and a ledger backfill (§2.5). That is untested, and its
      cost is linear in history (F10).
13. **Real persistent-memory complexity:**
    - Counts: Σ over contexts and outputs of Σ_{|S|≤k} min(#cells(S), n) × K.
    - Candidate groups: C(V, ≤ k) per output per context. Every fork duplicates the full table for that output
      (`np.zeros((D.N, K))` per context in `lace_fork.py`).
    - Ledger: O(n) for promotion.
    - Capacity is examined in detail by R2-CAP.
14. **Active computation complexity:**
    - Per sample, O(G · d_out) count updates.
    - ForkLACE adds, per block and per output, O(#contexts · #touched features) evidence updates.
    - Prediction: O(G) cell indices plus a top-8 lookup per output.
    - Promotion: O(n) ledger reads per candidate (F10).
15. **Can it outperform simple replay?**
    - Yes on X2's in-dictionary worlds: sample efficiency of compositional transfer and retention [EMP-ours X2].
    - No on mechanisms outside its class: the count mechanism (MLP 0.999 vs LACE 0.707 / 0.756), and A2 before
      promotion (MLP-joint 0.981 vs 0.669) [EMP-ours; EMP-ours X2].
    - Not compared under change and recurrence with a *tuned* replay learner (X2 says its Exp B MLPs are untuned).
16. **Can it generalise to novel combinations?**
    - Yes for combinations of seen sub-configurations under low-order in-dictionary mechanisms [EMP-ours X2].
    - No for synergistic or additive-derived mechanisms (§3.4).
    - Novel combinations of *mechanism versions* across outputs work, because contexts are per output.
17. **Does it truly learn neural parameters?**
    - It learns parameters: Dirichlet posterior means. These form a fixed sparse two-layer network whose output
      weights are the CPTs.
    - They are not gradient-trained neural weights.
    - Parametric learning is real. The counts do influence predictions (bitwise reproducible after restart,
      [EMP-ours X2]).

---

## 7. Proposed KB entries

See `reviews/R2/R2-CAUSAL_KB_ENTRIES.md` (ids C-R2CAUSAL-n, Q-R2CAUSAL-n, D-R2CAUSAL-n). The X2-related entries are C-R2CAUSAL-1 … 5, Q-R2CAUSAL-1, 2 and D-R2CAUSAL-1.
