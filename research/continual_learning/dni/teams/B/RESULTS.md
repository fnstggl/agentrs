# Team B results — B1 / LCO: does a meta-learned consolidation operator transfer?

Discovery mode: validation splits only, dev seeds, CPU 49, one thread. Nothing here is confirmed.

- Code: `blab.py`, `run_meta.py`, `run_tune.py`, `run_test.py`.
- Raw data: `runs/test_main.json`, `runs/test_oracle.json`, `runs/meta_es2.json`.
- Tables: `runs/summary_main.txt`.
- LOG run ids: `runs/record_ids_main.json` (lab `LOG.jsonl`, team B).

## Setup in one table

| | meta-training (the only data the operator and the hand rules' hyperparameters were fitted on) | meta-test |
|---|---|---|
| stream family | permuted MNIST, 3-5 tasks | perm5 (in family), **perm20** (4× length), **rot10** (rotations), **mix20** (perm + rot, 4× length), **clipdil5** (CIFAR-100 superclass domain-incremental on frozen CLIP ViT-B/32 features: 20-way head, 512-d dense inputs, 9,000 examples / task), **clipcil10** (split CIFAR-100 class-incremental on CLIP features, 100-way head) |
| network | MLP 784-50-10 | MLP d-100-n (width 2×; for CLIP, other input and head) |
| protocol | 100 steps / task, batch 32, task boundaries given (to every method) | same |
| seeds | ES streams 10000+, tuning 1000-1005, meta-validation 9000-9003 | 0, 1, 2 |

**Methods (all with Adam moments).**
- **ft:** Adam fine-tune.
- **l2:** uniform pull to the anchor.
- **ewc:** online EWC on the same Fisher statistic LCO reads.
- **si:** Synaptic Intelligence.
- **er_eqbytes:** reservoir replay storing the same bytes as LCO's / EWC's extra per-parameter state. That is 12 B / param,
  i.e. 1,215 MNIST images or 600-720 CLIP vectors in fp16.
- **er100:** replay with 100 items.
- **lco:** the meta-learned operator.
- **lco_init:** the operator at φ₀ (not meta-trained).
- **lco_noomega_nopull:** LCO with its importance feature zeroed and its pull removed.

Hand-rule hyperparameters were tuned on the meta-training family by the same criterion as ES (anytime average
accuracy). Re-tuning on each test family ("oracle") is in §4.

**Architecture and cost.**
- **Parameters.** Every method trains the same network; nothing grows, and total = active parameters:
  - 79,510 for MNIST (784-100-10);
  - 53,320 for CLIP domain-incremental (512-100-20);
  - 61,400 for CLIP class-incremental (512-100-100).
- **LCO's own size.** 45 meta-parameters, frozen at deployment.
- **Persistent state beyond Adam.** 12 B / param (954 KB for MNIST) for LCO, EWC and SI; 4 B / param for l2; the
  buffer for er.
- **Compute.**
  - LCO costs about 4-5× Adam's CPU time per step in this implementation (elementwise per-parameter MLP).
  - er doubles the batch.
- **Retrieval.** All inference is parametric (retrieval disabled). Replay uses its buffer only for training; there is
  no retrieval-enabled arm in this study.

**Meta-training (es2).** 50 ES iterations × 8 antithetic pairs, 1,379 CPU-s. Meta-validation rose from 0.828 at φ₀
to 0.839 at iteration 10, and that best φ is the one tested.

## 1. In family, the meta-learned operator rediscovers tuned EWC

Anytime average accuracy, perm5, hidden 50, meta-validation seeds:

| arm | anytime |
|---|---|
| ft | 0.817 |
| l2 | 0.819 |
| si | 0.830 |
| ewc | 0.839 |
| **LCO** | **0.839** |
| LCO φ₀ | 0.828 |
| er, equal bytes | 0.846 |

**At test width (perm5, hidden 100, final average accuracy):** LCO 0.821 vs EWC 0.824. The paired difference is
−0.003, range [−0.007, +0.001].
- **Meta-learning did improve the operator:** LCO − LCO(φ₀) = +0.037 [+0.022, +0.063].
- **The width change did not hurt.**

**The learned rule** (η = 2.7e-3):
- **Plasticity gate:** 2σ(0.75 − 1.08 f4 + MLP residual).
  - Unimportant weights get a 1.36× larger step than Adam's.
  - Important weights are gated down.
- **Pull fraction:** exp(−5.6 + 1.17 f4).

That is, ES found "be more plastic than Adam where importance is low, protect where it is high." **The policy depends
entirely on its importance signal.** With f4 zeroed and the pull removed, perm5 final falls to 0.612, far below plain
fine-tune at 0.753 (LOG c311832faeae).

## 2. Out of family, it loses to the hand rules it rediscovered

Final average accuracy, mean ± sd over 3 seeds. The LCO − best-hand-rule difference is paired per seed, [min, max]:

| family (how far OOD) | ft | ewc | si | **lco** | lco φ₀ | er100 | er_eqbytes | LCO − best hand rule | LCO plasticity (EWC) |
|---|---|---|---|---|---|---|---|---|---|
| perm5 (in family, width 2×) | .753 | **.824** | .804 | .821 | .784 | .833 | .857 | −.003 vs EWC [−.007, +.001] | .989 (.975) |
| rot10 (new transform family) | .420 | **.570** | .547 | .517 | .465 | .570 | .753 | **−.053** vs EWC [−.083, −.007] | .982 (.917) |
| clipdil5 (new modality, head, width) | .728 | **.761** | .757 | .741 | .745 | .722 | .776 | **−.020** vs EWC [−.033, +.001] | .997 (.932) |
| perm20 (4× length) | .586 | .630 | **.630** | **.556** | .622 | .588 | .771 | **−.074** vs SI [−.121, −.028]; **−.030 vs ft** | .868 (.833); late .745 |
| mix20 (4× length + rotations) | .558 | **.646** | .638 | .595 | .611 | .577 | .749 | **−.051** vs EWC [−.065, −.036] | .929 (.854) |
| clipcil10 (class-incremental) | .082 | .092 | **.103** | .106 | .102 | .163 | .297 | +.003 vs SI (all archive-free rules at the floor) | .987 (.957) |

LOG ids for the LCO rows: perm5 fefd1e391ceb, rot10 b28c2ed0535c, clipdil5 937903a42cff, perm20 7abc52c9d440,
mix20 61fe325e4a6f, clipcil10 deb2291d20e4.

**Reading.**
1. **H-LO1 is refuted (discovery).** The pre-registered bar was ≥ +0.02 over the best meta-train-tuned hand rule on
   ≥ 2 of {perm20, rot10, clipdil5}. LCO is *below* it on all three (−0.074, −0.053, −0.020) and on mix20 (−0.051).
   This is outcome branch B (meta-overfitting) plus branch D (negative transfer: below plain fine-tune at 4× length).
   The same two hyperparameters that made EWC equal to LCO in family transfer *better* than LCO's 45 meta-learned
   ones.
2. **What transfers is acquisition; what fails is protection.**
   - On rot10, clipdil5 and clipcil10 LCO keeps plasticity at 0.98-1.00 of a fresh learner, where EWC is at
     0.92-0.96.
   - But LCO forgets almost like fine-tune: rot10 forgetting 0.364 vs EWC 0.251 vs ft 0.498; clipdil5 0.182 vs EWC
     0.085 vs ft 0.195.
   - This is the prediction of `SYNTHESIS.md` §3.2: "how to step" transfers, "how much to protect" is
     family-specific.
3. **At 4× the meta-training length even acquisition fails.**
   - perm20: plasticity 0.87, late plasticity 0.745 (φ₀: 0.97 / 0.96; ft: 0.98 / 0.97).
   - Two short-horizon artefacts contribute:
     - **A learned base step that is too large.** The ablation without importance runs at 1.36 × η = 3.7e-3
       effective and collapses alone (late 0.69). Oracle tuning of ft on perm20 likewise prefers lr 1e-3 over 2e-3.
     - **Importance gating that accumulates.** The iteration-50 φ (base gate ≈ 1.0, steeper gating) also collapses
       (late 0.687), just as EWC does (late 0.681). But it does so without EWC's retention: forgetting 0.196 vs
       0.101.
   - At 4× length LCO therefore gets the *worst of both*: EWC's plasticity loss with fine-tune-like forgetting.
   - The meta-objective over 3-5 tasks never pays this cumulative cost. It is the short-horizon bias that VeLO, Metz
     et al. 2020 and VSML also report.
4. **H-LO2 is supported (discovery): equal-bytes replay beats LCO on every family**, by +0.035 (perm5), +0.035
   (clipdil5), +0.154 (mix20), +0.191 (clipcil10), +0.215 (perm20) and +0.237 (rot10). It also beats every hand rule.
   Replay with 100 items (about 8 % of those bytes) still beats LCO on perm5, rot10, perm20 and clipcil10, and is
   below it on clipdil5 (−0.019) and mix20 (−0.018).
5. **H-LO3, mechanism (in family):** the importance-gated protection is load-bearing. The ablation costs 0.21-0.27
   final on the MNIST families. Out of family, the protection is what fails, so the operator's value lies entirely
   in a statistic whose meaning does not transfer (§3).

## 3. Why the protection fails out of family (mechanism diagnostic)

`diag_features.py` → `runs/diag_features.json`. After one task (hidden 100, seed 0), per family, it gives:
- the importance feature f4 = log(1 + Ω/mean Ω);
- the gate 2σ(a0 + a1 f4) and the pull κ it induces (without the MLP residual).

First-layer weights W1:

| family | f4 quantiles q10 / q50 / q90 / q99 | share f4 > 2 | gate q10 / q50 | CV(Ω) | share Ω = 0 |
|---|---|---|---|---|---|
| perm5 (meta-training family) | 0 / .05 / 1.52 / 2.26 | 2.9 % | **0.58** / 1.33 | 1.9 | 28 % |
| rot10 | 0 / .07 / 1.49 / 2.21 | 2.5 % | **0.59** / 1.32 | 1.8 | 24 % |
| clipdil5 | 0 / .19 / 0.66 / 1.74 | 0.7 % | **1.01** / 1.26 | 16.5 | 0 % |
| clipcil10 | 0 / .16 / 0.67 / 1.76 | 0.7 % | **1.01** / 1.28 | 16.5 | 0 % |

Two different failure mechanisms show up.

1. **Rotations: the same statistics, a different need.**
   - On rot10 the operator sees an importance distribution *indistinguishable* from its meta-training family, so it
     applies exactly the same protection.
   - But rotated tasks overlap in input space: interference runs through shared, off-diagonal curvature, and that
     protection is not enough. Forgetting is 0.364, vs EWC 0.251.
   - This is Remark B1-1 (`PROPOSAL_B1.md`) observed directly: identical per-parameter state, a different optimal
     update. No function of that state can be right for both families.
   - EWC transfers better here because its quadratic penalty's counter-force grows with the displacement the new task
     causes. LCO's learned protection is a fixed per-step gate and pull fraction.
2. **CLIP: "scale-free" is not "distribution-free".**
   - Dense CLIP inputs give a much heavier-tailed Fisher: CV 16.5 vs 1.9. Mean-normalisation then pushes almost
     every weight to f4 ≈ 0.
   - The learned threshold for protection (f4 ≳ 1.5) is reached by 0.7 % of first-layer weights instead of 3 %. The
     10th-percentile gate is 1.01 instead of 0.58.
   - So the operator protects almost nothing and runs at 1.3× Adam: clipdil5 forgetting 0.182 ≈ fine-tune's 0.195.
   - The feature was invariant to *scale*, as the learned-optimizer literature recommends. It was not invariant to the
     *shape* of the importance distribution, which is family-specific.

## 4. Oracle re-tuning of the hand rules on each test family

`run_tune.py <fam> 100 500 2 oracle oracle` → `runs/tune_oracle_<fam>_h100.json` (dev seeds 500-501), then
`run_test.py ... oracle` → `runs/test_oracle.json`. Final average accuracy (seeds 0-2):

| family | EWC meta-train-tuned → oracle (oracle hyperparameters) | SI → oracle | ft → oracle | er_eqbytes → oracle | LCO (transferred) |
|---|---|---|---|---|---|
| perm5 | .824 → .824 (same) | .804 → .804 | .753 → .739 | .857 → .857 | .821 |
| rot10 | .570 → .570 (**same**: lr 3e-3, λ 1e3) | .547 → .555 | .420 → .493 | .753 → .753 | .517 |
| clipdil5 | .761 → .771 (lr 2e-3) | .757 → .757 | .728 → .742 | .776 → .786 | .741 |
| perm20 | .630 → .674 (λ 1e2: 10× weaker for the 4× horizon) | .630 → .671 | .586 → .605 | .771 → .771 | .556 |
| mix20 | .646 → .646 (same) | .638 → .615 | .558 → .581 | .749 → .749 | .595 |
| clipcil10 | .092 → .123 | .103 → .093 | .082 → .087 | .297 → **.537** (lr 1e-3) | .106 |

**Reading.**
- The hand rules' *hyperparameters* transfer almost perfectly. EWC's meta-train-tuned values are the oracle values
  on perm5, rot10 and mix20. They lose 0.01 on clipdil5. Only the horizon shift moves them (perm20: +0.044 with a 10×
  weaker λ).
- So the hand rules lose at most 0.044 to re-tuning, while the learned operator loses 0.02-0.07 *relative to the
  non-re-tuned hand rules*.
- **The learned operator's transfer loss is several times the hand rule's.**
- One baseline caveat: replay's meta-train-tuned learning rate (5e-3) was badly wrong for class-incremental CIFAR.
  Re-tuned (1e-3) it reaches 0.537 vs 0.297. Even the "killer" baseline in the main table was under-tuned there; the
  replay − LCO gap is a lower bound.

## 5. Robustness: a different φ with the same in-family score, and an operator meta-trained on rotations

### 5a. Iteration-50 φ of the same ES run

Meta-validation was 0.838 vs 0.839, with a steeper gate (a1 −2.26 vs −1.08) and base gate ≈ 1.0. Arm `lco_it50` in
`runs/test_main.json`. Final average accuracy:

| family | lco_it50 | lco (iteration 10) | EWC | it50 − EWC [min, max] |
|---|---|---|---|---|
| perm5 | .814 | .821 | .824 | −.011 [−.018, −.004] |
| rot10 | .527 | .517 | .570 | −.043 [−.050, −.035] |
| clipdil5 | .756 | .741 | .761 | −.005 [−.026, +.020] |
| perm20 | .527 | .556 | .630 | −.103 [−.115, −.091] |
| mix20 | .604 | .595 | .646 | −.042 [−.047, −.033] |
| clipcil10 | .103 | .106 | .092 | +.011 (floor) |

**The conclusion does not depend on which φ was selected.**
- Two φ with the same in-family score differ by up to ±0.03 out of family. That is underspecification: meta-
  validation in family does not identify the out-of-family behaviour.
- Neither φ beats EWC on a held-out family.

### 5b. An operator meta-trained on rotations (the oracle operator)

**Run.** `run_meta.py es3rot 30 8 0.02 0.02 ln(2e-3) 7.5 rot`, 760 CPU-s. The same ES and features as es2, but the
meta-training streams are rotations (3-5 tasks).
- Meta-validation (rot5, hidden 50): 0.674 → **0.719** at iteration 10 (the φ tested).
- It learned a different policy from the permutation operator:
  - a strong importance-scaled *pull* (c0 −4.7, c1 2.05);
  - almost no gating (a1 −0.16);
  - η 3.4e-3.

**In-family reference on its meta-validation streams** (`runs/metaval_baselines_es3rot.json`; hand rules keep their
permutation-tuned hyperparameters):

| arm | anytime |
|---|---|
| ft | .637 |
| si | .709 |
| perm-trained LCO | .708 |
| **rot-trained LCO** | **.719** |
| **EWC** | **.723** |
| er100 | .725 |
| er, equal bytes | .791 |

**Meta-test.** Final average accuracy (seeds 0-2); arm `lco_rottrained`; LOG 625775e1d082, 2f6905cddecb,
7f12f7c5d7c8, 8d382deb74d0, 8e1aea1cc1b4:

| family | rot-trained LCO | perm-trained LCO | EWC | rot-trained − EWC [min, max] | rot-trained plasticity / late |
|---|---|---|---|---|---|
| rot10 (its own family, 2× length, 2× width) | **.576** | .517 | .570 | +.007 [−.024, +.057] | .906 / .853 |
| clipdil5 | .753 | .741 | .761 | −.007 [−.026, +.018] | .976 / .971 |
| perm5 (reverse transfer) | .785 | .821 | .824 | **−.039** [−.050, −.031] | .929 / .814 |
| mix20 (4× length) | .554 | .595 | .646 | **−.092** [−.096, −.088] | .770 / .691 |
| perm20 (4× length, other family) | .439 | .556 | .630 | **−.190** [−.207, −.170] | .649 / .455 |

**Reading.** The result is symmetric, and it is the cleanest evidence of the study.
- **A learned operator matches tuned EWC in the family it was meta-trained on.** Two independent cases:
  - permutations: 0.821 vs 0.824;
  - rotations: 0.576 vs 0.570.
- **It loses to EWC when moved to the other family, in either direction:**
  - perm-trained on rotations: −0.053;
  - rot-trained on permutations: −0.039.
- **Both collapse at 4× length.** The rot-trained operator's late plasticity on perm20 is 0.455.
- **The two operators learned different protection policies**, gating (permutations) vs pulling (rotations), for the
  same per-parameter statistics.
- Meanwhile EWC's two hyperparameters, tuned once on permutations, are already the rotation oracle (§4).

The learned operator is a family-specific *fit*, not a transferable *rule*.
