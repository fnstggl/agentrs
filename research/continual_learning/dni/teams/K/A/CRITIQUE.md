# Critique of Team A — CRG / CRG-D (conformal region-gated growth)

**Verdict label: same-family critic** (PROTOCOLS §D; no operator-supplied external reviewer was used).
**Verdict: DROP CRG-D as an architecture line.** Two things are worth keeping: Prop. 3 as a theory note, and the
negative results on rotations and CIFAR. Overturn this only if objection 1's experiment shows CRG-D beating a
*recorded* router + experts baseline on some stream.

Evidence base:
- Team A's run JSONs, `dni/lab/LOG.jsonl` and code, read directly.
- Recomputation script `K/A/audit_a.py`, output in `audit_a.out`.
- Two critic-run controls on CPU 103, each under 2 minutes: `nc_route_control.py` (mix-50) and `nc_route_perm100.py`.
  - Outputs are in `*.out`.
  - Each is a single seed and is **not recorded in LOG.jsonl**: my brief limits writes to this folder.
  - The coordinator must recompute them before relaying them (§E.6).

---

## 1. Kill argument

The only element that separates CRG-D from an input-routed mixture of per-task experts (2016-2020 prior art, §2) is
the conformal certificate. On the evidence, that certificate does three things.

**(a) It is idle where CRG-D wins.** On permutation streams every recorded τ_k is a negative logit:
- perm-100 seed 0: τ from −3.14 to −0.67;
- the gate is fully open on 1.000 of new-task inputs.

So old and new tasks are perfectly separated, and *any* threshold would do. A nearest-centroid router does the same
job (my control):
- it stores **one mean image per task**, taken from the same 100 buffer images CRG-D keeps;
- it sends a test input to the nearest centroid;
- it routes 99.995 % (seed 0) and 99.990 % (seed 1) of perm-100 validation inputs to the correct task.

With one fresh column per task this is the "fresh ORACLE" system without the oracle:
- the implied score is about 0.865-0.875 (routing rate × own-column accuracy; **inferred, not run end to end** on
  perm-100), against CRG-D's 0.861;
- the router needs 0.31 MB of state against CRG-D's 7.85 MB buffer;
- it needs 0.08M routing parameters against about 2.5M of discriminator evaluation per input.

**(b) It causes the failure where it binds.** On mix-50 the same router plus fresh columns reaches **0.759**:

| system (mix-50) | final | permutations | rotations |
|---|---|---|---|
| nearest-centroid router + fresh columns | **0.759** | 0.865 | 0.653 |
| CRG-D v2 | 0.675 | 0.863 | 0.486 |

The router uses no discriminators, no laterals and 1/25 of the state. Rotations lose 0.17 *because* the certified
gate refuses to open:
- gate open on 0.185 of the new rotation inputs;
- 10 of 25 rotation tasks grew no column.

The accuracy the certificate gives up can be recovered from the input alone.

**(c) The certificate is not at the level claimed (§3 V1).**

What is left is a retention guarantee about inputs that are trivially routable. That does not justify a programme
slot next to replay + width (0.866 on mix-50), which wins every non-separable stream Team A ran.

---

## 2. Prior art

Each identifier below was checked against its arXiv abstract page. Expert Gate and SupSup were also read in full text
through ar5iv.

| mechanism in CRG | already in | id |
|---|---|---|
| one new expert per task; per-sample, label-free routing by an OOD score fitted per task; the new expert is initialised from the most related old one | **Expert Gate** (Aljundi, Chakravarty, Tuytelaars, CVPR 2017). Routing is a softmax over negative autoencoder reconstruction errors, "we load the expert model associated with the most confident autoencoder". | arXiv:1611.06194 |
| frozen columns plus read-only lateral connections to earlier columns | **Progressive Neural Networks** (Rusu et al. 2016) | arXiv:1606.04671 |
| task-free growth of experts with a generative gate; old experts shielded from new gradients | **CN-DPM** (Lee, Ha, Zhang, Kim, ICLR 2020) | arXiv:2001.00689 |
| class-incremental learning = within-task prediction × task-id prediction; task-id prediction ≡ OOD detection | **Kim, Xiao, Konishi, Ke, Liu** (NeurIPS 2022) | arXiv:2211.02633 |
| task-id prediction using the replay buffer as side information (CRG-D's "new vs old buffer" discriminator) | **TPL** (Lin et al., ICLR 2024) | arXiv:2309.15048 |
| permutation tasks are identifiable from one image | **SupSup** (Wortsman et al., NeurIPS 2020): "the task identity is inferred using a single image" over 2,500 PermutedMNIST tasks | arXiv:2006.14769 |
| split-conformal outlier thresholds with marginal validity | **Bates, Candès, Lei, Romano, Sesia** (Ann. Statist. 2023) | arXiv:2104.08279 |
| novelty-triggered adapters with a router (cited by Team A) | SEMA | arXiv:2403.18886 |

Further nearby work, checked from the abstract only:
- H2ST: hypothesis-test, task-level continual OOD detection, arXiv:2503.14832; abstract read, no stated type-I error
  guarantee.
- A conformal calibration-replay paper (arXiv:2604.23987); seen in search results only, so **UNVERIFIED**.

**Verdict: the mechanism is already done.** OOD-gated per-task expansion with label-free routing is Expert Gate (2016);
task-inference-by-OOD is Kim et al. (2022). Team A's SYNTHESIS calls LMC/SEMA "the closest prior art" and cites none of
the works in the table above.

**Verifiable delta, in one sentence:** a split-conformal threshold on a buffer-trained new-vs-old discriminator,
used as an exactly-zero mixture gate, gives a distribution-free bound on the expected forgetting averaged over old
tasks, summed over growth events. I found no named work with this combination.

The delta is narrow, and as implemented it is mis-stated (V1).

---

## 3. Validity audit

**V1. The certificate level is wrong.** *Verified by arithmetic and by the recorded τ.*
- In the "summable" schedule, α_k = 0.01·6/(π²k²) with m_k = 50k held-out points, so α_k < 1/(m_k+1) at **every**
  birth.
- `conformal_upper` then silently returns max(scores) + 1e−6 (alab.py:482). That threshold certifies 1/(m_k+1)
  per birth, not α_k.
- With the method's own union bound, the expected average-forgetting bound is (1/J)·Σ_k k/(50k+1) = **0.020**, for
  T = 50 and for T = 100. "Σα ≤ 0.01" and K2's "0.002 ≤ 0.01" state a level the code cannot deliver.
- At the stated level, split conformal would set τ = +∞, so the gate would never open and nothing would be learned.
- The schedule's numbers are therefore inert. v1 and v2 share τ for births 1-3, where both fall back to the max, and
  diverge at birth 4, where v1 switches to a quantile (6.93 vs 3.62).
- "Summable α fixed the leak" really means "thresholding at the maximum held-out score is more conservative".

**V2. Scope inflation: "the price is exactly the information bound".** *Not supported.*
- Prop. 3 is an inequality: lockout ≥ 1 − α − TV. No TV was estimated for any pair.
- Rotation tasks whose nearest earlier rotation is 30-180° away still got the gate open on only 0.327 of inputs.
- The label-free router recovers rotations to 0.653.
- So the lockout is the extreme-value threshold plus a weak discriminator (one hidden layer of 64 units, 50 images
  per old task), not information.
- "Information-theoretic … whenever the overlap is real" (SYNTHESIS §6) cannot be tested until "real overlap" is
  defined. **Returned for sharpening.**

**V3. Integrity 0.0 is a unit test, not evidence.**
- Prop. 1 is IEEE arithmetic; `run.py` checks that the code implements it.
- On v3 the "protected" set it checks averages 0.578 of inputs: 23 tasks are below 0.5, and 4 tasks have an empty
  protected set (0).
- K1's "0.0 in all runs" also contradicts §7.6, where the hybrid's integrity is 0.999.
- K1 should not count as a passed kill test.

**V4. "Forgetting 0.002 on unseen old inputs" is measured as claimed, with caveats.** *Verified.*
- Recomputed values match:
  - mix-50 v2: 0.0019 / 0.025 (final 0.6748; permutations 0.8632, rotations 0.4864);
  - perm-100 seed 0: 0.0021 / 0.025;
  - perm-100 seed 1: 0.0012 / 0.015.
- It is measured on `x_val`, which comes from MNIST-val. That pool is disjoint from the training pool that supplies
  the buffer and the fit data.
- Caveat: forgetting is read only at rows every 10 or 20 tasks.
- Caveat: there are 200 validation images per task, so the worst case of 0.025 is 5 images.
- Caveat: on rotations it is forgetting of a capability that was never acquired (acquisition 0.486 against fresh
  0.867).

**V5. Unfair or missing baselines.**
- The decisive baseline is absent: router + per-task experts at equal memory (§4).
- Tuning effort is asymmetric:
  - CRG-D got v0→v1→v2→v3 plus non-default settings (band_logit 0.5, disc_wd 0.1, disc_epochs 10), all chosen on
    mix-50 seed 0, the same stream it reports on;
  - replay was run once at defaults (lr 1e−3, 1:1 replay, 10 epochs).
- Equal *total* parameters (16.9M) on perm-100 was not run. At equal total parameters on mix-50, dense + replay wins
  (0.866 vs 0.675).
- The replay byte budget is matched correctly: 5,000 × 785 B = 3,925,000 B, equal to CRG-D's state.

**V6. Task identity at test time.**
- None is used: `predict` sees only x. *Verified.*
- Training is task-labelled: one discriminator per task, buffer slices per task, growth at task boundaries. "No task
  id" must be qualified as test-time only.

**V7. Dev-stream reuse.**
- The first 50 tasks of perm-100 seed 0 are *identical* to perm-50 seed 0 (verified). So perm-100 seed 0 is not
  independent of the perm-50 runs.
- Seed 1 is independent.

**V8. Phantom or unverifiable results.**
- All 32 run ids cited in the proposal exist exactly once in LOG.jsonl.
- §7.3's CIFAR gate-ceiling table (AUC 0.80-0.87, certified fractions) and §6.1's region_sep figures (64-96 %) have
  no saved output and no record. **I could not verify them.** The ceiling test also uses a single task pair (0 vs 1).
- The proposal gives PNN 12.6M parameters; the record has 16.73M total, and the laterals alone come to 12.25M.

**V9. Records cannot be tied to code.**
- Every Team A record carries `git.dirty: true`.
- The v1 and v2 runs (04:42-04:53) predate the current alab.py (05:12). v1's config has no `alpha_sched` key.

**Not verified:** V8's diagnostics; the v1 and v2 code as it was run; per-birth empirical coverage (it needs the
discriminators, which were not saved).

---

## 4. Simplest explanation

- **Permutations.** Two things suffice: (i) task identity is a near-deterministic function of the pixels (one centroid
  per task routes 99.99 % correctly), and (ii) one 90k-parameter expert per task (capacity and isolation).
  - K8's "0.861 vs dense 0.809" is the textbook result that isolated experts with correct routing beat one shared net
    when unrelated tasks exhaust capacity. The dense nets *acquire* better (0.892 vs 0.863) and lose only through
    forgetting (0.085).
  - The "certified 0.002" is the residual mis-routing of a perfect separator under a max threshold. 1 − protected
    fraction = 0.0078.
- **Rotations and CIFAR.** A conservative tail threshold sends new inputs to the old function. Replay plus width
  (memory and capacity) is the frontier.
- **Active compute.** About 2.5M of CRG-D's 2.9M "active" parameters are gate evaluation. The router needs 0.08M.

---

## 5. Ranked objections and the cheapest resolving experiment

1. **CRG-D is dominated by router + experts (kill).**
   - Run two systems through the run.py harness, with the full scorecard including forgetting, on mix-50 seed 0 and
     perm-100 seeds 0 and 1:
     - NC-route, the nearest-centroid router with fresh columns;
     - a linear task classifier trained on the same 100-image buffer.
   - Cost: about 3-6 CPU-min per stream.
   - Drop CRG-D if NC-route is ≥ CRG-D − 0.01 on perm-100 and > CRG-D on mix-50.
2. **The certificate is mis-stated (0.020, not 0.01).**
   - No compute: restate Prop. 2 with ε_k = max(α_k, 1/(m_k+1)), or return τ = +∞ when α_k < 1/(m_k+1).
   - Then about 5 CPU-min: save the discriminators and measure per-birth coverage on old `x_val` against 1/(m_k+1).
3. **"Information bound" is unsupported.**
   - For each rotation birth, estimate TV with a two-sample classifier trained on ample data, and plot gate-open
     against 1 − α − TV.
   - Cost: about 5 CPU-min.
4. **The conformal calibration is idle on separable streams.**
   - Rerun perm-100 v2 with a fixed τ = 0 logit.
   - Cost: about 10 CPU-min.
   - If forgetting stays ≤ 0.005, the certificate contributes nothing where CRG-D wins.
5. **Tuning asymmetry and the missing equal-total-parameters baseline.**
   - Give replay the same number of configurations (about 4: replay ratio, epochs, lr) on mix-50.
   - Run dense + replay at 8.4M on perm-50; this is cheaper than 16.9M on perm-100.
6. **Unverifiable diagnostics.** Rerun `diag/cifar_gate_ceiling.py` and `diag/region_sep.py` with saved outputs and
   LOG records, over more than one task pair.
7. **Integrity counted as a passed kill test.** Remove K1 from the kill-test table, or restate it as an implementation
   test. No compute.
8. **Records not tied to code.** Re-run v2 once from a clean commit and record the code hash.
