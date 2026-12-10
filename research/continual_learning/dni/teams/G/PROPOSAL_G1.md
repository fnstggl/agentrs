# PROPOSAL G1: Verified-Hypothesis Distillation (VHD)

An experience → training-signal pipeline for PolicyDesk.

Team G, 2026-12-10. Status: proposal plus one discovery probe (E-G1, §8). Evidence base: `SYNTHESIS.md`. Stage-0
facts it must respect: `STAGE0_REPORT.md`.

Target (H-J1 / DEMO_DESIGN §10, S1): with retrieval **off**, beat the best of four tuned memory systems by ≥ 10
points on never-seen compositions and task forms (N2 ∪ N3), keep general capability within 1.5 points, and restart
bitwise.

## 1. Idea

A verdict stream never states the hidden rule. Every published method that writes generalisable knowledge into weights
first has the knowledge stated in a context:
- a passage (SEAL);
- a definition (Padmanabhan et al.);
- instructions (Snell et al.);
- a demonstration (SDFT).

It then distils "model + context" into "model alone" over many generated queries.

VHD supplies the missing first step:
1. **Induce** a hypothesis from the verified records. The hypothesis must reproduce every verified action and avoid
   every verified-wrong one.
2. **Distil** the hypothesis's judgements into weights over a transfer set built by generic operators. The transfer
   set deliberately includes composed and re-serialised inputs.

The experience store and the hypothesis are training-time memory only. They are deleted before retrieval-off
evaluation.

Where it can beat memory:
- the student is trained to apply **all** rules **at once** under **several surfaces**, which is what the frozen
  memory reader must do in context;
- below the scale where readers apply rules in context (Stage-0 G1: ≤ 0.6B fails), this is the only route by which
  the knowledge is usable at all.

Where it should not beat memory:
- stating a threshold (X1);
- inverting the policy (X3);
- recalling entity lists (H4 payees).

Those are reported as expected losses.

## 2. Mathematical formulation

### Records

After n experiences the environment has given records r_i = (x_i, Y_i⁻, y_i⁺), where:
- x_i is the case text;
- Y_i⁻ is the set of verified-wrong actions;
- y_i⁺ is the verified action, or ∅ if the case was unsolved after K = 3 attempts.

Let A be the set of valid actions (|A| = 10).

### Hypothesis ensemble (memory, training-time only)

Fit an inducer I to the records. Example: the R3 inducer (depth ≤ 6 decision tree on generic token-presence and
number-after-token features).

Fit M bootstrap replicas h_1 … h_M, each subject to the verification constraint on its training replica:

  h(x_i) = y_i⁺ if solved,   h(x_i) ∉ Y_i⁻ if unsolved.

The teacher distribution on any input t is the ensemble vote, smoothed:

  q_H(a | t) = (ε + #{m : h_m(t) = a}) / (|A| ε + M).

**Alternative teacher (reasoning reader).** The base LM with the verbalised hypothesis in context *and chain of
thought*:

  q_H(a | t) = p_0(a | notes(H), t, think)

Stage 0 shows a reasoning reader exists at 0.6B: thinking Qwen3-0.6B with the true policy in context scores 14 / 20
on single cases, vs 0 / 20 without thinking (0 / 4 on thresholds and ranked options). It costs ≈ 124 CPU-s per
query, paid only on transfer queries at
consolidation time. Distilling it into a no-thinking student is scratchpad distillation (Snell et al.: a 60M
student matched its scratchpad teacher).

### Student

Base LM p_0 plus a persistent adapter Δ (LoRA, r = 16 on attention and MLP projections). The adapter is the only
`weights` file.

For an input t the student's action distribution is the softmax over A of sequence log-likelihoods:

  q_θ(a | t) = softmax_a Σ_k log p_θ(a_k | t, a_<k).

This is what E-G1 implements, in one forward pass with a tree mask. Numeric answers (X1 / X3) are decoded by the
shared grammar-constrained decoder.

### Transfer set (built from records by generic operators; no domain vocabulary)

O = S ∪ R ∪ B ∪ C:

| operator | what it does | label source |
|---|---|---|
| S, surface | permute lines; JSON list of lines; "fragment \| fragment"; lower-case. Changes form, never content | the record's own verified label (free) |
| R, recombination | replace line j of record i by line j of record k (same line count). New attribute combinations | q_H |
| B, bundle | concatenate the first lines of 2-3 records under one header; one target per line | per-line q_H (or verified labels) |
| C, counterfactual | replace one number in a record by a number drawn from the same slot of another record. Moves cases across thresholds | q_H |

### Loss for one consolidation step

  L(θ) = Σ_{solved i} −log q_θ(y_i⁺ | x_i)                                  (keep-correct; STaR / ReST-EM)
       + Σ_{unsolved i} −log Σ_{a ∉ Y_i⁻} q_θ(a | x_i)                       (partial-label likelihood; bounded)
       + β Σ_{t ∈ T} KL( q_H(· | t) ‖ q_θ(· | t) )                           (soft distillation; GKD λ = 0)
       + γ Σ_{g ∈ G} KL( p_0(· | g) ‖ p_θ(· | g) )                           (retention anchor on generic text)

- The KL in the third term is exact over A: no sampling is needed for single-step items.
- G is generic text (Team F's G2 probe set). Its anchor term implements RL's Razor's lever: minimal KL to the base on
  the training inputs.

### Schedule

- Every 10 experiences (`end_block`): a few incremental steps on the new records plus a fresh transfer sample. This is
  generative replay from H, not stored episodes.
- Every 100 experiences: a **restart from base**. Re-initialise Δ and re-distil from the whole store and the current
  H (ReST-EM). Restarting bounds the cumulative drift, so phase-A knowledge is re-taught from the store rather than
  protected by luck.

### Persistent state (`save()`)

| file | class | deleted for P-off? |
|---|---|---|
| Δ (adapter) | `weights` | no |
| records | `memory` | yes |
| ensemble H | `memory` | yes |
| transfer cache | `memory` | yes |

## 3. Protected unit and dependency closure

**Protected:** the base weights θ₀. They are frozen; the adapter is additive and can be removed to restore the base
exactly (bitwise).

**Not protected:**
- Δ is rebuilt at each restart, and is the only thing that carries learned knowledge.
- Every adapter-touched module (all layers) shifts every computation. Retention of general capability is therefore
  measured (G1-G3 probes, S4), not guaranteed.
- The only structural guarantees are:
  - removability (θ₀ intact);
  - the cumulative re-distillation, which makes phase-A forgetting a function of the store and H, not of the order in
    which phases arrived.

**Dependency closure of a decision:** θ₀ + Δ. At P-off the store and H are absent; their influence survives only
through Δ.

## 4. Implementation strategy (within `dni/teams/G/`; learner code passes `demo/audit_learner.py`)

| piece | status |
|---|---|
| verified-record loss (keep-correct + partial-label), LoRA, tree-mask scoring | **done** (`demo/ft_learner.py`, used in E-G1) |
| surface operators S | **done** (E-G1 variant `ops`) |
| inducer I (generic features + bootstrap trees) | to do: reuse the R3 inducer the R-arms need anyway (DEMO_DESIGN §5) |
| operators R, B, C | to do: generic line and number manipulation (audited: no field names) |
| soft distillation term, generic-text anchor | to do |
| end_block / restart schedule; `save` / `load` with weights / memory split | to do: the stub learner already speaks the protocol (`demo/learner_stub.py`) |

**CPU budget (measured, SmolLM2-135M on CPU 103).**
- E-G1 cost per record step is reported in `results/E-G1.json`.
- For 360M, scale by J's measured LoRA fwd + bwd of 4.6 s per 320 tokens.
- One full 1,000-experience VHD run at 360M with a 2× transfer set is ≈ 6-8 CPU-hours.

## 5. Anticipated failure modes

1. **The teacher is wrong where it matters.**
   - The tree's features are surface tokens, so q_H is unreliable on recombined or counterfactual inputs far from the
     records.
   - The student then compiles the teacher's errors.
   - Detect it: score H itself on the test families where it can be executed (H-direct). P-off must not trail
     H-direct.
2. **Compilation confound.** VHD beats R-best only because the frozen reader cannot read notes (G1 fail). Guard: R-best
   with a Qwen3-1.7B reader (J's R2), and report "learned 360M ≈ frozen 1.7B + memory" as a cost result if so.
3. **Form exposure** (J's F3). Gains on C1 appear only because operator B produces bundles. Guard: leave-one-form-out
   (§6, T2).
4. **Copy-solvable tests** (Stage-0 G3 fail). A nearest-neighbour copier solves ≈ 0.4-0.5 of N2 ∪ N3. Gains on such
   items are not intelligence beyond memory. Guard: report the copy-resistant subset separately (§6, T4).
5. **Retention.** LoRA on all projections with lr 1e-3 can move G1 probes by more than 1.5 points. The restart
   schedule bounds the drift per restart, not within one.
6. **Signal at 135M / 360M.** The student may not acquire even N1 from about 650 verified records. This is E-G1's
   question. If it fails there, VHD at this scale is dead before any comparison.

## 6. Decisive tests that could kill it

| id | test | kill condition |
|---|---|---|
| T1 (E-G1, run) | 135M learns N1 from verified records (retrieval off) vs kNN-vote / NN-copy on the same records | P-off N1 ≤ kNN-vote N1 → weights do not even match a copier on seen-rule instances at this scale |
| T2 | leave-one-form-out: VHD with O \ {B} vs O on C1; O \ {C} vs O on X2; S-only vs none on X4 | the C1 gain exists only with B → the "novel composition" claim is form exposure |
| T3 | compilation control: R-best with a Qwen3-1.7B reader on the same memory | frozen 1.7B + R-best ≥ P-off(360M) on N2 ∪ N3 → a cost result, not an intelligence result |
| T4 | copy-resistant subset: N2 ∪ N3 items where both NN-copy baselines fail (computed per world from oracle stream labels) | Δ_off on this subset ≤ 0 → weights win only where copying already works |
| T5 | W / S / Z controls (DEMO_DESIGN §5) on VHD | any control within 10 points of P-off on N2 ∪ N3 → exposure artefact (F3) |
| T6 | student vs teacher: P-off vs H-direct on single-case forms (N1, X2, X4) | P-off < H-direct − 5 everywhere → the LM only adds lossy compilation; keep the symbolic memory |

## 7. Why it differs from the B1 placeholder (FT + replay)

B1 trains on verified successes with unlikelihood and replays raw records 1 : 3. It never sees:
- a hypothesis;
- a composed input;
- a re-serialised input.

By the synthesis (Balesni; Wang; Lampinen), B1 should generalise to N1 and to thresholds, but not to C1 or X4 beyond
what copying gives. VHD's claim (S9) is exactly the difference on N2 ∪ N3 between B1 and VHD.

## 8. Discovery probe E-G1 (run on CPU 103 after the gates)

**Hypothesis H-G1** (proposed). From outcome-only records of a 1,000-case PolicyDesk stream:
- SmolLM2-135M with a LoRA adapter (retrieval off) acquires single-case decisions (N1) above its blind reset and at
  least as well as a kNN-vote over the same verified records;
- adding generic surface operators (S) raises accuracy on the never-seen JSON / renamed-key form (X4) relative to no
  operators.

**Design.**
- Records come from the audited environment run with an LM-free exploring actor: the most frequent verified action
  first, then two random untried actions (`runs/w0/env_explore/records.jsonl`).
  - 640 solved, of which only 101 are hidden-rule cases; 360 unsolved with 3-action exclusion sets; outcome-only.
  - The plain frequency learner's records (`env_run1`) verified no hidden-rule case at all, so they cannot teach
    anything beyond approve / restricted_payee / account_standing.
- Two arms, one change between them:
  - `base`: keep-correct + partial-label;
  - `ops`: the same plus one random S-operator copy per record.
- One epoch each, LoRA r = 16 on the attention projections of the top 10 of 30 layers, 4 records per step. (A full
  forward + backward of a 135M model on one ≈ 200-token record costs ≈ 5 CPU-s on the shared core.)
- Evaluation on TA / TB / TC / X4 / F (single-case families) with the shared decoder and the grammar-only system
  text.
- Baselines: the blind 135M with the same prompt; kNN-vote (MiniLM, k = 7) over solved records.

**Results** (`STAGE0_REPORT.md` §7, `results/E-G1.json`; LOG 69ca5e467c83, efa3f3b68b7f, a40dd86305e6,
6275098c2759, e4d28cb2b448):
- T1 passes for one seed only: seed 0 N1 0.53 vs kNN-vote 0.18 and blind 0.09; seed 1 0.25.
- The partial-label term carries the signal: without the unsolved records, acquisition collapses to blind.
- No X4 transfer in any arm (hidden-rule items 0-0.03), and surface operators do not help.
- Documented behaviour (F) drops 0.90 → 0.47-0.50 in the runs that learn most.

Consequences for VHD:
1. keep the partial-label term;
2. add the generic-text KL anchor and soft teacher targets, a learning-rate schedule and 2-3 epochs;
3. drop the S operators as a form-transfer device. Form transfer must come from teacher-labelled transfer inputs in
   new forms (R / B / C operators), or not at all; T2 decides.
