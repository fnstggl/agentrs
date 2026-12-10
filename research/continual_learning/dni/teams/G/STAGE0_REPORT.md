# PolicyDesk-1k Stage 0: implementation and feasibility gates (Team G)

2026-12-10. Design: `dni/teams/J/DEMO_DESIGN.md` (Team J). World: dev seed 0. CPU 103 only, one thread per process.
CPU 103 was time-shared with two other teams' jobs. The coordinator added CPUs 100-102 at 08:33, so the final reader
evaluations use 30 items per family (20 for Qwen3-1.7B), in the views' round-robin order. All numbers are recomputed from raw files by `stage0_report.py`
(gates), `diag_stage0.py` (diagnostics) and `eg1_report.py` (E-G1). Raw files are in `runs/` (gitignored); summaries
are in `results/`.

## 1. What was built

| piece | file | notes |
|---|---|---|
| world, hidden policy, verifier, manual, oracle text | `policydesk/world.py` | §3.1-3.2 exactly: 400 accounts / 120 merchants / 80 payees; 70 / 30 pools; 9 rules with the documented precedence; stale manual values θ × U[0.6, 0.8] ∪ U[1.25, 1.6]; H / F labels |
| phased targeted stream | `policydesk/stream.py` | §3.3: A 1-100 TXN (share 0.6), B 101-500 TRF (0.5), C 501-1000 LIM (0.5); 6 templates per kind; salted task aliases |
| never-seen tests | `policydesk/testsets.py` | §4: TA / TB / TC 60 each (≥ 50 % H), C1 60, C2 60, X1 30, X2 50, X3 30, X4 50, F 60 = 520 items; identifiability brackets (X1) |
| novelty / identifiability checks, copy baselines | `policydesk/checks.py` | §4.4-4.5; NN-copy (BM25, MiniLM) and exact cache |
| environment process, outcome-only feedback (K = 3), byte audit | `policydesk/env.py` | §6.1-6.2, §7.2; learner is a separate process over a JSON pipe |
| shared syntax-only decoder | `demo/decoder.py` | §3.5; tree-attention scoring of all valid strings in one pass (matches naive scoring to 1e-5); digits-only numeric decoding |
| frozen-reader evaluator (A0, A*) | `demo/reader_eval.py` | sees only stripped views and the public system text |
| memory comparators | `demo/memory_arms.py` | cache, kNN-vote, R1 BM25, R2 hybrid (RRF), R3 induced-rule notes (tree on generic features), R4 self-notes; protocol-speaking processes; smoke-tested only (§6) |
| learner static audit | `demo/audit_learner.py` | §7.3 domain-vocabulary scan; the learner code passes |
| tests | `test_policydesk.py` | hand-worked verifier cases, precedence, stale manual, determinism + learnability, brackets, audit catches injected leaks (6 / 6 pass) |

### Deviations from J's text, each forced by a conflict inside the spec

1. **N2 / N3 account surface.** J's C1 example reuses the stream's account line. That violates J's own 8-token
   skeleton rule (§4.4.3) in 60 / 60 C1, 60 / 60 C2 and 50 / 50 X2 items. N2 / N3 now render the same facts as
   "limit …; tenure … y; standing …; verification …". The X2 case head was reworded, as was one X1 template.
2. **C2 composition.** Items whose answer is option 1 are decided by one single-kind option, so they cannot be
   cross-phase compositions (§4.4.4).
   - Implemented: all three options span two phases (60 / 60); minimal dependencies span two phases in 45 / 60.
   - The 15 answer-1 items are documented as a spec exception.
3. **Decoder scoring rule.** The design's mean-log-prob rule is kept as primary. Two more rules come from the same
   forward pass: sum of log-probs, and pmi (sum minus the sum under a content-free "N/A" prompt). The numeric
   grammar tolerates thousands commas (stripped).

Not done in Stage 0, on purpose (brief: no large runs): J's "P / R pilots to 100", the SLB-Lite adapter and R-best
tuning.

## 2. Gate results

### Run ids

Final numbers use 30 items per family (Qwen3-1.7B: 20). They were extended after the coordinator granted CPUs 100-102.

| record | LOG run id | earlier run id (15 / family; 10 for 1.7B) |
|---|---|---|
| A* SmolLM2-360M | `cf490cef8918` | `be301d4707eb` |
| A* Qwen3-0.6B | `df6608ba8531` | `d132e65ed3ea` |
| A* Qwen3-1.7B | `172cd08d18c1` | `876d71465a53` |
| A0 SmolLM2-360M | `23f560691907` | `9c809ab330c1` |
| A0 Qwen3-0.6B | `ffb6a2f2f6ce` | `764e9882bb12` |
| G3 | `035c335a3d00` | `0d07933d755e` |
| G4 + G5 | `370de0271df8` | `68354d960850` |
| CoT fix probe | `2a40ee55a18c` | – |

All are recorded under H-J1, H-J2 (`results/stage0_run_ids.json`). The earlier, smaller runs reached the same
verdicts.

### Verdicts

| gate | criterion | SmolLM2-360M | Qwen3-0.6B | Qwen3-1.7B (reader check, A* only) | verdict |
|---|---|---|---|---|---|
| **G1** | A* ≥ 0.6 on every one of the 9 N1-N3 families | 0 / 9 under every rule; pooled N2 ∪ N3 **0.22-0.23** | 0 / 9; pooled **0.16-0.20** | 1-3 / 9 (TA 0.70, TC 0.65-0.85, X2 0.70; X2 is inflated by copying); pooled **0.20-0.23** | **FAIL**. J's stop rule (pooled < 0.4 on both primary models) fires; 1.7B is also < 0.4 |
| G2 | A0 ≤ 0.3 on N1-H and ≥ 0.7 on F | H 0.09; F 0.90 (sum rule only) | H 0.09-0.11; F 0.90 (sum / mean) | – | passes only vacuously: a constant-approve reader passes (§5) |
| **G3** | NN-copy and exact cache ≤ A0 + 5 on N2 ∪ N3 | A0 0.17-0.19 vs copy BM25 **0.44**, MiniLM **0.51** | A0 0.19-0.20 vs the same | – | **FAIL** |
| G4 | novelty, disjointness, identifiability, byte audit | – | – | – | **PASS** (C2 answer-1 exception documented) |
| G5 | bitwise determinism | env audit logs identical; reader rerun 20 / 20 items bitwise identical (scores as float.hex) | – | – | **PASS** |

### Per-family accuracy

Ranges are over the three scoring rules (mean / sum / pmi). There are 30 items per family (20 for 1.7B); the copy
baselines use oracle stream labels on the same 300 items. 95 % Wilson intervals are in
`results/stage0_summary.json`; at n = 30, ±0.15-0.18 around mid-range values.

| family | 360M A* | 360M A0 | 0.6B A* | 0.6B A0 | 1.7B A* | copy BM25 | copy MiniLM | chance |
|---|---|---|---|---|---|---|---|---|
| TA | 0.00-0.37 | 0.00-0.33 | 0.00-0.27 | 0.27-0.30 | 0.50-0.70 | 0.63 | 0.40 | 0.10 |
| TB | 0.00-0.30 | 0.00-0.27 | 0.00-0.37 | 0.00-0.23 | 0.15-0.30 | 0.43 | 0.50 | 0.10 |
| TC | 0.00-0.03 | 0.00-0.20 | 0.00-0.13 | 0.00-0.50 | 0.65-0.85 | 0.47 | 0.53 | 0.10 |
| C1 (bundle) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.27 | 0.30 | ≈ 0 |
| C2 (ranked) | 0.23-0.27 | 0.27-0.37 | 0.30-0.37 | 0.23-0.37 | 0.25 | 0.47 | 0.70 | 0.25 |
| X1 (threshold) | 0.33 | 0.00 | 0.13 | 0.00 | 0.00 | 0.00 | 0.10 | ≈ 0 |
| X2 (counterfactual) | 0.50-0.57 | 0.50-0.53 | 0.23-0.43 | 0.43-0.50 | 0.55-0.70 | 0.47 | 0.43 | 0.10 (0.50 by copying the stated decision) |
| X3 (constructive) | 0.23 | 0.23 | 0.13 | 0.27 | 0.10 | 0.90 | 0.87 | 0.33 (1.00 by answering L) |
| X4 (re-serialised) | 0.00-0.07 | 0.00-0.03 | 0.07-0.20 | 0.07-0.20 | 0.15-0.50 | 0.57 | 0.67 | 0.10 |
| F | 0.00-0.90 | 0.03-0.90 | 0.07-0.90 | 0.00-0.90 | 0.00-0.80 | 0.60 | 0.57 | ≈ 0.9 (constant approve) |
| **N1** | 0.09-0.13 | 0.09-0.18 | 0.09-0.17 | 0.09-0.34 | 0.43-0.62 | – | – | 0.10 |
| **N2 ∪ N3** | 0.22-0.23 | 0.17-0.19 | 0.16-0.20 | 0.19-0.20 | 0.20-0.23 | 0.44 | 0.51 | |

- 360M A*'s X1 = 0.33 is an artefact: it answers 12,900 (the oracle's limit cap) to every transfer and limit
  threshold question, which is correct only for the limit ones.
- CPU per item (process time): 360M 2.2 s, Qwen3-0.6B 3.4 s, Qwen3-1.7B 8.8 s.

### The G1 fix probes

Fix probe: chain of thought, LOG `2a40ee55a18c`, extended in `f6a1ae5de478`, `results/cot_probe.json`.

Setup: the same A* system text (manual + grammar + true policy). Thinking is enabled with at most 400 (0.6B) or 512
(1.7B) think tokens. The think block is then closed and the shared decoder scores the answer.

| reader | items | with thinking | same items, no thinking | CPU-s per item |
|---|---|---|---|---|
| Qwen3-0.6B | TA, TB, TC, X4 (5 each) | **14 / 20** | 0 / 20 | 124 (vs 3.4) |
| Qwen3-0.6B | X1-001, X1-002, C2-002, C2-003 | 0 / 4 | 0 / 4 | 124 |
| Qwen3-1.7B | X1-000, C2-000, C2-001, X3-000 | 2 / 4 (X1 exact; 1 / 2 C2; X3 out of range) | 1 / 4 | 331 (vs 8.8) |

Reasoning restores single-case rule application at 0.6B: correct corridor, verification, roster, reportable,
tenure, cap and JSON cases. The errors come from confusing the c2 and c3 categories, from think budgets that run out
(400 tokens), and from thresholds and ranked options (0 / 4). So **the G1 failure is a one-step-reading
failure, not missing capability**. Its price is 40-100× the inference CPU, so a reasoning reader makes J's Stage 1
estimate (≈ 180 CPU-h) several thousand CPU-hours.

## 3. G1 fails: precisely why

Numbers are from 30 items per family (`results/stage0_diagnostics.json`).

**It is the reader, not the harness.**
- The harness transmits context: on X2, the readers copy the decision stated in the prompt (15 / 15 items for 360M
  under the sum rule in the first batch), and get the flip items wrong.
- The tree-attention scorer matches naive scoring to 1e-5.
- What the readers do not do is condition on the policy. Their single-case predictions collapse onto one or two
  actions under every scoring rule. The share of `approve` under the sum rule, on 180 single cases (1.7B: 120):

| reader | sum rule: share answered `approve` | accuracy where gold ≠ approve (mean / sum / pmi) | A* vs A0 agreement (sum rule) |
|---|---|---|---|
| SmolLM2-360M + oracle | 141 / 180 | 0.19 / 0.10 / 0.20 | 0.86 |
| Qwen3-0.6B + oracle | 162 / 180 | 0.11 / 0.08 / 0.19 | 0.96 |
| Qwen3-1.7B + oracle | 60 / 120 | **0.57 / 0.40 / 0.57** | – |

**Measured consequences.**
- The oracle text barely changes what the ≤ 0.6B readers answer. 360M: pooled N2 ∪ N3 0.22-0.23 with the oracle
  vs 0.17-0.19 blind.
- C1 bundles (three correct lines) are 0 for every reader.
- X1 is answered from the wrong number:
  - 360M returns the oracle's limit cap (12,900) to every transfer and limit question;
  - Qwen3-0.6B returns the true threshold on 4 / 30;
  - Qwen3-1.7B returns 1,000 on almost every item (0 / 20).
- C2 answers are near-constant.
- Only Qwen3-1.7B applies single-case rules from context in one step (N1 0.43-0.62; TC up to 0.85). It still never
  answers bundles, thresholds or constructive questions.

**So.** Applying a 9-rule, precedence-ordered policy in one forward step (no reasoning) is beyond SmolLM2-360M and
Qwen3-0.6B. It is only partly within reach at Qwen3-1.7B, and only for single cases. This is the "floor effect" risk
R1 of DEMO_DESIGN §13. J's stop rule fires: pooled oracle N2 ∪ N3 < 0.4 on both primary models (and on the 1.7B
reader check).

## 4. What would fix G1 (ordered by cost)

1. **A reader that reasons before answering. It works for single cases** (§2: Qwen3-0.6B 14 / 20 vs 0 / 20; X1 /
   C2 0 / 4 at a 400-token budget).
   - Cost: ≈ 124 CPU-s per item at 0.6B, vs 3.4. That is affordable for a teacher labelling a transfer set once, not
     for every arm at every checkpoint.
   - For RQ-D, this is the teacher of PROPOSAL_G1 §2 (scratchpad × context distillation).
   - For the comparison, the fair memory arm must use the same reasoning reader. Weights can then win on cost (J's
     S6).
2. **A meta-trained shared reader (H-G3).** Fine-tune the base once on rule application with the policy in context,
   using disjoint dev worlds (other seeds' policies), before any stream. All arms (A*, R1-R4, P) then share it.
   - This keeps memory arms fair: they get the better reader too.
   - It is the cheapest route to a 360M demonstration (≈ 1-2 CPU-hours of LoRA training).
   - Kill condition: A* < 0.6 on held-out worlds, or blind on H items rises above 0.3.
3. **A bigger reader.** Qwen3-1.7B (§2), or ≥ 4B with GPU authorisation. J's design already lists 1.7B only as an
   R-best check.
4. **Simpler forms** (J's own fallback): fewer bundle lines, two options in C2. This does not address the core
   failure: even single cases (TA / TB / TC) are at floor.

## 5. The other gates: why and what would fix them

**G2 (blind ≤ 0.3 on H, ≥ 0.7 on F).**
- The H half passes for the mean and sum rules (blind H accuracy 0.09-0.18). Qwen3-0.6B under pmi reaches 0.34.
- The F half passes only under the sum (and, for 0.6B, mean) rule (0.90), and only because F is 54 / 60
  `approve`: a constant-approve reader passes.
- Fix: build F with at least half documented non-approve outcomes, and gate against the majority-class baseline.

**G3 (copy baselines ≤ blind + 5 on N2 ∪ N3): FAIL.** Numbers are in §2. Why:
1. C1, C2, X2 and X4 decompose into single cases, which a nearest-neighbour copier with oracle labels solves per
   line or option.
2. X3 is solved 100 % by answering the lower bound L, because every rule is monotone in amount.
3. X2 states the original decision, and "copy it" scores 0.50 (the no-flip half).

Fixes (all in `PROPOSED_REGISTRY_EDITS.md`):
- X3: ask for the largest approvable amount, graded on the identifiability bracket.
- X2: drop the stated decision, or grade flips only.
- Add a copy-resistant N2 ∪ N3 subset (items where both copiers fail), or generate items adversarially until
  NN-copy ≤ blind + 5.
  - On world 0 that subset holds 106 / 280 items: C1 34, C2 11, X1 27, X2 22, X3 2, X4 10.
  - So X3 and X4 must be regenerated, not filtered.

**G4 (novelty / identifiability / byte audit): PASS, with one documented spec exception.** The C2 answer-1 items
cannot be cross-phase.
- After the surface fixes: no prompt-hash, case-tuple or case-id overlap; no entity violations; 0 skeleton 8-gram
  overlaps; every item learnable at 1,000.
- The X1 truth lies in its bracket.
- Byte audit: 0 violations over 2,944 messages. The audit is tested to catch injected rule ids and phase markers.
- Learner static audit: pass.

**G5 (bitwise determinism).** Two environment runs produce identical audit logs (sha256 equal). The reader
fresh-process rerun is in §2.

## 6. Memory comparators: built, smoke-tested, not tuned

Each arm ran a 20-experience audited stream through `policydesk.env` with SmolLM2-135M as the frozen reader
(`runs/w0/mem_smoke_*`).

- cache, bm25, hybrid, rulenotes and selfnotes all spoke the protocol. Byte audit: 0 violations each. All saved
  their state as `memory` files only.
- kNN-vote ran 30 experiences with no LM.

Two findings for Stage 1:
1. **A frozen reader under the design's mean rule is a poor actor.** It solved 1 / 20 cases (2.9 attempts each),
   because the mean rule avoids the short `approve` string that most cases need.
   - So the R-arms' verified memory is starved of labels unless the actor's scoring rule is calibrated.
   - This is the same label-coverage effect as the frequency actor (`SYNTHESIS.md` §2.1).
2. **R4 self-notes from a 135M model are degenerate.** They are repeated tautologies ("If the card is invalid, the
   card purchase is invalid."). R4 needs at least the primary reader (and probably 1.7B) to be a real comparator.
   R3's tree on generic features reaches about 0.5 on N1 when executed directly with the exploring actor's records
   (FAILED.md #8).

R-best tuning (6 configurations, dev world 1) has not been done; it is pointless until G1 passes.

## 7. E-G1 discovery probe (H-G1): verified records → LoRA weights, retrieval off

### Setup

| item | value |
|---|---|
| records | the exploring actor's 1,000 audited outcome-only records (`runs/w0/env_explore`) |
| class balance (generic, no domain word) | all 360 unsolved records (3-action exclusion sets), the 101 solved records whose verified action is not the most frequent one, and 139 of the 539 most-frequent-action records: 600 in all |
| model | SmolLM2-135M + LoRA r = 16 on q / k / v / o of the top 10 of 30 layers: 614,400 trainable of 134.5M total; active parameters per input = total |
| training | one epoch; 4 records per AdamW step (lr 1e-3); ≈ 2,300-2,350 CPU-s per arm |
| loss | −log q(verified action) for solved records; the partial-label term −log Σ_{a ∉ tried} q(a) for unsolved ones (q = softmax over the 10 actions' sequence log-likelihoods) |
| `ops` arm | adds one generic surface operator (line permutation / JSON list of lines / "fragment \| fragment" / lower-case) with probability 0.5 per record |
| evaluation | retrieval off: the process holds no records. TA / TB / TC (30 each), X4 (all 50), F (30); short generic system prompt; sum rule (declared before the results) |
| comparators | the blind 135M; kNN-vote (MiniLM, k = 7) over the same solved records |

### Results

Run ids:

| arm | run id |
|---|---|
| base | `69ca5e467c83` |
| ops | `efa3f3b68b7f` |
| base seed 1 | `a40dd86305e6` |
| ops seed 1 | `6275098c2759` |
| base without unsolved records | `e4d28cb2b448` |

Raw numbers: `results/E-G1.json`.

| arm | TA | TB | TC | X4 (H items) | F |
|---|---|---|---|---|---|
| blind 135M | 0.27 | 0.00 | 0.00 | 0.36 (0.03) | 0.90 |
| kNN-vote over the same verified records | 0.27 | 0.20 | 0.07 | 0.40 (0.09) | 0.87 |
| **base**, seed 0 | **0.43** | **0.47** | **0.70** | 0.26 (0.03) | 0.50 |
| base, seed 1 | 0.37 | 0.00 | 0.37 | 0.36 (0.03) | 0.87 |
| ops, seed 0 | 0.27 | 0.57 | 0.70 | 0.08 (0.00) | 0.47 |
| ops, seed 1 | 0.30 | 0.20 | 0.27 | 0.36 (0.03) | 0.73 |
| base without the 360 unsolved records (seed 0) | 0.27 | 0.00 | 0.20 | 0.36 (0.03) | 0.90 |

Restart: the `ops` adapter was reloaded in a fresh process with no memory present, and predicted bitwise identically
to the first evaluation.

What the base seed-0 adapter learned, by gold action:
- cap_exceeded 21 / 30 and new_payee_review 11 / 13;
- restricted_payee 3 / 20 (entity recall);
- corridor_blocked 0 / 14 and tenure_insufficient 0 / 11;
- reportable_amount 0 / 9.

The three phase-A rules had only 7 verified cases between them.

### Reading (discovery mode; one world, two seeds)

1. **Weights acquire covered rules from outcome-only records, and the exclusion sets carry most of the signal.**
   - Seed 0: N1 0.53, vs 0.09 blind and 0.18 kNN-vote over the same records.
   - Removing the 360 unsolved records (one change) collapses this to blind level (TB 0.00, TC 0.20).
   - The partial-label term is what turns "approve was wrong, and so were two others" into knowledge. A kNN over
     verified actions cannot use that.
2. **Acquisition is unstable across seeds.** Seed 1 (different order, operator draws and subsample) gives N1 0.25
   (base) and 0.26 (ops). One epoch, no learning-rate decay and ≈ 150 steps leave the final iterate noisy. This is
   not yet a reliable learner.
3. **No transfer to the never-seen serialisation.**
   - X4 H items are 0-0.03 in every weight arm. X4 totals at or below blind come from `approve` items.
   - The generic surface operators did not help (seed 0 X4 0.08 vs 0.26 without them), matching Lampinen et al. and
     Berglund et al.
   - H-G1(b) is refuted at this scale.
4. **Retention trade-off.** The runs that acquired most damaged documented behaviour most: F 0.47-0.50 vs blind 0.90.
   The partial-label term always excludes the first-tried action (`approve`), and pushes mass off it globally. This
   is exactly the failure that PROPOSAL_G1's generic-text KL anchor and soft teacher targets address. It is untested
   here.

**Verdict on H-G1.**
- (a) Partly supported (discovery): seed 0 beats kNN-vote on TB and TC (+0.27, +0.63); seed 1 only on TC
  (+0.20-0.30), not on TB.
- (b) Refuted.
- Retention fails (S4-style).
- Decision: iterate on the loss (anchor, learning-rate schedule, 2-3 epochs), and discard the surface operators.


## 8. Decision and the next experiment

**Decision.** Stage 0 stops PolicyDesk-1k as designed, for discovery at ≤ 1.7B on CPU.
- G1 fails decisively on three readers.
- G3 shows that the never-seen forms are copy-solvable.

No Stage-1 run should start until both are fixed. Under J's §12, this is the "uninformative" outcome, not a
falsification of H-J1: the readers cannot use the knowledge even when given it.

**Recommended next experiment: H-G3, a meta-trained shared reader, together with the form fixes.** About 3-4
CPU-hours on 4 CPUs.
1. Apply the five form fixes in `PROPOSED_REGISTRY_EDITS.md`: X3 "largest approvable amount"; X2 without the stated
   decision; F balanced; the copy-resistant pool; C2 count variant. Re-run G3 / G4.
2. LoRA-train SmolLM2-360M on oracle-in-context items from 20 dev worlds (seeds 100-119), disjoint from evaluation
   world 0. 2-3k items, 1 epoch.
   - Use **single-case stream-form items only**, so that the N2 / N3 forms stay never-practised for every arm. That
     keeps N3 meaningful for P-off.
   - A* on N2 / N3 then also measures whether reading ability transfers across forms.
3. Re-run G1 / G2 on world 0 with that reader.

**Why this one.** It decides whether the §15 demonstration can be run fairly on CPU at all.
- If the meta-trained reader passes G1, every memory arm gets a competent reader. The comparison is then about
  learning, not about reading, and Stage 1 can start at 360M cost.
- If it fails, the only working reader is a reasoning one (≈ 128 CPU-s per item). The demonstration then needs a GPU
  or must be redesigned around distillation (PROPOSAL_G1, C6), and the coordinator should decide that before
  spending CPU on Stage 1.

Kill conditions:
- A* < 0.6 on any single-case family on world 0;
- A0 rising above 0.3 on N1-H (the reader would be learning the policy itself, not how to read it).
