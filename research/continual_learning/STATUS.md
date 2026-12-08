# CLR status (resume here)

Updated by the coordinator. Round structure follows DIRECTIVE Part 2 §3.

## Round 1 — independent discovery (launched 2026-12-08 ~10:00 UTC)

| team | brief | writes | state |
|---|---|---|---|
| AUDIT-1 | CAM Live learning stack, checkpoints, prior CL experiments, integration point | audit/CAM_LIVE_AUDIT.md | running |
| AUDIT-2 | Superlearner, CAM2, agentrs, Crucible 5/6 learners; Stage-8 recipe | audit/OTHER_LEARNERS_AUDIT.md, audit/crucible_for_stage8.md | running |
| LIT-A | foundations, theory, analytic/Bayesian/kernel CL | lit/A_*.md, kb/papers_A.jsonl | running |
| LIT-B | preservation, projection, replay, LLM continual pre-training, biology | lit/B_*.md, kb/papers_B.jsonl | running |
| LIT-C | modular/expansion, plasticity, continual RL, world models, causal | lit/C_*.md, kb/papers_C.jsonl | running |
| LIT-D | LLM CL, test-time/nested learning, unconventional | lit/D_*.md, kb/papers_D.jsonl | running |
| LIT-E | superposition, memory layers/PKM (facebookresearch/memory), capacity bounds, ICL citation graph | lit/E_*.md, lit/ICL_citations.md | running |
| THEORY | first-principles theory of forgetting, impossibility, Adam projection, expandable analytic | theory/FORGETTING_THEORY.md | running |
| ICL-MATH | Ideal Continual Learner: full proofs, 10 extension questions | theory/ICL/ | running |
| ICL-IMPL | reproduce ICL §3.1.2/§3.2.2, null-space learning, rank-driven expansion | src/clr/icl/, results/icl/ | running |
| ARCH-X1 | independent: learning operator / parametrisation | proposals/X1/ | running |
| ARCH-X2 | independent: unconventional memory / math | proposals/X2/ | running |
| ARCH-X3 | independent: causal mechanisms for an acting agent | proposals/X3/ | running |
| ARCH-H1 | high-dim fixed-size analytic memory (4k-65k features), storage wall, capacity | proposals/H1/ | running |
| ARCH-H2 | sparse slot memory with protected slots + multi-timescale | proposals/H2/ | running |
| ARCH-H3 | exact layer-wise null-space nets + controlled superposition | proposals/H3/ | running |
| RET-G | retention invariants, 12-nines definition, verifier, determinism | theory/RETENTION_GUARANTEES.md, src/clr/verify.py | DONE e75031933 (20 tests; coordinator rerun 20/20) |
| IMPL-N | neural baselines (FT, replay, DER++, EWC, SI, A-GEM, GEM, OGD, GPM, PNN, experts, CBP, ReDo) | src/clr/neural*.py | running |
| IMPL-W | causal-world benchmark (stages 5-6, 9) + online-world-model CRL reproduction | src/clr/worlds.py | running |

Coordinator: framework src/clr/{core,metrics,analytic,streams}.py, tests/test_analytic.py (11 pass), E-A1.

## Next rounds (planned)
- Round 2 cross-examination: each proposal reviewed by two other teams + THEORY; disagreements → kb/disagreements.md.
- Round 3 synthesis; Round 4 adversarial review (separate agents, no implementers); Round 5 decisive experiments
  (registered in experiments/ before running; independent evaluator reruns); Round 6 revision.

## Compute ledger
CPU lane 48-55,96-103 (16 logical CPUs, shared by all teams, ≤2 threads/process). No GPU used.

## Findings accepted so far (with evidence)
- RET-G Thm 3 [THM-ours, EMP-ours results/retention/examples.json]: exact joint-equivalence (analytic ridge) does NOT
  imply per-task output retention when capacity is shared; consistent with the coordinator's smoke observation.
- RET-G determinism [EMP-ours results/retention/DETERMINISM.md]: thread count changes LAPACK solves (≤6.1e-15) ⇒
  frozen analytic modules must store W, not re-solve; environment must be pinned for bitwise retention.
- 12 nines cannot be certified empirically (≈3·10^12 distinct queries per model state); only by construction under
  conditions C1-C7 of theory/RETENTION_GUARANTEES.md.

## Resource note (2026-12-08 ~10:35 UTC)
Crucible 6's new phase (WORKSTREAMS_D.md) assigned 40-53/96-109 to its workstreams; CLR lane overlaps. Machine load
~100. Asked the operator for a split. E-A1 rerun pinned to CPU 55, 1 thread.
