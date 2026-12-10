# DNI research-question and hypothesis registry

One row per hypothesis. Teams add rows (proposed by the team, id assigned by the coordinator, or by the team with its
prefix). Status: open | running | supported (discovery) | refuted (discovery) | confirmed (confirmation mode) |
dropped. Evidence points to `dni/lab/LOG.jsonl` run ids or reports. Discovery-mode support is never a confirmed claim.

## Research questions (DIRECTIVE Part 7 §7-12)

| id | question |
|---|---|
| RQ-A | Can a network develop (grow depth / width / latent size / pathways) without overwriting existing intelligence, with new pathways reusing old ones? |
| RQ-B | Can the model continually learn better features (immutable families, transport, residual-driven bases, protected subspaces, stable hierarchies, learned interfaces)? |
| RQ-C | Can intelligence compound through composition of learned mechanisms discovered without a given layout? |
| RQ-D | Can experience become generalised persistent neural knowledge, beyond retrieval? |
| RQ-E | Which structural mechanisms prevent destructive forgetting, with what protected unit, dependency closure and exactness, while learning continues? |
| RQ-F | Can capacity grow substantially while active compute stays near constant, and does the extra capacity buy intelligence vs an equally large conventional model? |

## Hypotheses

| id | RQ | hypothesis (falsifiable) | decisive discovery test | status | owner | evidence |
|---|---|---|---|---|---|---|
| H-A1 | A | Function-preserving expansion + training new units only through a gate that is provably zero on the protected input region keeps old-task accuracy within 0.01 on unseen old-task inputs while acquiring new tasks at ≥ 90 % of a fresh learner | Split CIFAR-100 / rotated MNIST dev: old-task forgetting and new-task acquisition vs fine-tune, replay, PNN | open | Team A | – |
| H-A2 | A | New pathways that read frozen old features (lateral reuse) learn later tasks faster than a fresh network (positive forward transfer) and faster than PNN-style task columns | sample efficiency on later tasks vs fresh / PNN | open | Team A | – |
| H-B1 | B | Immutable feature families phi_new = [phi_old, psi(phi_old, x)] with exact cumulative heads give zero head-induced forgetting and keep improving representation quality (linear-probe accuracy on held-out classes rises with tasks) | linear-probe accuracy on unseen classes over the stream; old-task accuracy | open | Team RD | – |
| H-B2 | B | Historical sufficient statistics can be transported exactly through invertible linear changes of representation and approximately (with a bounded error) through small nonlinear changes, removing the need to store the data for backfill | transport error vs exact backfill on stored data | open | Team RD | – |
| H-B3 | B | Residual-driven feature discovery (new units fitted to systematic residuals) yields more reusable features than random expansion at equal size | held-out-task probe accuracy per added unit | open | Team RD | – |
| H-C1 | C | A learner with a library of small modules + learned composition discovers the generating primitives of a compositional stream without a layout well enough to solve held-out combinations above a monolithic network with replay | Tier-2 held-out combinations | open | Team D | – |
| H-D1 | D | A slow learner consolidated from a fast episodic store (replay + self-distillation) generalises to held-out tasks better than the fast store alone (retrieval) at equal experience | held-out tasks, retrieval on vs off | open | Team E | – |
| H-D2 | D | Continual weight updates of a small pretrained LM (adapters / sparse memory / distillation) add new knowledge usable in novel compositions that retrieval of the same text cannot answer, while keeping original capability within a set tolerance | Tier-3 stream on SmolLM2-135M: novel-composition questions, original-capability probes, restart | open | Team F | – |
| H-F1 | F | Sparse developmental growth (experts / memory slots added on demand, constant active parameters) beats an equally large dense model trained with replay on a long stream | 1,000-task MNIST: accuracy vs total / active parameters | open | Team A / R8 | – |
| H-J1 | D | With the same verified experience (1,000 cases, ≤ 3 attempts, outcome-only verdicts), a small LM learning in its weights (retrieval off) beats a frozen copy with the best of four tuned memory systems by ≥ 10 points on never-seen compositions and task forms (N2 ∪ N3), keeps general capability within 1.5 points and restarts bitwise | dni/teams/J/DEMO_DESIGN.md (PolicyDesk-1k; SmolLM2-360M, Qwen3-0.6B replication; falsifiers F1-F3) | open (design ready; Stage 0 next) | J (design) / G (implementation) | – |
| H-J2 | D | Weight learning adds to memory even where it does not replace it: retrieval-on learner − best memory ≥ +5 on N2 ∪ N3 | same run (S2) | open | J / G | – |
| H-I1-1 | C / F5 | Compounding as amortised compression: a learner storing MDL-admitted abstractions (refactored modulo behavioural equivalence) plus reuse-weighted solved programs reaches compositional depths a frozen learner cannot, and its gain over frozen + perfect raw memory is a compute gain that grows with depth | tasks from a primitive set different from the learner's, depth 1-5, solve rate vs per-decision compute against oracle and non-oracle raw memory; kill if the compute gap does not grow with depth | supported (discovery), depth ≤ 3, hand-given primitives matching the generator | I1 | LOG c70dcbb809f2, ed4150d00767 |
| H-I1-2 | E | Immutable units stop destructive forgetting but not loss of accessibility through prior dilution: stored units' prior mass must track observed reuse | flat and nuisance streams, level-1 solve rate with and without reuse weighting | supported (discovery) | I1 | LOG 8b409146e893, 38566241226d |
| H-I1-3 | C | Span-based library learning cannot extract a concept whose every instance is partly absorbed by surrounding context; needs anti-unification over equivalence classes (e-graphs) | always-nuisance stream with an e-graph refactorer | observed; remedy untested | I1 | LOG 9a6f49f40835 |
