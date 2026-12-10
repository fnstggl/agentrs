# Team J: discarded options and what each taught

1. **Adopting CLE as the Tier-4 benchmark.**
   - It is conceptually the closest to §15: ladders in which later tasks need earlier knowledge.
   - Infeasible here:
     - Docker + Compose;
     - 30 GB per task;
     - a Codex-login solver and an LLM judge;
     - no licence file.
   - It also cannot separate carried-over files from learned knowledge.
   - Taught: the "ladder" idea is kept in the demonstration's N2 compositions.

2. **Adopting SkillLearnBench.**
   - Skills are text consumed by a frontier solver, so learning is contextual only.
   - The seed instance is part of the evaluation average (paper Fig. 2c; `_collect_specs`).
   - Taught: check in the evaluation code whether "held-out" really is held out.

3. **Adopting LifelongAgentBench.**
   - No licence; Docker (MySQL, Ubuntu, a SPARQL endpoint); no held-out split.
   - Taught: in-context replay of 4-64 correct trajectories is a strong baseline at 8B (DB 0.19 → 0.78). Any
     parametric claim has to clear that bar.

4. **Running ServeLearnBench as shipped with ≤ 1B models.**
   - Its native tool-calling loop (≤ 50 calls) is beyond ≤ 1B tool-calling reliability and slow on one CPU thread.
   - Replaced by the SLB-Lite adapter: prefetched lookups and a constrained choice. The verifier and test sets are
     unchanged.

5. **Running Continual-ARC at ≤ 1B.**
   - At floor: an untrained 9B model solves 18-31 of 100 held-out tasks.
   - Its protocol was adopted instead (frozen tests from copies, own reset, paid retries, aliases, restart
     determinism).

6. **Cloning Continual-ARC in full.**
   - The repository is 2.6 GB, mostly run records, so the clone was stopped.
   - Read the README through the raw / API endpoints instead. The commit is pinned in BENCHMARK_AUDIT.md.
