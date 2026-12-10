# Team J: proposed registry edits (for the coordinator to merge)

## HYPOTHESES.md — proposed new rows

| id | team | hypothesis | decisive test | status | owner |
|---|---|---|---|---|---|
| H-J1 | J | With the same verified experience (1,000 cases, ≤ 3 attempts, outcome-only verdicts), a small LM that learns in its weights (retrieval off) beats a frozen copy with the best of four tuned memory systems by ≥ 10 points on never-seen compositions and task forms (N2 ∪ N3), keeps general capability within 1.5 points, and restarts bitwise | DEMO_DESIGN.md: PolicyDesk-1k, S1-S9; SmolLM2-360M primary, Qwen3-0.6B replication; falsifiers F1-F3 | open (design ready; Stage 0 next) | Team J (design); implementing team TBD |
| H-J2 | J | Weight learning adds to memory even if it does not replace it: P-on − R-best ≥ +5 on N2 ∪ N3 | the same run (S2) | open | Team J |

## FAILED_IDEAS.md — proposed lines (benchmark choices rejected, and what they taught)

- **CLE, SkillLearnBench and LifelongAgentBench as Tier-4 benchmarks: rejected.**
  - Reasons:
    - Docker is required (this container cannot run Docker);
    - CLE ships no licence file and LifelongAgentBench no licence at all;
    - each depends on a frontier solver or judge;
    - none has a held-out split separating memorisation from generalisation;
    - SkillLearnBench includes the seed instance in its evaluation.
  - Lesson: published agent-learning benchmarks are built for frontier models and context-based learners. The lab
    has to build the contextual / parametric separation itself (BENCHMARK_AUDIT.md, synthesis item 4).
- **Weight training from outcome-only serving feedback without an exploration budget.** This is prior art, not our
  run.
  - SLB App. D.5: SFT and GRPO at 14-32B could not obtain successful trajectories.
  - Lesson: give verified retries or demonstrations a cost, and gate on parametric acquisition (DEMO_DESIGN gate C2)
    before comparing against memory.
