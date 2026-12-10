# Team J progress (Commercially relevant evaluation)

## 2026-12-10, session 1: done

- **Read:** AGENT_PREAMBLE, CHARTER, FRONTIER, TEAMS, DIRECTIVE Part 7 (§1-§3, §10, §14, §15, §18, §19) and
  cam_rehab/INTEGRATION_REPORT.md.
- **Benchmark audit (BENCHMARK_AUDIT.md).**
  - Verified arXiv versions and licences.
  - Cloned into `scratch/` (gitignored) and read the evaluation code of:
    - ServeLearnBench @ 57aa919b5ae7
    - CL-Bench @ 5f8c50eb1e84
    - CLE @ eef4ae2cf5ae
    - SkillLearnBench @ 726e1f79b96b
    - LifelongAgentBench @ d6f19b42eb35
    - StreamBench @ cf72f26f033c
  - Read Continual-ARC's README (main @ 1abf1eb29e4d) and the papers' key sections.
  - Checked that Evo-Memory, AhaBench, ContinualSkillBench and AgentCL exist (no code found for any of them).
  - **Recommendation:**
    - adopt ServeLearnBench (banking / retail) through an "SLB-Lite" adapter as the external Tier-4 anchor;
    - adopt Continual-ARC's protocol now, and the benchmark itself once ≥ 2B models can run.
- **Demonstration design (DEMO_DESIGN.md).** PolicyDesk-1k: a sealed-capable re-implementation of SLB-Banking with:
  - phased hidden rules;
  - N1 / N2 / N3 never-seen test sets;
  - four memory baselines;
  - controls, a restart test and pre-registered decision rules;
  - falsifiers;
  - a compute plan.
- **Cost measurement.** `bench_cpu_cost.py` ran on CPU 103.
  - Process: python PID 111495 (wrapper 111491). It finished, and I touched no other process.
  - Output: `runs/bench_cpu_cost.json`; LOG.jsonl run `9da274c1bb57`.
- **Registry proposals:** `PROPOSED_REGISTRY_EDITS.md` (H-J1, H-J2, two FAILED_IDEAS lines).

## Next (for whoever resumes)

1. **Stage 0 of DEMO_DESIGN §11** (≈ 8 CPU-hours). Implement the PolicyDesk generator and test generators, then run
   gates G1-G5 on dev world 1 with both models. Gate G1 (oracle-in-context ≥ 0.6 per family) decides feasibility at
   ≤ 1B.
2. **Coordinate with Team F** on the G retention probes (§4.6), so Tier 3 and the demonstration use the same probes.
3. **Ask the coordinator** to approve Qwen3-1.7B as the reader-scale check for the frozen memory arm (risk R2).

## State

- No processes are running.
- `scratch/` holds the third-party clones (gitignored, about 0.6 GB). SkillLearnBench was deleted after reading (commit
  pinned in the audit). Nothing third-party was executed.
- `runs/` is gitignored. The cost numbers are preserved in DEMO_DESIGN.md §9 and in LOG.jsonl run `9da274c1bb57`.
