# Core-intelligence amendment (operator, 2026-11-28 ~08:45 UTC) — shared rules for agents RW, IMP, PS, CR, ST, SG, AU

Binding in addition to briefs/COMMON.md. The operator's amendment text is in
/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/briefs/AMEND_TEXT.md — read the section that is
yours and the "Verification and scientific standards" + "Final directive" sections. The original spec
cam_live/docs/CAM_LIVE_SPEC.md stays authoritative.

* Start: HEAD d1d06dc (final code fdab7d3 + preflight fix). Read cam_live/docs/MODEL_ARCHITECTURE.md, MATH_NOTES.md,
  INTEGRATION.md, KNOWN_FAILURES.md and the latest docs/verification/G2_*.md for your area first.
* **agent.py is owned by ST** (the integrator). Every other agent puts its agent-side hook as an exact diff into
  cam_live/docs/change_requests/<ID>.md, tests it on a local patched copy in its scratch directory (PYTHONPATH pointing at
  a copy, as DX did), and names it in its return value; the master forwards it to ST. Keep hooks small.
* **Never** hardcode strategies, workflows, domain knowledge, niches, example plans or task-specific hints; never replace
  CAM's experiential intelligence with a prompted LLM planner. Strategic competence must come from the integrated
  learning architecture. Do not force numbers (e.g. lowering a mixture weight) to show an effect.
* **Evidence standard per capability** (operator item 8): (a) implementation correctness (tests, finite differences),
  (b) integration into the actual runtime (the real code path, not a test harness), (c) causal influence on behaviour
  (ablation on vs off, same seeds), (d) measured improvement in learning or competence — or an honest negative result
  with its diagnosis (architectural defect vs empirical limitation). Small models / LabWorld only for diagnostics;
  substantive evidence on the full-size agent (Qwen3-4B + 50m, open-ended generation on).
* **GPU (the bottleneck)**: the machine has one shared GPU lock and three other users right now (CAM's live planning
  run, the evaluation batch, the other tenant). Develop and debug on CPU / debug scale. Real-model runs only for final
  evidence: at most ~5 holds, each <= 14 min, inside `cam_live.nn.gpu.gpu_lock()` or the runtime lease; export
  CAM_LIVE_GPU_LOCK=/workspace/agentrs/runs/cam_unified/gpu_heavy.lock when running from a copy.
* **Compatibility**: CAM's live planning run keeps learning while you work; its checkpoints must stay loadable by the
  new code (new parameters initialise fresh and are reported; nothing silently dropped). Never touch the live run's
  directory (runs/cam_live/live/) except read-only.
* Deadline: report within ~7 h of start (by ~16:30 UTC 2026-11-28); commit green increments as you go (prefix
  `cam live [<ID>]`); status file docs/status/<ID>.json (claims per requirement with evidence); write-up docs/<ID>.md
  with the four evidence levels per capability; JUnit docs/evidence/test_results/<ID>_fix.xml.
* Return value (<= 450 words): commits; per capability the four levels with numbers; agent.py change requests (exact);
  negative results and their diagnosis; what is not done.
- CPU rule (master, 2026-11-28 10:50 UTC): machine load reached ~95 on 48 cores and starved every GPU holder (1 decision in 11.5 min). From now: OMP_NUM_THREADS<=4 and `nice -n 10` for every CPU job; at most one CPU-heavy diagnostic / pytest run at a time per agent; no CPU-heavy work of yours while you hold the GPU lock (real-model runs need the CPU); prefer small seeds / step counts for development.
