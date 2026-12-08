# Crucible 6 — Discovery programme workstreams (D6-88, 2026-12-08)

Governing text: docs/DISCOVERY_DIRECTIVE.md (Parts I-IV, verbatim). This file assigns file ownership, contracts,
resources and acceptance requirements. The lead (orchestrator) merges, reviews and records decisions in
DECISION_LOG.md. A workstream's report is not evidence until the lead or an independent reviewer has checked it.

## 0. Rules for every workstream

* **Branches.** Work on `c6/<ws>-<n>` branches cut from the CURRENT pushed `origin/feat/crucible-6-universe`, each in
  its own worktree `/workspace/agentrs-wt-c6-<ws>`. Branch only from commits already on origin. Never commit to feat;
  the lead merges.
* **Never touch:**
  * /workspace/agentrs (the main checkout), any `feat/cam-*`, `backup/*` or `research/*` branch, CAM venvs and global
    git config;
  * /root/.config/camlive, /root/.crucible6_sealed (nothing may open it except a script the lead names), live CAM
    processes, run directories and supervisor services;
  * GPUs. No GPU is authorised for Crucible work: CUDA_VISIBLE_DEVICES="" and JAX_PLATFORMS=cpu.
* **CPUs.** CPUs 0-23 and 56-79 belong to live CAM and are never used. Every non-trivial command (python, pytest,
  git push, curl, tar, zstd, sha256sum) runs under `taskset -c <your lane>` with thread counts bounded to the lane
  (OMP_NUM_THREADS, XLA intra-op threads, pytest -n). Logical CPU N and N+56 share a physical core.
* **Disk.** About 23 GB is free on a disk shared with live CAM.
  * Each workstream gets at most 3 GB under `/workspace/crucible6-runs/<ws>/`.
  * Keep only checkpoints that carry a claim or are needed to resume; delete intermediates after a run completes,
    with their hashes recorded.
  * Large evidence goes to a GitHub pre-release with a committed manifest (see the L2/L4 ARCHIVE.json examples), not
    into git.
* **Public repository.** Never commit secrets, credential names, tokens, world seeds of sealed sets or salts.
  * Before every push, scan the diff with
    `grep -cFf /tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad/secnames.txt` (must print
    0; never print the file).
  * Do not read or scan anything under /root/.crucible6_sealed; the lead runs the sealed-salt scans.
* **Tests.** Code pushes need the full suite on your own lane:
  `unset XLA_FLAGS; CUDA_VISIBLE_DEVICES="" PYTHONPATH=src taskset -c <lane> /workspace/venvs/crucible/bin/python -m pytest -q -p no:cacheprovider -n <k> tests`.
  It takes 20-35 min; known load-sensitive flakes are listed under C6-TEST-1 in DEFECTS.md. Re-run a failing test
  alone before reporting it as a flake.
* **Python.** /workspace/venvs/crucible/bin/python (JAX/flax/optax, CPU). Install nothing into CAM venvs. A new venv,
  if needed, goes under /workspace/venvs/ with its lockfile committed.
* **Learner isolation (Track A rules plus directive Part III section 3).** Learner inputs are only the observation
  fields of the v5 contract, derived from what the embodied agent can sense. Never pass in hidden parameters,
  global state, world seeds, programs, evaluator labels, solution trajectories, verifier outcomes, family names or
  task descriptions. Evaluator-side records stay in evaluator-side files.
* **Science.**
  * Development runs are labelled development.
  * Confirmatory claims need a registered entry in EXPERIMENT_REGISTRY.json with sealed worlds, at least 5 learner
    seeds and the hierarchical bootstrap.
  * Never change criteria after seeing results. Report failures and censored runs.
  * Scripted or privileged controllers are feasibility references only, never evidence of discovery.
* **Reports.** Finish with: branch head, files changed, tests run (counts), CPU-h used, disk used, open issues, and
  exactly what was verified versus assumed.

## 1. Workstreams, ownership and lanes

Lanes are physical cores (logical N and N+56). One active workstream per lane.

| WS | scope | owns (new files unless stated) | lane (logical CPUs) |
|---|---|---|---|
| **WS-LI** | Learner interface v5, unified harness, step and compute accounting, baseline adapters (random, frozen, recurrent PPO), action-space report | `src/crucible6/learners/{__init__,interface,baselines,ppo_adapter}.py`, `src/crucible6/env/{observation,experience,capabilities}.py`, `src/crucible6/benchmarks/{__init__,runner,step_accounting,compute_accounting}.py`, `docs/INTERFACE_CONTRACTS_v5.md`, `docs/ACTION_SPACES.md`, `tests/test_v5_*.py`, `experiments/` skeleton | 28-31, 84-87 |
| **WS-CAM** | CAM audit (read-only), baseline identification, adapter, CAM variants and ablations that exist | `docs/CAM_AUDIT.md`, `docs/CAM_ADAPTER.md`, `src/crucible6/learners/cam_adapter.py` (+ `learners/cam/` if needed), `tests/test_cam_adapter*.py` | 32-35, 88-91 |
| **WS-DX** | Discovery engine D0-D5: candidate detection, mechanism fingerprints, novelty and dedup, verifier with calibration, candidate and verified registries, dependency graph; discovery-efficiency statistics | `src/crucible6/discovery/*`, `src/crucible6/benchmarks/{discovery_efficiency,statistical_analysis}.py`, `docs/DISCOVERY_PROTOCOL.md`, `tests/test_discovery_*.py` | 36-39, 92-95 |
| **WS-FAM** | Discovery world families A-C first (D-F designed), learnability calibration (privileged and observation-only reference controllers, random discoverability), L2 case study | `src/crucible6/gen/disc/*` (family generators over existing primitives), `src/crucible6/discovery/calibration.py`, `docs/LEARNABILITY.md`, `experiments/discovery/families/`, `tests/test_disc_families*.py` | 40-47, 96-103 |
| **WS-WM** | Model-based alternative learners: recurrent world model, Dreamer-style learner (imagined transitions accounted separately), PPO+curiosity (ICM; RND exists) | `src/crucible6/learners/{world_model_adapter,curiosity_adapter}.py`, `src/crucible6/learn/wm/*`, `tests/test_wm_*.py` | 48-51, 104-107 |
| **WS-OBS** | Superlearning Observatory: telemetry schema (append-only, versioned), report generator G01-G15 (NOT MEASURED / IN PROGRESS honesty), dashboard, replay, world inspector, authenticated server, historical evidence import | `src/crucible6/telemetry/*`, `src/crucible6/visualization/*`, `scripts/observatory_*.py`, `reports/` layout, `docs/OBSERVATORY.md`, `tests/test_obs_*.py` | 52-53, 108-109 |
| lead | merges, suites, reviews, registrations, disk housekeeping | DECISION_LOG, PROGRESS, DEFECTS, registries | 24-27, 80-83 |

Reserved for later phases: WS-CL (continual learning: `continual/*`), WS-SK (learned skills and hierarchy:
`research/*`, `learners/hierarchical_adapter.py`), WS-AFF (compositional affordances and the computational
universe), WS-EXP (experiment execution lanes), WS-REV (independent skeptical reviews, fresh context each time).
Lanes 54-55/110-111 are spare for reviewers.

## 2. Contracts between workstreams

* **v5 interface (WS-LI, first deliverable, pushed before anything depends on it):** `docs/INTERFACE_CONTRACTS_v5.md`
  plus `learners/interface.py` and `env/observation.py`.
  * Observation fields: sensory_grid, internal_state, previous_action, previous_action_success, received_symbols,
    instrument_readings, visible_artifact_state. Each is mapped to the existing env.observe v1 layout (grid, vec),
    with shapes from the WorldConfig; a field that does not exist in a configuration is declared absent, not faked.
  * Action: physical_action_id (ids resolved from the configuration) and communication_symbols.
  * Transition: o_t, a_t, o_t+1, declared_reward, terminated, truncated, plus evaluator-side info kept OUT of the
    learner path.
  * The Learner protocol of Part III section 4 (initialize, act, observe, update, save/load_checkpoint,
    reset_episode_state, describe_architecture), batched over actors, with optional capabilities (predict_future,
    predict_action_effect, plan, propose_goal, discover_skill, consolidate) declared via a capability set.
    Unavailable is distinct from failed.
  * The existing `learn.base` learners must be wrappable without changing their numerics.
* **Experience and accounting records (WS-LI):** one append-only JSONL schema per run (`benchmarks/step_accounting`)
  with every counter of Part III section 11. Active agent transitions only, no padding or dead slots. Imagined and
  replayed transitions are separate counters.
* **Telemetry (WS-OBS consumes; WS-LI and WS-DX emit):** the versioned run-record schema of section 26.1, defined by
  WS-OBS in `telemetry/schema.py` and agreed with WS-LI. Emitters write; the Observatory only reads.
* **Discovery records (WS-DX):** the registry record of Part III section 10, in two separate stores (candidates,
  verified). The verifier reads checkpoints and evaluator-side worlds; nothing returns to the learner.
* **Evaluator-side ground truth (WS-FAM, WS-DX):** generators expose hidden mechanism descriptions only through
  evaluator-side APIs (as gen.l2 does), never through observations.

## 3. Phase-1 acceptance (directive Part III section 22): integration is done when

1. The v5 interface wraps random, frozen and recurrent-PPO learners and the CAM adapter.
2. Tests show:
   * observation isolation (no hidden field reaches any learner input);
   * action validity against the configuration's ids;
   * byte-identical checkpoint save/restore;
   * actual parameter updates (parameters change; a frozen control does not).
3. The harness runs batched training with exact transition accounting and log-spaced checkpoints (1e3 ... 1e8, cut
   to throughput).
4. The discovery engine produces candidate and verified records on a calibration set with known positives,
   negatives and adversarial cases.
5. The Observatory renders the run records, honestly empty where nothing is measured.

Phase 2 (elementary discovery: CAM vs PPO vs random on Family A) starts as soon as items 1-3 hold for at least one
learner and Family A is calibrated. It does not wait for the Observatory to be complete.
