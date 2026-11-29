import json, sys
root = "/workspace/camlive/cam_live/"
ev = json.load(open(root + "docs/evidence/AU/gpu_offload/real_config.json"))
p = root + "docs/status/AU.json"
d = json.load(open(p))
r = ev["rounds"]
d["requirements"]["AU-GPU-OFFLOAD"] = {
    "state": "implemented",
    "files": ["src/cam_live/runtime/gpu_cycle.py", "src/cam_live/runtime/loop_service.py", "configs/cam_live.yaml"],
    "integration_points": [
        "runtime.gpu_offload (default on) / runtime.gpu_offload_after_s (default 120) -> gpu_cycle.offload_settings",
        "loop_service._run_service: attach(rt, lease, **offload_settings(cfg)) (the live runtime; other attach callers unchanged)",
        "GpuOffload(rt.agent): modules (params, grads, buffers) and optimizer states moved in place (tensor.data)",
        "_LeasedSleeper.sleep_until: offload before releasing for a long sleep; short sleeps without work add up",
        "GpuLease.acquire(on_wait=...): offload once a wait for the lock lasts the threshold",
        "_wait_for_lock / before_cycle / learner_guard: restore before any learner call (checkpoints included)",
        "GpuOffload.after_s: threshold >= longest reload / MAX_RELOAD_FRACTION (0.05)",
        "host_room_bytes: MemAvailable and the cgroup limit; skipped without room",
        "gpu_lock events offloaded / restored / offload_skipped / restore_failed; state.json gpu.offload"],
    "tests": [
        "tests/runtime/test_au_gpu_offload_lease.py (9, CPU; never initialises CUDA)",
        "tests/integration/test_au_gpu_offload.py::test_the_decision_after_a_reload_is_bitwise_identical_and_no_learner_state_is_lost (-m gpu)",
        "tests/integration/test_au_gpu_offload.py::test_no_room_on_the_host_keeps_the_model_resident_and_a_failed_reload_leaves_it_wholly_on_the_host (-m gpu)",
        "tests/integration/test_au_gpu_offload.py::test_real_configuration_reload_cost_and_identical_outputs (-m 'gpu or slow')"],
    "commands": ["OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -m pytest -q -m 'gpu or slow' tests/integration/test_au_gpu_offload.py (takes the shared GPU lock itself)"],
    "evidence": ["docs/evidence/AU/gpu_offload/real_config.json", "docs/evidence/AU/gpu_offload/junit_gpu.xml",
                 "docs/evidence/test_results/AU_fix.xml", "docs/AUTONOMY.md section 13"],
    "limitations": "Plain tensors held outside modules and optimizers (embedding cache, fast beliefs) stay on the GPU "
                   "(48 MB on the live configuration). The offload itself takes ~7 s (device to pageable host memory) "
                   "while the lock is still held before a long sleep. Evaluation harnesses that call gpu_cycle.attach "
                   "themselves (eval/competence.py) keep their behaviour unless they pass offload_settings(cfg)."}
d["requirements"]["AU-CR-2"] = {
    "state": "applied",
    "files": ["tests/harness/skills/test_e_fix_api.py"],
    "integration_points": [], "tests": ["tests/harness/skills/test_e_fix_api.py::test_the_real_authorization_service_shows_the_text_of_a_publication_awaiting_approval"],
    "commands": [], "evidence": ["docs/change_requests/AU.md AU-2 (status: applied)"],
    "limitations": "The one line of the CR diff only."}
d["requirements"]["AU-STAGING-MIRROR"] = {
    "state": "implemented",
    "files": ["src/cam_live/harness/auth/schema.py", "src/cam_live/harness/auth/policy.py",
              "tools/planning_rehearsal.py", "tasks/staging/discord_100_planning_staging.yaml",
              "tasks/staging/discord_100_planning_staging_web.yaml"],
    "integration_points": [
        "policy modes.<mode>.standing_profile (refused in a mode that requires a signed record; must be a standing profile)",
        "PolicyService._task_ctx: a mode-wide profile for a task without a record",
        "planning_rehearsal.staging_policy(dest, standing='owned-infrastructure-1'): staging_profile + retained_approval.modes [live, staging]",
        "used unchanged by planning_rehearsal prepare and eval/competence.py PlanComputer (PLAN / PLANWEB / PLANDOC)",
        "staging task files: resources.preauthorized = the staging guild (as authorize_live --standing puts the live guild)"],
    "tests": ["tests/harness/autonomy/test_au_staging_mirror.py (7: both staging task files vs a live twin under an authorize_live.py --standing owned-infrastructure-1 record)"],
    "commands": [], "evidence": ["docs/AUTONOMY.md section 14"],
    "limitations": "The shipped policy sets no staging profile (other staging tasks unchanged). The staging mode's "
                   "envelope stays loopback-only. eval/competence.py's PlanComputer docstring still describes the "
                   "old queue (not AU's file)."}
d["change_requests"] = ["docs/change_requests/AU.md: AU-1 (jobs.py, EC): hosts on the job primitive",
                        "docs/change_requests/AU.md: AU-2 (test_e_fix_api.py): applied by AU 2026-11-29"]
d["measured"]["gpu_offload"] = {
    "real_config": f"{ev['backbone']} + 50m core + heads + AdamW, {ev['gpu']}: moved {r[0]['moved_bytes']/1e9:.2f} GB, "
                   f"freed {min(x['freed_bytes'] for x in r)/1e9:.2f}-{max(x['freed_bytes'] for x in r)/1e9:.2f} GB, "
                   f"{r[0]['allocated_while_offloaded']/1e6:.0f} MB left while offloaded, offload "
                   f"{min(x['offload_s'] for x in r):.1f}-{max(x['offload_s'] for x in r):.1f} s, reload "
                   f"{min(x['restore_s'] for x in r):.2f}-{max(x['restore_s'] for x in r):.2f} s, outputs bitwise "
                   f"identical: {ev['outputs_bitwise_identical_after_reload']}",
    "debug_agent": sys.argv[1] if len(sys.argv) > 1 else "",
    "cpu_tests": sys.argv[2] if len(sys.argv) > 2 else ""}
d["measured"]["staging_mirror"] = sys.argv[3] if len(sys.argv) > 3 else ""
d["summary"] = d["summary"].rstrip()
if "GPU memory" not in d["summary"]:
    d["summary"] += (" Follow-up 2026-11-29: the live runtime gives its GPU memory back while it does not hold the "
                     "lease (runtime.gpu_offload) and restores it bitwise before the next learner call; CR AU-2 applied; the staging planning tasks run under owned-infrastructure-1 as the live launch.")
d["commit"] = "follow-up 2026-11-29 (GPU offload, CR AU-2): c41b15c0 (+ final); " + d["commit"].split("follow-up 2026-11-29 (GPU offload, CR AU-2): c41b15c0 (+ final); ")[-1]
json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)
print("ok")
