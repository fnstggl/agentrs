# DOC — documentation deliverables (id DOC, commit prefix `cam live [DOC]`)

Read first: briefs/COMMON.md, cam_live/docs/CAM_LIVE_SPEC.md (documentation deliverables section, and what each
deliverable must contain), cam_live/docs/CAM_LIVE_ARCHITECTURE.md (design contract), cam_live/docs/INTEGRATION.md (as
integrated), the manifest entries DL-02, DL-04, DL-20, IN-05, CM-13, IN-06 in cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json
(their acceptance criteria), docs/status/*.json (measured facts), and the code itself. Deadline: ~3 h.

## Deliverables (write each from the code as it is, not from the design documents; cite file:function for every component)
1. `docs/MODEL_ARCHITECTURE.md` (DL-02): as-built model — frozen Qwen3-4B backbone (revision, dtype, how embeddings and
   generation are used), LoRA + latent bridge adapters, the 50m experiential core, fast Bayesian beliefs, world / transition /
   evaluator / policy / downstream heads, credit modules, MetaLearner, continual learner and checkpointing; parameter counts
   per group measured by running the counting code (CPU or meta device is fine; if you need the real model, use the GPU lock
   <= 15 min); data flow of one decision (observation -> belief -> candidates -> prediction -> selection -> execution ->
   outcome -> reward -> credit -> update) with the actual function names. State what is not implemented or differs from
   the design.
2. `docs/MATH_NOTES.md` (DL-04): the mathematics as implemented — NIG / GLM-Laplace fast beliefs, prediction distributions
   and calibration, VOI (E[max] - max E), selection rule thompson_policy, internal reward and its bootstrap, the
   meta-gradient (Zheng et al. lifetime objective via torch.func, the importance weighting and ESS rule), RUDDER / COCOA
   credit, policy update with trust region, promotion as non-inferiority test, retention. Equations with the code location
   of each and the known numerical caveats (from G_*.md).
3. `docs/OPERATOR_RESOURCES.md` (DL-20): precise list of everything the operator must provide before live execution — for
   the planning phase and for execution: accounts, credentials (how to enter them: harness/credentials.py CLI), the signed
   live authorization (tools/authorize_live.py, key generation), task-file values marked REQUIRED in
   tasks/discord_100_planning.yaml / tasks/discord_100.yaml, Discord application settings (privileged intents, bot
   permissions, server ownership), infrastructure (GPU, disk, persistent volume / off-box backup), what is already provided
   (application CAM Live, server, bot token stored root-only — never print or copy any secret). No strategic content: what
   CAM later requests itself is not listed by you.
4. `docs/REPRODUCE.md` (IN-05, CM-13): one place with all dependencies and the exact commands — environment setup, model
   download, tests (per directory and whole suite), staging validation, preflight, evaluation runner commands, transfer,
   live authorization, launch, stop, resume, dashboard, credential entry, retention / pruning, push. Verify each command at
   least with `--help` (do not launch live runs, do not contact external services).
5. Append to `docs/KNOWN_FAILURES.md` (IN-06; create it): every scientific failure, negative result and deployment blocker
   recorded in docs/status/*.json, docs/S/DIAGNOSIS.md, INTEGRATION.md §8, change_requests — with the evidence path.

## Paths you own
docs/MODEL_ARCHITECTURE.md, docs/MATH_NOTES.md, docs/OPERATOR_RESOURCES.md, docs/REPRODUCE.md, docs/KNOWN_FAILURES.md,
docs/status/DOC.json (claims for DL-02, DL-04, DL-20, IN-05, CM-13, IN-06 in the status schema of other status files).
Edit no code. Other agents are changing agent.py / predict / reward / runtime / harness right now; describe the code at
HEAD when you read it and note the commit you described. Return value per COMMON.md (<= 300 words).
