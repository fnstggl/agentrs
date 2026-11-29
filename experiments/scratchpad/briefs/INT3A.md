# INT3A — final decision-side integration fixes (id INT3A, commit prefix `cam live [INT3A]`)

Read first: briefs/COMMON.md (binding rules), cam_live/docs/INTEGRATION.md §3 (how candidates are formed and chosen) and §7.5/§8,
cam_live/docs/change_requests/{INT2,LRN}.md, cam_live/docs/C/LRN_S5.md. HEAD at start: b663d5e. Deadline: report within ~5 h of
start; after that a code freeze is cut for independent verification and the full-size evaluation, so commit working
increments early and keep every commit green.

## Paths you own (edit nothing else)
src/cam_live/agent.py, src/cam_live/predict/**, src/cam_live/reward/**, src/cam_live/eval/proposal_probe.py,
tests/predict/**, tests/reward/**, new files tests/integration/test_int3a_*.py (read but do not modify the other integration
helpers), docs/status/B.json and docs/status/C.json (update honestly, keep schema), new docs/INT3A.md (write-up),
docs/change_requests/INT3A.md. Another agent (INT3B) owns runtime/, validation.py, tasks/, tests/runtime, the rest of
tests/integration; a third (HX) owns harness/. Verification agents are reading nn/ and credit/ right now: do not touch them.

## Hard rule (operator)
CAM must discover how to accomplish objectives itself. Never put a niche, strategy, plan, worked example, solution,
task-specific hint or instruction ("write solution.py", "measure at …") into prompts, tool descriptions, configs or code.
Tool descriptions stay generic (what the tool does and its arguments). The objective text and success definition go to
the model exactly as the task states them.

## Work, in priority order
1. **S-6b: the backbone never attempts the software objective** (INTEGRATION.md §7.5: 16/16 proposals valid, none writes
   code; in every round it used internal.request_operator to ask for "the capability to write solution.py" although
   sandbox.write_file / sandbox.python are authorized tools; the prompt shows 12 of 16 tool slots, half rotating at random, and
   which tools were shown is not recorded). Required: (a) every decision records which tools the proposer prompt listed,
   prompt length and hash; (b) the prompt lists the complete authorized action space each decision (every tool the task
   permits, compact form — shorten descriptions, never hide tools; ordering by the policy is fine); (c) the objective text,
   the success definition as stated by the task, and the latest observations / action results are in the prompt;
   (d) find out with the real configuration why the model believes it cannot write files (look at the actual prompt text
   and outputs) and fix any integration cause (missing/ambiguous tool, schema the model cannot fill, observation of an
   earlier refusal, …); (e) measure with `python -m cam_live.eval.proposal_probe` on the real model (Qwen3-4B + 50m), SW:rle
   and MECH, >= 4 rounds each, before / after: fraction of rounds with an objective-relevant write / program execution,
   validity, prompt size. Report what the model actually does, whatever it is.
2. **Decision cost**: in the runtime the real configuration took 110-150 s per decision (probe: ~11.5 s). Profile one
   decision on the real configuration (candidate encoding through the backbone, world-model / evaluator sampling,
   generation, credit / learner work, executors) and remove waste (batching, caching, redundant encodes) without changing
   semantics; before / after numbers.
3. **LRN-3** (change_requests/LRN.md): record `epistemic_after` and `learning_progress` so the bootstrap's
   learning-progress and exploration terms are non-zero when they should be; regression test failing on the old code.
4. **INT2-9**: proper fix in predict/candidates.py::_build (a parsed program gets the program tool's modality; its steps
   stay bounded by the task's interfaces); keep or remove the agent workaround so behaviour is identical; test.
5. **LRN-6 reconcile**: INT2 applied it in 07be9ba, LRN's report lists it open. Confirm that a refused promotion keeps R_psi,
   the meta optimizer, and the policy head unless its retention metric caused the refusal; regression test; mark the
   change request done (append to INT3A.md; do not edit LRN.md/INT2.md beyond a one-line status note if owned by you — they
   are not: write the status in change_requests/INT3A.md).
6. **Bootstrap mix stays at 1 on the real model** in the default configuration (R_psi never has weight in the live update).
   Do not force it by hand. Determine whether the promotion test can become conclusive at realistic evidence rates
   (planning phase: 120 decisions in one objective; evaluation: 20 decisions per objective, 4-8 objectives per seed) and
   report what evidence it would need. Fix it only if a defect (data never reaching the test, wrong unit) prevents it.

GPU: real-model work only inside `cam_live.nn.gpu.gpu_lock()`, <= 15 min per hold (an evaluation queue of another agent
alternates with you on this lock). Before finishing: tests of tests/predict, tests/reward and your integration tests;
JUnit `docs/evidence/test_results/INT3A_fix.xml`; status files; return value per COMMON.md (<= 400 words).
