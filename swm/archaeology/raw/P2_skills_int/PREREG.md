# Pre-registration: acceptance C, D and J with the integrated skills component (mechanics runs)

Written 2026-12-10, before any C/D/J run with `swm2.skills.make_component`. Not changed after seeing results. Any
deviation is reported as a deviation.

## What runs

`experiments/p2/acceptance.py C D J --env toy --llm fake --out results/p2_dev/acceptance_skillsint`

- Output goes to a new directory, so existing bundles under `results/p2_dev/acceptance/` are not touched.
- Label: "mechanics only, not evidence". The models are scripted fakes from `swm2.core.fakes` and `swm2.skills.fakes`, and the environment is the toy.
- No paid call. $0.

Systems:
- `SWMv2` with `skills="auto"` (`swm2.skills.make_component`), then `swm.skills.bind(swm, llm=TemplateSkillWriter(), dev=dev, run_id=...)`. The binding is mechanics mode: `allow_fake` follows from the fake model.
- Executor: `SkillAwareToyExecutor`.
- L2 learner: `ScriptedSkillLearner` (`ScriptedL2` plus the skills routine through the L2 tools).
- L1: `ScriptedL1`.

Environment (C, D, J):
- `ToyShopDev(seed=0, orders_per_task=(2, 2), p_pending=0.0)`. All orders are delivered, so an escalation is visible through `get_order`, and composites (two writes per task) can recur.
- C, D: N = 60 tasks, no drift.
- J: N = 40 tasks, drift at task 20, with the restart from disk in the middle as in the existing J.

Comparison system (C only): the same stream with the component left dormant (no bind; it behaves as `NullSkills`), with the same fakes. This is the "LLM-only" condition.

## Thresholds

The existing ones in `acceptance.py THRESHOLDS` are unchanged:
- C: `admitted_skills_min` 3, `unseen_instances_each_min` 3.
- D: `composite_skills_min` 1.

The new keys below come from ARCHITECTURE_V2 §9 and live in `acceptance.py SKILLS_PREREG` (a separate dict).

**C passes iff all of these hold:**
1. ≥ 3 skills are at an admitted level (admitted_L1, admitted_L2 or trusted) at the end. Each has provenance the library verified in mechanics mode, and each library commit has author `learner/L2` or `learner/L3`.
2. Each of those 3 is *applied* to ≥ 3 *unseen* instances, with success.
   - Applied: executed through its `skill_*` tool, so route execute.
   - Success: use `ok`, and the read-back probes held (an independent, agent-visible state check through `get_order`).
   - Unseen: the instance ref is in none of the record's regression cases (L1/L2) and is not the instance of its source traces.
3. On the union of those unseen instances, episode success with skills ≥ episode success without skills (the comparison system), as judged by the toy's own evaluator.
   - Alternatively: equal success at lower executor tokens.
4. `evidence_report().counted == 0`. Every skill is fake-origin, so nothing counts as learned. This is a guard against the fake path leaking into evidence.

**D passes iff:**
- ≥ 1 admitted skill calls ≥ 1 other admitted skill (non-empty `uses`, every component admitted);
- its components' regression cases were re-run when it was admitted (`compose.revalidate_components`, evidence on the composite);
- it was used successfully (as in C.2) on ≥ 1 unseen instance.

**J (C and D entries only).**
- C fires iff ≥ 1 admitted skill has ≥ 1 successful use on an unseen instance.
- D fires iff ≥ 1 composite is admitted.
- The skills regression rows (`skills_regression` in the L3 reports) are listed for F: after the drift, the refund skill's cases are re-run.
- The rest of J is computed as before.

## What we expect (stated before running)

Toy mechanics only.
- Likely outcomes: unit skills `do_refund` and `do_escalate` (admitted_L2, execute) and up to 2 composites.
- Uses fail whenever the world model predicts wrongly. A failed use sends the skill to suspect, and it is recovered at the next L3.
- C.2 may fail for lack of uses within 60 tasks. If so, it is reported as such and N is not increased afterwards.

## Deviations (appended after running; the registered content above is unchanged)

1. Run 1 (log `logs/acc_CDJ_toy_1.log`) crashed in C at the first L3 (`maintain.rerun`).
   - Cause: `library.sources_for` raised for the composite `seq_escalate_refund`, because its component `do_refund` had become suspect earlier in the same pass.
   - Code fix, which is not tuning:
     - `rerun` marks such a composite suspect;
     - `recover` requires the components to be admitted;
     - the plugin hides and refuses a composite whose component is not admitted.
   - Re-run unchanged otherwise: `logs/acc_CDJ_toy_2.log`.
