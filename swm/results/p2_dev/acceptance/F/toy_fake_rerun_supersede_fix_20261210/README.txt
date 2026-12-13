Re-run of criterion F, toy env, fake (scripted) LLMs, 2026-12-10 ~00:44 UTC. Mechanics only; not evidence.
Why: the SLB team found that crit_F counted a journal op "supersede", which swm2.knowledge never writes (it writes
"supersede_new" + "supersede_old"), so the harness would always report 0 supersessions. Fixed in
experiments/p2/acceptance.py (supersession_records -> swm2.core.audit.supersessions), tested in
tests/swm2/core/test_learner_tools.py::test_supersession_counted_by_audit_and_crit_F.
The old result next to this (../toy_fake/) is left untouched.
Finding: the old run's knowledge journal (../toy_fake/system/knowledge/journal.jsonl) has 0 supersede_* ops (and
34 contradict ops), so its "no supersession" was NOT an artefact of the counting bug. This re-run, with the fix
and the current code (incl. the WM team's b1cded8 changes), also has 0 supersessions: the scripted L2 supersedes
only when the WM offers a replacement hypothesis, and it did not. F still fails on supersede_with_link_min.
Code differs from the old run (WM wave 3, knowledge docket fixes), so the recovery numbers are not comparable.
