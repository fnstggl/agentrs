# Round 5 incidents (append-only)

- [R5-INC-1] ~01:00 UTC 2026-12-09: EVAL-P5, restarting its own workers, SIGKILLed a `clr.evalx.learner_proc` child
  (CPU affinity 98-99) that belonged to IMPL-B's dev smoke run, not to EVAL-P5. Scope: internal to the CLR lab (no other
  session's process was touched). Effect: one IMPL-B dev smoke cell may show a LearnerDied failure/retry caused by the
  operator, not by the learner; IMPL-B's dev smoke results are implementer checks and are not scored. EVAL-P5 deleted and
  re-ran its own 4 interrupted tuning cells (no DONE.json). Mitigation adopted by EVAL-P5: kill only pids listed in its
  worker logs, whose parent is one of its workers and whose affinity is in its lane. Coordinator rule added to the
  preamble for all later teams: never signal a process you did not start yourself.
