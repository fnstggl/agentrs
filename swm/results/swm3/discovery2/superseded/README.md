Records that no longer count, kept as they were.

- `E4.train.gp_raw`, `E4.test.gp_raw` (2026-12-27 03:16-03:21 UTC): the first version of `kernel.py` scaled the inputs of the joint part by the number of nodes of the largest world in the batch, so an answer
  depended on which other worlds shared the batch. Found while building the numpy version, fixed (scale of the world itself), test `test_a_world_is_judged_alone` added, trainings of `kernel*` stopped after 6 minutes and started anew.

`E9.make.self1.s0`, `self2.s0`, `self3.s0`, `raw_self1.s0` (06:50-08:05 on 2026-12-27): first self-edited improvers after practice on damaged learners, without an independent test before a new generation takes over. Kept because of what they show: in generation 2 the improver replaced its own rule of acceptance by a constant (accept everything), and generation 3 then accepted an edit with a negative measured gain (-0.09 +- 0.08); and edits without any effect were measured up to six times. The later runs have an independent test outside the reach of the edited programs, and drop edits that change nothing.

`v2_E9.make.*self*` (08:12-08:30 on 2026-12-27): the same lines with the independent test, but every measurement of an edit cost 10 problems, so a generation tried only about 12 edits and never the part that matters. Later runs measure in units of 3 problems (80 instead of 24 measurements, same number of evaluations) and the improver keeps what it measured about its own programs.
