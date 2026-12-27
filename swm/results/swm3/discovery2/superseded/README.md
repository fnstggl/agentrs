Records that no longer count, kept as they were.

- `E4.train.gp_raw`, `E4.test.gp_raw` (2026-12-27 03:16-03:21 UTC): the first version of `kernel.py` scaled the inputs of the joint part by the number of nodes of the largest world in the batch, so an answer
  depended on which other worlds shared the batch. Found while building the numpy version, fixed (scale of the world itself), test `test_a_world_is_judged_alone` added, trainings of `kernel*` stopped after 6 minutes and started anew.
