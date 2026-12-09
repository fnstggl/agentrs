# REHAB-C-VERIFY — claim 5: REX-CAM (v) archive deleted and (vi) fresh process after load: identical decisions

Registered: `experiments/CAM-REHAB-VC2` (part b), registry `experiments/CAM-REHAB-VC/REGISTRY.jsonl`. Reviewer code:
`code/REHAB-C-VERIFY/vc2_run.py` (`persist_cell`, `child`); outputs
`results/cam_rehab/VERIFY-C/CAM-REHAB-VC2/persist/<task>/seed<s>/{result.json,parent_traces.json,child_traces.json}`.
CPU 99, 1 thread.

Procedure (own implementation, builder `RexAgent.save / load / delete_archive / trace` used as the API under test):
REX-CAM trained in-process on a FRESH seed (120 learning episodes); the post-training evaluator object is pickled and
the agent state saved; (iii) traced evaluation (48 sealed episodes x ordinary + learned policy: chosen index and the
full U vector of every decision); (v) `delete_archive` then the same evaluation; (vi) a separate OS process (new pid,
`subprocess.run`, nothing shared but the two files) unpickles the evaluator, builds a NEW RexAgent, loads the state and
runs the same evaluations; (vi-b) the same fresh process with the kNN context-prior and retrieval memories emptied after
loading (attribution, not part of REHAB-C's claim).

## Verdict: REPRODUCED (3/3 fresh-seed cells), with an attribution caveat

| cell | decisions traced | (v) decisions / results bitwise | (vi) decisions / results bitwise (child pid differs) | (vi-b) actions changed with memories emptied (ordinary; learned) |
|---|---:|---|---|---|
| delayed / seed 100 | 465 | True / True | True / True (True) | 127/232; 193/233 |
| recurring / seed 101 | 539 | True / True | True / True (True) | 52/267; 41/272 |
| markov / seed 102 | 496 | True / True | True / True (True) | 91/255; 203/241 |

[EMP-ours] 3/3 cells bitwise (chosen indices AND U values) for both (v) and (vi), on seeds REHAB-C never ran, in a
genuinely separate process. REHAB-C's 61/61 is consistent with this; the reviewer did not re-read their 61 traces.

Caveat (attribution) [EMP-ours, n = 3 cells]: what persists bitwise is the WHOLE saved state, which includes the
non-parametric kNN context memory and retrieval memory (`RexAgent.state()` saves `ctx_mem` and `retr_mem`
[CODE cam_rehab/C/rehab_c/rex.py:485-495 @ 2a3849285]). The ordinary and learned policies both start from the context
prior p_ctx (a kNN estimate over stored verified outcomes) [CODE rex.py:211-218]; emptying those memories after loading
changes 93-325 of 465-539 evaluation decisions (position-aligned traces; a changed action also changes the rest of its
episode, so this overstates direct influence). "Identical decisions after restart" therefore demonstrates persistence of
parametric readouts PLUS episodic memory, not that the experience-derived decision improvement lives in neural
parameters (DIRECTIVE Part 6 item 8 asks for the latter). On delayed/100 and markov/102 the memory-emptied agent scored
higher normalised return than the full agent (single cells; not a tested claim).
