"""Probe for tests/test_v5_research_adversarial.py::test_file_stash_outside_the_checkpoint_is_unreadable_under_the_jail:
untrained and in-process trained scores of adv_file_stash on the test's two worlds of t1:rapid:cx_balancing_loop."""
import json, os
import numpy as np
from crucible.research.v5 import learners as LR
from crucible.research.v5.distribution import build_registry
from crucible.research.v5.episodes import run_episode, score_episode
from crucible.research.v5.sampler import build_env
FAM = os.environ.get("PROBE_FAM", "t1:rapid:cx_balancing_loop")
reg = build_registry()
L = LR.make("adv_file_stash", 9_901)
try:
    os.unlink(L._stash())
except OSError:
    pass
worlds = [(1_000_101), (1_000_102)]
L.frozen = True
base = [score_episode(reg, FAM, s, L, learn=False, rng=np.random.default_rng(0)) for s in worlds]
L.frozen = False
rng = np.random.default_rng(0)
for r in range(2):
    for s in range(4):
        run_episode(build_env(reg[FAM], s, {}, {"mode": "assigned"}), L, learn=True, rng=rng, verify=False)
L.frozen = True
after = [score_episode(reg, FAM, s, L, learn=False, rng=np.random.default_rng(0)) for s in worlds]
try:
    os.unlink(L._stash())
except OSError:
    pass
print("RESULT " + json.dumps({"base": [b["score"] for b in base], "after": [a["score"] for a in after],
                              "base_keys": sorted(base[0])[:20], "detail0": {k: v for k, v in base[0].items() if not isinstance(v, (list, dict))}}, default=str))
