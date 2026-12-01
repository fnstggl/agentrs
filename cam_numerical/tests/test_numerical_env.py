"""Tests for the numerical workstream's environment glue (run: python -m pytest -q cam_numerical/tests).

Requires the representation tables ($CAM_NUM_HOME/data/reps_v2, built by ``python -m cam_numerical.reps``)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cam_numerical import HOME  # noqa: E402

REPS = HOME / "data" / "reps_v2"
pytestmark = pytest.mark.skipif(not (REPS / "none.npz").exists(), reason="representation tables not built")


def test_meta_env_rewards_and_ids():
    from cam_numerical.envs.servicelab_meta import ServiceLabMeta
    from cam_numerical.reps import TextIndex
    idx = TextIndex(REPS / "none.npz")
    env = ServiceLabMeta(range(100, 110), k=3, index=idx, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(5):
        o, _ = env.reset()
        assert o["aux"][2] == 1.0
        total, attempts, done = 0.0, 0, False
        while not done:
            o, r, done, trunc, info = env.step(rng.integers(32))
            assert 0 <= int(o["obs_id"][0]) < len(idx.texts)
            total += r
            if "AMAGO_LOG_METRIC achieved" in info:
                attempts += 1
        assert attempts == 3
        assert 0.0 <= total <= 3.0 + 1e-9                    # at most 1 per objective


def test_parsed_rep_has_no_hidden_parameters():
    """The parsed table is a function of the visible text only: the same text gives the same row in every world."""
    tab = np.load(REPS / "parsed.npz", allow_pickle=True)
    texts = tab["texts"].tolist()
    assert len(set(texts)) == len(texts)
    i = texts.index("cache (redis) installed; health check passed. verified: component healthy: cache")
    row = tab["obs"][i]
    assert row.sum() > 0 and row.max() == 1.0


def test_store_to_amago_layout(tmp_path):
    from cam_reuse.experience import Behaviour, ExperienceStore, Step
    from cam_reuse.envs.servicelab import ServiceLabTask
    store = ExperienceStore(tmp_path / "s.sqlite")
    task = ServiceLabTask(101, "user login", 20)
    cands = task.candidates()
    obs = task.initial_obs()
    for t in range(3):
        res = task.step(cands[t])
        store.append(Step(lifetime="L", episode="E", t=t, objective=task.objective, env=task.env_id, obs=obs,
                          candidates=cands, action=t, behaviour=Behaviour(policy="test"), next_obs=res.obs,
                          reward=res.reward, done=t == 2))
        obs = res.obs
    store.close()
    out = tmp_path / "out"
    script = Path(__file__).resolve().parents[1] / "scripts" / "store_to_amago.py"
    assert os.system(f"{sys.executable} {script} {tmp_path / 's.sqlite'} {out} > /dev/null") == 0
    f = next(out.glob("*.npz"))
    d = np.load(f)
    assert d["rl2s"].shape == (4, 33) and d["actions"].shape == (3, 32) and d["_OBS_KEY_aux"].shape == (4, 3)
    assert d["rl2s"][0].sum() == 0 and d["rl2s"][1][1:].argmax() == 0 and d["dones"][-1, 0]
