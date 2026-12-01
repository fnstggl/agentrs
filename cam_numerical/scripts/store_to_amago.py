"""Convert real episodes from the common experience store (``cam_reuse.experience.ExperienceStore``) into AMAGO's
trajectory files (the exact layout AMAGO's own collectors write: obs rows T+1, actions / rewards / dones rows T,
rl2s = [previous reward, previous action one-hot], zeros first), so another agent's experience can serve as
observational / demonstration data for a numerical learner (R2D3-style mixture; spec sections 6-7).

Only ``source == "real"`` steps of ServiceLab single-objective episodes are converted; the behaviour policy is kept
in the file name. usage: store_to_amago.py STORE.sqlite OUT_DIR [--policy-prefix ornith] [--max N]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402

from cam_numerical.reps import TextIndex  # noqa: E402
from cam_numerical import HOME  # noqa: E402
from cam_reuse.experience import ExperienceStore  # noqa: E402
from cam_reuse.envs.servicelab import ServiceLabTask, FEATURES  # noqa: E402

BUDGET = 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("out")
    ap.add_argument("--policy-prefix", default="")
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = TextIndex(HOME / "data" / "reps_v2" / "none.npz")
    cand_texts = [c.text for c in ServiceLabTask(0, FEATURES[0], BUDGET).candidates()]
    st = ExperienceStore(a.store)
    n = 0
    for ep in st.episodes("source = 'real'"):
        if a.policy_prefix and not ep[0].behaviour.policy.startswith(a.policy_prefix):
            continue
        T = len(ep)
        obs_id = np.zeros((T + 1, 1), np.float32)
        goal_id = np.zeros((T + 1, 1), np.float32)
        aux = np.zeros((T + 1, 3), np.float32)
        acts = np.zeros((T, len(cand_texts)), np.float32)
        rews = np.zeros((T, 1), np.float32)
        dones = np.zeros((T, 1), bool)
        rl2s = np.zeros((T + 1, 1 + len(cand_texts)), np.float32)
        g = index(ep[0].objective)
        for t, s in enumerate(ep):
            assert s.t == t, "episode steps must be contiguous"
            obs_id[t, 0], goal_id[t, 0] = index(s.obs), g
            aux[t] = (t / BUDGET, 0.0, 1.0 if t == 0 else 0.0)
            a_idx = cand_texts.index(s.executed.text)
            acts[t, a_idx] = 1.0
            rews[t, 0] = s.reward
            rl2s[t + 1, 0], rl2s[t + 1, 1 + a_idx] = s.reward, 1.0
        dones[T - 1, 0] = True
        obs_id[T, 0], goal_id[T, 0] = index(ep[-1].next_obs), g
        aux[T] = (T / BUDGET, 0.0, 0.0)
        np.savez(out / f"demo_{ep[0].behaviour.policy}_{ep[0].episode}.npz", rl2s=rl2s,
                 time_idxs=np.arange(T + 1, dtype=np.int64).reshape(-1, 1), rews=rews, dones=dones, actions=acts,
                 _OBS_KEY_obs_id=obs_id, _OBS_KEY_goal_id=goal_id, _OBS_KEY_aux=aux)
        n += 1
        if a.max and n >= a.max:
            break
    print(f"{n} episodes -> {out}")


if __name__ == "__main__":
    main()
