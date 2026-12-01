"""N2 - DreamerV3 (NM512/dreamerv3-torch @ 6ef8646, unmodified) on ServiceLab: imagination actor-critic with a
faithful DreamerV3 (continuation-weighted imagination, slow critic, twohot symlog reward / value, return
normalisation, unimix actor), against the AMAGO real-trajectory arms on the same tables, worlds and evaluation.

Only the environment factory (``dreamer.make_env``) and the evaluation hook (``tools.simulate`` for ``is_eval``: fixed
held-out worlds, records, summary) are replaced; ``dreamer.main`` runs as upstream. Configuration: upstream
``defaults`` with vector-observation encoder / decoder (``mlp_keys: vector``), the changes listed in ``OVERRIDES``.

Run inside venvs/dreamer via scripts/run_isolated.sh.
"""
from __future__ import annotations

import argparse
import functools
import json
import pathlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from cam_numerical import HOME  # noqa: E402

UP = HOME / "upstream" / "dreamerv3-torch"
sys.path.insert(0, str(UP))

import ruamel.yaml as yaml  # noqa: E402
import tools  # noqa: E402  (dreamerv3-torch)
import dreamer  # noqa: E402  (dreamerv3-torch)

from cam_numerical.envs.dreamer_servicelab import DreamerServiceLab  # noqa: E402
from cam_reuse.envs.servicelab import TRAIN_FEATURES, FEATURES  # noqa: E402
from cam_numerical.evaluation import parse_range, summarize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True, choices=["pca", "full", "parsed", "random", "none"])
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--train_worlds", default="100-355")
    ap.add_argument("--eval_worlds", default="0-15")
    ap.add_argument("--env_steps", type=int, default=1_000_000)
    ap.add_argument("--eval_every_steps", type=int, default=100_000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--train_ratio", type=int, default=32)
    ap.add_argument("--batch_length", type=int, default=None, help="default: 64 for k=1, 20*k+4 for k>1")
    ap.add_argument("--size", default="M", choices=["S", "M"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfgs = yaml.YAML(typ="safe", pure=True).load((UP / "configs.yaml").read_text())
    config = dict(cfgs["defaults"])
    budget = 20
    OVERRIDES = {
        "logdir": str(out), "task": "servicelab_x", "seed": a.seed, "steps": a.env_steps,
        "eval_every": a.eval_every_steps, "log_every": 10_000, "envs": a.envs, "parallel": False,
        "eval_episode_num": 1, "time_limit": 10 ** 9, "action_repeat": 1, "prefill": 2500,
        "train_ratio": a.train_ratio, "batch_size": 16,
        "batch_length": a.batch_length or (64 if a.k == 1 else budget * a.k + 4),
        "compile": False, "video_pred_log": False, "device": "cuda:0",
        "dataset_size": 1_000_000,
        "encoder": {**config["encoder"], "mlp_keys": "vector", "cnn_keys": "$^"},
        "decoder": {**config["decoder"], "mlp_keys": "vector", "cnn_keys": "$^"},
        # discrete actions exactly as upstream's own discrete configs (atari100k / crafter)
        "actor": {**config["actor"], "dist": "onehot", "std": "none"},
        "imag_gradient": "reinforce",
    }
    if a.size == "S":       # DreamerV3 "small": deter 512 / units 512 are the defaults; S shrinks the MLPs
        OVERRIDES.update({"units": 256, "dyn_deter": 256})
        OVERRIDES["encoder"]["mlp_units"] = 256
        OVERRIDES["decoder"]["mlp_units"] = 256
    config.update(OVERRIDES)
    parser = argparse.ArgumentParser()
    for key, value in sorted(config.items(), key=lambda x: x[0]):
        arg_type = tools.args_type(value)
        parser.add_argument(f"--{key}", type=arg_type, default=arg_type(value))
    cfg = parser.parse_args([])
    for k_, v in config.items():
        setattr(cfg, k_, v)

    train_worlds = parse_range(a.train_worlds)
    ev_worlds = parse_range(a.eval_worlds)[: a.envs]
    order = list(TRAIN_FEATURES) + [f for f in FEATURES if f not in TRAIN_FEATURES]
    eval_envs_ref = []
    steps_per_epoch = 1

    def make_env(config, mode, id):
        if mode == "train":
            env = DreamerServiceLab(a.rep, train_worlds, TRAIN_FEATURES, k=a.k, seed=a.seed * 1000 + id)
        else:
            w = ev_worlds[id % len(ev_worlds)]
            tasks = [(w, [f]) for f in order] if a.k == 1 else [(w, order)]
            env = DreamerServiceLab(a.rep, ev_worlds, order, k=a.k if a.k > 1 else 1, tasks=tasks, seed=id)
            eval_envs_ref.append(env)
        from envs import wrappers  # dreamerv3-torch
        env = wrappers.OneHotAction(env)
        env = wrappers.SelectAction(env, key="action")
        env = wrappers.UUID(env)
        return env

    orig_sim = tools.simulate
    state = {"n": 0}

    def simulate(agent, envs, cache, directory, logger, is_eval=False, limit=None, steps=0, episodes=0,
                 state_=None, **kw):
        if not is_eval:
            return orig_sim(agent, envs, cache, directory, logger, is_eval=False, limit=limit, steps=steps,
                            episodes=episodes, state=kw.pop("state", state_), **kw)
        tag = f"ep{state['n']:05d}"
        rec = out / f"eval_{tag}.jsonl"
        for e in eval_envs_ref:          # a fresh pass over the fixed tasks, recorded once
            e.env.record = str(rec)
            e.env._task_i = 0
        orig_sim(agent, envs, cache, directory, logger, is_eval=True, steps=len(envs) * (budget * 8 + 1))
        env_steps = int(logger.step)
        summarize(rec, out, tag, env_steps)
        state["n"] += 1
        return None

    dreamer.make_env = make_env
    tools.simulate = simulate
    dreamer.tools.simulate = simulate
    run = {"kind": "dreamer_servicelab", "args": vars(a), "dreamerv3_torch_commit": "6ef8646d807cd10ce0c88e10a7e943211e7fc44c",
           "config": {k_: (str(v) if not isinstance(v, (int, float, str, bool, dict)) else v) for k_, v in config.items()},
           "started": time.time()}
    (out / "run.json").write_text(json.dumps(run, indent=1, default=str))
    dreamer.main(cfg)
    run["finished"] = time.time()
    (out / "run.json").write_text(json.dumps(run, indent=1, default=str))


if __name__ == "__main__":
    main()
