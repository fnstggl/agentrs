"""N1 - AMAGO (UT-Austin-RPL/amago, unmodified) on ServiceLab with a swappable frozen observation representation.

Real-trajectory, off-policy, long-context actor-critic; no imagination (spec section 7: establish strategic learning
from real trajectories first). The pattern follows AMAGO's own ``examples/00_meta_frozen_lake.py``; the only
CAM-specific pieces are the environment (``envs.servicelab_meta``), the table encoder (``amago_ext.encoders``)
and the evaluation on CAM Reuse's held-out worlds with CAM Reuse's measures.

Run inside the isolated AMAGO venv, without credentials in the environment (``scripts/run_isolated.sh``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402
import amago  # noqa: E402
from amago import cli_utils  # noqa: E402
from amago.envs import AMAGOEnv  # noqa: E402
from amago.loading import DiskTrajDataset  # noqa: E402

from cam_numerical import HOME  # noqa: E402
from cam_numerical.amago_ext import encoders  # noqa: E402,F401  (registers "cam_text_table")
from cam_numerical.amago_ext.heads import SemanticActor, SemanticCritics  # noqa: E402
from cam_numerical.envs.servicelab_meta import ServiceLabMeta, eval_tasks  # noqa: E402
from cam_numerical.reps import TextIndex, OUT as REPS  # noqa: E402
from cam_numerical.evaluation import parse_range, summarize  # noqa: E402

from cam_reuse.envs.servicelab import TRAIN_FEATURES, FEATURES  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True, choices=["pca", "full", "parsed", "random", "none"])
    ap.add_argument("--seq_model", default="transformer", choices=["transformer", "rnn", "ff", "mamba"])
    ap.add_argument("--k", type=int, default=1, help="objective attempts per training lifetime (1 = Path B episodes)")
    ap.add_argument("--train_worlds", default="100-355")
    ap.add_argument("--train_features", default="train", choices=["train", "all"])
    ap.add_argument("--eval_worlds", default="0-15")
    ap.add_argument("--eval_k", type=int, default=None, help="default: 8 if k > 1 else 1 (8 separate episodes)")
    ap.add_argument("--env_steps", type=int, default=200_000, help="total training environment steps")
    ap.add_argument("--eval_every_steps", type=int, default=50_000)
    ap.add_argument("--parallel_actors", type=int, default=32)
    ap.add_argument("--batches_per_epoch", type=int, default=300)
    ap.add_argument("--episodes_per_epoch", type=int, default=1,
                    help="lifetimes per actor per epoch (AMAGO rebuilds its dataloader every epoch; larger epochs "
                         "amortise that for short episodes)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--memory_size", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--informative", action="store_true")
    ap.add_argument("--heads", default="index", choices=["index", "semantic"],
                    help="index: AMAGO's per-index output units; semantic: actions scored by their representation")
    ap.add_argument("--reps_dir", default=None, help="representation tables (default $CAM_NUM_HOME/data/reps_v2)")
    ap.add_argument("--demos", default=None, help="directory of AMAGO trajectory files from another agent's real "
                    "experience (store_to_amago.py): mixed into replay at --demo_weight (R2D3-style)")
    ap.add_argument("--demo_weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = 20
    k = args.k
    eval_k = args.eval_k or (8 if k > 1 else 1)
    steps_per_epoch_per_actor = budget * k * args.episodes_per_epoch
    steps_per_epoch = steps_per_epoch_per_actor * args.parallel_actors
    epochs = max(1, args.env_steps // steps_per_epoch)
    eval_every = max(1, args.eval_every_steps // steps_per_epoch)
    max_seq_len = budget * k
    feats = list(TRAIN_FEATURES) if args.train_features == "train" else list(FEATURES)
    reps_dir = Path(args.reps_dir) if args.reps_dir else HOME / "data" / "reps_v2"
    index = TextIndex(reps_dir / "none.npz")
    train_worlds = parse_range(args.train_worlds)
    ev_worlds = parse_range(args.eval_worlds)
    run = {"kind": "amago_servicelab", "args": vars(args), "epochs": epochs, "steps_per_epoch": steps_per_epoch,
           "eval_every_epochs": eval_every, "max_seq_len": max_seq_len, "train_features": feats,
           "amago_commit": "54c25ab6da9371614c47352f569a56c0fe938d3b", "started": time.time(),
           "code_commit": os.popen(f"git -C {HERE} rev-parse HEAD 2>/dev/null").read().strip()}
    (out / "run.json").write_text(json.dumps(run, indent=1))

    config = {}
    extra = {}
    if args.seq_model == "transformer":      # no flash-attn build here; AMAGO's exact (non-fused) attention
        from amago.nets.transformer import VanillaAttention
        extra["attention_type"] = VanillaAttention
    traj_type = cli_utils.switch_traj_encoder(config, arch=args.seq_model, memory_size=args.memory_size,
                                              layers=args.layers, **extra)
    tstep_type = cli_utils.switch_tstep_encoder(config, arch="cam_text_table", table_path=str(reps_dir / f"{args.rep}.npz"))
    expl_type = cli_utils.switch_exploration(config, strategy="egreedy", eps_start=1.0, eps_end=0.05,
                                            steps_anneal=max(1, args.env_steps // args.parallel_actors // 2),
                                            randomize_eps=True)
    agent_kw = {}
    if args.heads == "semantic":
        tp = str(reps_dir / f"{args.rep}.npz")
        config["cam_numerical.amago_ext.heads.SemanticActor.table_path"] = tp
        config["cam_numerical.amago_ext.heads.SemanticCritics.table_path"] = tp
        agent_kw = {"actor_type": SemanticActor, "critic_type": SemanticCritics}
    agent_type = cli_utils.switch_agent(config, "agent", tau=0.004, **agent_kw)
    cli_utils.use_config(config)

    def make_train():
        return AMAGOEnv(ServiceLabMeta(train_worlds, feats, k=k, budget=budget, informative=args.informative,
                                       index=index), env_name=f"servicelab_k{k}")

    order = list(TRAIN_FEATURES) + [f for f in FEATURES if f not in TRAIN_FEATURES]
    lifetimes = eval_tasks(ev_worlds, order)
    if eval_k == 1:
        per_env = [[(w, [f]) for f in seq] for w, seq in lifetimes]
    else:
        per_env = [[(w, seq)] for w, seq in lifetimes]
    per_env = (per_env * ((args.parallel_actors + len(per_env) - 1) // len(per_env)))[: args.parallel_actors]

    def eval_factories(tag: str):
        rec = out / f"eval_{tag}.jsonl"
        if rec.exists():
            rec.unlink()
        fs = []
        for i, tasks in enumerate(per_env):
            # the first len(lifetimes) envs record; duplicates (to fill parallel actors) do not
            r = str(rec) if i < len(lifetimes) else None
            fs.append(lambda tasks=tasks, r=r: AMAGOEnv(
                ServiceLabMeta(ev_worlds, order, k=eval_k, budget=budget, informative=args.informative, tasks=tasks,
                               record=r, index=index), env_name="servicelab_eval"))
        return fs, rec

    class Exp(amago.Experiment):
        def log(self, metrics_dict, key):
            super().log(metrics_dict, key)
            row = {"key": key, "epoch": int(getattr(self, "epoch", 0)), "t": time.time()}
            for kk, v in metrics_dict.items():
                try:
                    row[kk] = float(v)
                except Exception:
                    pass
            try:
                row.update({kk: float(v) for kk, v in self.x_axis_metrics().items()})
            except Exception:
                pass
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")

        def evaluate_val(self):
            # environment steps actually collected so far (AMAGO sets self.epoch only at the end of an epoch, so
            # epoch-based counts are one epoch low for every evaluation after the first)
            try:
                frames = int(self.x_axis_metrics().get("total_frames", 0))
            except Exception:
                frames = -1
            self._n_eval = getattr(self, "_n_eval", -1) + 1
            tag = f"ev{self._n_eval:03d}_{frames:09d}"
            fs, rec = eval_factories(tag)
            self.evaluate_test(fs, timesteps=budget * 8 + 2)
            summarize(rec, out, tag, frames)

    dset = DiskTrajDataset(dset_root=str(out / "buffer"), dset_name="servicelab", dset_max_size=20_000)
    if args.demos:
        from amago.loading import MixtureOfDatasets
        import shutil

        class DemoDataset(DiskTrajDataset):
            """Read-only demonstrations in the protected buffer; new rollouts never go here."""
            @property
            def save_new_trajs_to(self):
                return None

        demo_root = out / "demos"
        prot = demo_root / "demos" / "buffer" / "protected"
        prot.mkdir(parents=True, exist_ok=True)
        for f in Path(args.demos).glob("*.npz"):
            shutil.copy(f, prot / f.name)
        demo = DemoDataset(dset_root=str(demo_root), dset_name="demos", dset_max_size=10 ** 9)
        dset = MixtureOfDatasets([dset, demo], sampling_weights=[1 - args.demo_weight, args.demo_weight])
    exp = Exp(make_train_env=make_train, make_val_env=make_train, max_seq_len=max_seq_len,
              traj_save_len=max_seq_len, dataset=dset, ckpt_base_dir=str(out / "ckpt"), agent_type=agent_type,
              exploration_wrapper_type=expl_type, tstep_encoder_type=tstep_type, traj_encoder_type=traj_type,
              run_name=f"{args.rep}_{args.seq_model}_k{k}_s{args.seed}", dloader_workers=8, log_to_wandb=False,
              epochs=epochs + 1, parallel_actors=args.parallel_actors,
              train_timesteps_per_epoch=steps_per_epoch_per_actor, train_batches_per_epoch=args.batches_per_epoch,
              batch_size=args.batch_size, val_interval=eval_every, val_timesteps_per_epoch=1,
              ckpt_interval=eval_every, env_mode="sync", verbose=False, log_interval=50)
    exp.start()
    exp.learn()
    exp.evaluate_val()
    run["finished"] = time.time()
    (out / "run.json").write_text(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
