"""N6 - AMAGO (unmodified) on Crucible's hidden-mechanism families: long-context off-policy actor-critic over real
trajectories, continuous levers. Train on fresh worlds of the 6 training families (Crucible's training seed range);
evaluate on the fixed validated tasks of ``crucible_eval_tasks.py`` (new worlds of the training families, and the 4
held-out validation families), Crucible's normalised score. Same harness conventions as train_amago_servicelab.py.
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

from cam_numerical.envs.crucible_mech import CrucibleMech  # noqa: E402
from crucible.research.tasks import eval_tasks, families_by  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_model", default="transformer", choices=["transformer", "ff", "rnn"])
    ap.add_argument("--env_steps", type=int, default=2_000_000)
    ap.add_argument("--eval_every_steps", type=int, default=100_000)
    ap.add_argument("--n_eval", type=int, default=4)
    ap.add_argument("--eval_offset", type=int, default=400)
    ap.add_argument("--batches_per_epoch", type=int, default=94)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--memory_size", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = eval_tasks(families_by("train"), a.n_eval, offset=a.eval_offset, workers=16, skip_failures=True)
    va = eval_tasks(families_by("val"), a.n_eval, offset=a.eval_offset, workers=16, skip_failures=True)
    ev = tr + va
    actors = len(ev)                                  # AMAGO evaluates with one env per parallel actor
    horizon = 160
    spe_actor = horizon
    spe = spe_actor * actors
    epochs = max(1, a.env_steps // spe)
    eval_every = max(1, a.eval_every_steps // spe)
    run = {"kind": "amago_crucible", "args": vars(a), "epochs": epochs, "steps_per_epoch": spe, "actors": actors,
           "eval_tasks": [t.id for t in ev], "amago_commit": "54c25ab6da9371614c47352f569a56c0fe938d3b",
           "started": time.time()}
    (out / "run.json").write_text(json.dumps(run, indent=1))

    config = {}
    extra = {}
    if a.seq_model == "transformer":
        from amago.nets.transformer import VanillaAttention
        extra["attention_type"] = VanillaAttention
    traj_type = cli_utils.switch_traj_encoder(config, arch=a.seq_model, memory_size=a.memory_size, layers=a.layers,
                                              **extra)
    tstep_type = cli_utils.switch_tstep_encoder(config, arch="ff", n_layers=2, d_hidden=256, d_output=128,
                                                normalize_inputs=False)
    expl_type = cli_utils.switch_exploration(config, strategy="egreedy", eps_start=1.0, eps_end=0.05,
                                            steps_anneal=max(1, a.env_steps // actors // 2), randomize_eps=True)
    agent_type = cli_utils.switch_agent(config, "agent", tau=0.004)
    cli_utils.use_config(config)

    seed0 = 10_000 * (a.seed + 1)

    def make_train(i=[0]):
        i[0] += 1
        return AMAGOEnv(CrucibleMech(families_by("train"), start=seed0 + 1000 * i[0]), env_name="crucible_train")

    def eval_factories(tag: str):
        rec = out / f"eval_{tag}.jsonl"
        if rec.exists():
            rec.unlink()
        return [(lambda t=t: AMAGOEnv(CrucibleMech(tasks=[t], record=str(rec)), env_name="crucible_eval"))
                for t in ev], rec

    def summarize(rec: Path, tag: str, frames: int) -> None:
        rows = [json.loads(l) for l in open(rec)] if rec.exists() else []
        s = {"tag": tag, "env_steps": frames, "n": len(rows)}
        for name, sel in (("train_families", [r for r in rows if r.get("split") == "train"]),
                          ("val_families", [r for r in rows if r.get("split") == "val"])):
            sc = [r["score"] for r in sel if r.get("score") is not None]
            if sc:
                s[f"{name}_score"] = float(np.mean(sc))
                s[f"{name}_success"] = float(np.mean([bool(r.get("success")) for r in sel]))
                s[f"{name}_n"] = len(sc)
        with open(out / "eval_summary.jsonl", "a") as f:
            f.write(json.dumps(s) + "\n")
        print("EVAL", json.dumps(s), flush=True)

    class Exp(amago.Experiment):
        def evaluate_val(self):
            try:
                frames = int(self.x_axis_metrics().get("total_frames", 0))
            except Exception:
                frames = -1
            self._n_eval = getattr(self, "_n_eval", -1) + 1
            tag = f"ev{self._n_eval:03d}_{frames:09d}"
            fs, rec = eval_factories(tag)
            self.evaluate_test(fs, timesteps=horizon + 2)
            summarize(rec, tag, frames)

    dset = DiskTrajDataset(dset_root=str(out / "buffer"), dset_name="crucible", dset_max_size=20_000)
    exp = Exp(make_train_env=make_train, make_val_env=make_train, max_seq_len=horizon, traj_save_len=horizon,
              dataset=dset, ckpt_base_dir=str(out / "ckpt"), agent_type=agent_type,
              exploration_wrapper_type=expl_type, tstep_encoder_type=tstep_type, traj_encoder_type=traj_type,
              run_name=f"crucible_{a.seq_model}_s{a.seed}", dloader_workers=8, log_to_wandb=False,
              epochs=epochs + 1, parallel_actors=actors, train_timesteps_per_epoch=spe_actor,
              train_batches_per_epoch=a.batches_per_epoch, batch_size=a.batch_size, val_interval=eval_every,
              val_timesteps_per_epoch=1, ckpt_interval=eval_every, env_mode="sync", verbose=False, log_interval=50)
    exp.start()
    exp.learn()
    exp.evaluate_val()
    run["finished"] = time.time()
    (out / "run.json").write_text(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
