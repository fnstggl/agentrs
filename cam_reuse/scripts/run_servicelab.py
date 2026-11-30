"""Run one CAM Reuse lifetime in ServiceLab under CAM Live LC's protocol (one world, a sequence of objectives, a
decision budget per objective, every objective from an empty installation and an empty episode context).

    python run_servicelab.py --agent arrow --world 0 --objectives train6 --out DIR [--device cuda]
    python run_servicelab.py --agent arrow --world 0 --objectives test --init CKPT --init-mode weights --out DIR

Agents: arrow (Path B learner), arrow_nl (identical, learning disabled), uniform.
Writes DIR/summaries.jsonl (one row per objective), DIR/experience.sqlite (every step, common contract),
DIR/checkpoints/ (CAM Live checkpoint format; the final one always), DIR/run.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import cam_reuse  # noqa: E402
from cam_reuse.embed import EmbeddingCache, HashBackend, Projection  # noqa: E402
from cam_reuse.envs.servicelab import ServiceLabTask, lifetime_objectives, text_inventory  # noqa: E402
from cam_reuse.experience import ExperienceStore  # noqa: E402
from cam_reuse.lifetime import ArrowAgent, UniformAgent, run_objective, write_jsonl  # noqa: E402


def build_projection(emb: EmbeddingCache, cfg, cache_path: str = "") -> dict:
    """PCA of the unlabelled text inventory, computed once per embedding file and cached beside it, so every arm
    uses the identical projection."""
    import pickle
    key = f"{cfg.d_obs}-{cfg.d_goal}-{cfg.d_act}"
    p = Path(cache_path + f".proj-{key}.pkl") if cache_path else None
    if p is not None and p.exists():
        d = pickle.load(open(p, "rb"))
        return {k: Projection.from_state(v) for k, v in d.items()}
    X = emb.get(text_inventory())
    proj = {"obs": Projection.fit(X, cfg.d_obs), "goal": Projection.fit(X, cfg.d_goal),
            "act": Projection.fit(X, cfg.d_act)}
    if p is not None:
        tmp = p.with_suffix(".tmp")
        pickle.dump({k: v.state() for k, v in proj.items()}, open(tmp, "wb"))
        os.replace(tmp, p)
    return proj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=["arrow", "arrow_nl", "uniform"])
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--objectives", default="train6")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--informative", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--emb", default=str(cam_reuse.HOME / "emb" / "servicelab_ornith.pt"))
    ap.add_argument("--hash-emb", action="store_true", help="identity-only pseudo-embeddings (ablation / tests)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="checkpoint to start from")
    ap.add_argument("--init-mode", default="weights", choices=["weights", "lifetime"])
    ap.add_argument("--ckpt-every", type=int, default=8, help="objectives between checkpoints (0: final only)")
    ap.add_argument("--cfg", default="", help="JSON overrides of ArrowConfig")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    from cam_reuse.path_b.arrow_agent import ArrowConfig, ArrowLearner

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summaries.jsonl").exists():
        raise SystemExit(f"{out} already has results; use a new --out")
    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    emb = EmbeddingCache(None, HashBackend(256)) if a.hash_emb else EmbeddingCache(a.emb)
    over = json.loads(a.cfg) if a.cfg else {}
    if a.init and not a.cfg:            # the architecture of the checkpoint (its arch_signature), this run's device/seed
        sig = json.load(open(Path(a.init) / "state.json"))["arch_signature"]
        fields = set(ArrowConfig.__dataclass_fields__)
        over = {k: (tuple(v) if k == "latent" else v) for k, v in sig.items() if k in fields and k not in ("seed",)}
        over["obs_chunks"] = 0          # the observational buffer is not part of a lifetime that starts from weights
        over["bc_coef"] = 0.0
    over["device"] = a.device
    cfg = ArrowConfig(seed=a.seed, **over)
    rng = np.random.default_rng(a.seed + 1000 * a.world)
    agent = None
    learner = None
    if a.agent == "uniform":
        agent = UniformAgent()
    else:
        learner = ArrowLearner(cfg, emb, build_projection(emb, cfg, "" if a.hash_emb else a.emb),
                               learn=(a.agent == "arrow"))
        if a.init:
            learner.load(a.init, weights_only=(a.init_mode == "weights"))
        agent = ArrowAgent(learner, name=a.agent)
    feats = lifetime_objectives(a.objectives)
    lifetime = f"{a.agent}-w{a.world}-s{a.seed}"
    run = {"agent": a.agent, "world": a.world, "objectives": feats, "budget": a.budget, "seed": a.seed,
           "init": a.init, "init_mode": a.init_mode, "informative": a.informative, "device": a.device,
           "emb": "hash" if a.hash_emb else a.emb, "cfg": asdict(cfg), "commit": commit, "started": time.time()}
    json.dump(run, open(out / "run.json", "w"), indent=1, default=str)
    store = ExperienceStore(out / "experience.sqlite")
    store.set_meta("run", run)
    model_info = {"learner": a.agent, "code": commit, "embeddings": run["emb"]}
    for i, f in enumerate(feats):
        task = ServiceLabTask(a.world, f, budget=a.budget, informative=a.informative)
        s = run_objective(agent, task, lifetime=lifetime, index=i, rng=rng, store=store, model_info=model_info)
        row = asdict(s)
        if learner is not None:
            row["extra"] = {"n_updates": learner.n_updates, "n_env_steps": learner.n_env_steps,
                            **{k: v for k, v in learner.metrics.items()}}
        write_jsonl(out / "summaries.jsonl", [row])
        print(f"[{lifetime}] obj {i:2d} {f:18s} ach={int(s.achieved)} t={s.t_achieved} ret={s.verified_return:.3f} "
              f"good={s.chose_good:.2f} upd={row['extra'].get('n_updates', 0) if row['extra'] else 0} "
              f"{s.seconds:.1f}s", flush=True)
        if learner is not None and a.ckpt_every and (i + 1) % a.ckpt_every == 0 and i + 1 < len(feats):
            learner.save(str(out / "checkpoints"), notes=f"after objective {i}")
    if learner is not None:
        p = learner.save(str(out / "checkpoints"), notes="final")
        run["final_checkpoint"] = p
    run["finished"] = time.time()
    json.dump(run, open(out / "run.json", "w"), indent=1, default=str)
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
