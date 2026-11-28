"""PS: has the semantic channel of real CAM checkpoints collapsed? For distinct texts of a run's own store, compare
the tokenizer's content vectors, the tokens and single-item beliefs under the initial weights and under the
checkpoint's weights (read-only copies; the run directories are only read).

Metrics over the texts (rows): mean pairwise relative distance ||u_i - u_j|| / mean ||u||, and the participation
ratio (effective rank) of the centred matrix.

    python ps_collapse.py --run RUN_DIR[,RUN_DIR] --out OUT.json [--n-texts 96]     (GPU; inside the shared lock)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from typing import Any, Dict, List

import torch


def texts_of(store: str, n: int) -> List[str]:
    work = tempfile.mkdtemp(prefix="ps_collapse_")
    for suffix in ("", "-wal"):
        if os.path.exists(store + suffix):
            shutil.copyfile(store + suffix, os.path.join(work, "s.sqlite" + suffix))
    if os.path.isdir(store + ".blobs"):
        shutil.copytree(store + ".blobs", os.path.join(work, "s.sqlite.blobs"))
    from cam_live.credit.replay import SqliteExperienceStore
    st = SqliteExperienceStore(os.path.join(work, "s.sqlite"), durable=False)
    con = sqlite3.connect(os.path.join(work, "s.sqlite"))
    refs = [r[0] for r in con.execute("SELECT ref FROM items")]
    seen, out = set(), []
    for it in st.items(refs, missing_ok=True):
        t = (it.text or "").strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    st.close()
    shutil.rmtree(work, ignore_errors=True)
    step = max(1, len(out) // n)
    return out[::step][:n]


def stats(u: torch.Tensor) -> Dict[str, float]:
    u = u.double()
    d = torch.cdist(u, u)
    n = u.shape[0]
    mean_norm = float(u.norm(dim=1).mean())
    pair = float(d.sum() / (n * (n - 1))) / max(mean_norm, 1e-12)
    c = u - u.mean(0, keepdim=True)
    s = torch.linalg.svdvals(c)
    pr = float((s.pow(2).sum() ** 2) / s.pow(4).sum().clamp_min(1e-30))
    return {"pairwise_rel_distance": pair, "effective_rank": pr}


@torch.no_grad()
def measure(model: Any, texts: List[str]) -> Dict[str, Any]:
    from cam_live.contracts import ExperienceItem, ItemKind
    items = [[ExperienceItem(kind=ItemKind.OBSERVATION, text=t, ts=1.0e9, ref=f"t{i}")] for i, t in enumerate(texts)]
    batch = model._to_device(model.exp.tokenizer.collate(items))
    sem = model._semantic(batch, False)
    content = model.exp.tokenizer.content(sem, batch["has_text"])[:, 0]
    tok = model.tokenize(items)
    b = model.core_forward(tok, None).b
    return {"semantic": stats(sem[:, 0]), "content": stats(content), "token": stats(tok.x[:, 0]), "belief": stats(b)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-texts", type=int, default=96)
    ap.add_argument("--no-lock", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    from cam_live.config import CamLiveConfig
    from cam_live.nn.model import build_model
    from safetensors.torch import load_file
    import contextlib
    lock = contextlib.nullcontext()
    if not a.no_lock:
        from cam_live.nn.gpu import gpu_lock
        lock = gpu_lock(timeout_s=4 * 3600.0, min_free_gb=10.0)
    res: Dict[str, Any] = {}
    with lock:
        cfg = CamLiveConfig.load()
        cfg.device = "cuda"
        model = build_model(cfg)
        init = {k: v.clone() for k, v in model.trainable_state().items()}
        for run in a.run.split(","):
            ck = os.path.join(run, "checkpoints", open(os.path.join(run, "checkpoints", "LATEST")).read().strip())
            store = os.path.join(run, "learner", "experience.sqlite")
            texts = texts_of(store, a.n_texts)
            model.load_trainable_state(init, strict=False)
            m0 = measure(model, texts)
            trained = {}
            for g in ("experiential", "semantic_adapters"):
                f = os.path.join(ck, "weights", f"{g}.safetensors")
                if os.path.exists(f):
                    trained.update(load_file(f))
            rep = model.load_trainable_state(trained, strict=False)
            m1 = measure(model, texts)
            res[run] = {"checkpoint": ck, "n_texts": len(texts), "initial": m0, "trained": m1,
                        "loaded": len(trained), "missing_after_load": len(rep["missing"])}
            print(json.dumps({"run": run, "n_texts": len(texts),
                              "content_pairwise": [m0["content"]["pairwise_rel_distance"], m1["content"]["pairwise_rel_distance"]],
                              "content_rank": [m0["content"]["effective_rank"], m1["content"]["effective_rank"]],
                              "belief_pairwise": [m0["belief"]["pairwise_rel_distance"], m1["belief"]["pairwise_rel_distance"]]}),
                  flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
