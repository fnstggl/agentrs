"""Ornith's contextual representations of stored decisions (CAM Reuse, mechanism III: rich numerical experience).

For every decision in one or more experience stores written by ``envs.textenv.run_episodes`` the exact decision
context is rebuilt (objective, tools, history of calls and responses, observation) and Ornith (frozen, no adapter)
reads prompt + the response it generated; the hidden states of selected layers are kept at the last prompt token
(state s) and at the last response token (state-action (s, a)). Labels are the stored, independently verified
consequences: immediate verified progress, failure class, return-to-go (realised_return, gamma 0.9), whether the
episode's objective was eventually achieved. Nothing here is imagined.

    python extract_states.py --stores A/experience.sqlite [...] --out states.pt [--layers 8,16,24,32] [--max 12000]
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import torch  # noqa: E402

import cam_reuse  # noqa: E402,F401
from cam_live.predict.lc import realised_return  # noqa: E402
from cam_reuse.envs.families import make_task  # noqa: E402
from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402

FAIL = ["none", "info", "failed", "invalid", "noop", "dependency", "incompatible"]


def parse_env(env: str):
    parts = env.split(":")
    if parts[0] == "servicelab":
        return "servicelab", int(parts[1][1:]), parts[-1]
    return parts[0], int(parts[1][1:]), None


def episodes(paths):
    for p in paths:
        db = sqlite3.connect(p)
        eps = defaultdict(list)
        for ep, t, body in db.execute("select episode, t, body from steps order by episode, t"):
            eps[(p, ep)].append(json.loads(body))
        for k, steps in eps.items():
            yield k, steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="8,16,24,32")
    ap.add_argument("--max", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    recs = []
    for (path, ep), steps in episodes(a.stores):
        if any("call" not in s.get("extra", {}) for s in steps):
            continue                                            # needs the typed calls to rebuild contexts exactly
        fam, seed, variant = parse_env(steps[0]["env"])
        rewards = [float(s["reward"]) for s in steps]
        t_ach = next((s["t"] for s in steps if s["achieved"]), None)
        task = make_task(fam, seed, variant)
        names = {x["function"]["name"] for x in task.tools}
        hist = []
        for k, s in enumerate(steps):
            call = s["extra"]["call"]
            recs.append({"store": path, "episode": ep, "family": fam, "seed": seed, "t": s["t"],
                         "objective": s["objective"], "hist": list(hist), "obs": s["obs"],
                         "response": s["behaviour"]["generated"], "reward": rewards[k],
                         "progress": float(rewards[k] > 1e-9), "fail": s["failure_class"],
                         "rtg": realised_return(k, rewards, t_ach, 0.9), "ep_achieved": float(t_ach is not None),
                         "t_frac": s["t"] / max(1, task.budget), "tools_family": fam, "variant": variant})
            c = call if call and call.get("name") in names else {"name": (call or {}).get("name", "none"),
                                                                    "arguments": (call or {}).get("arguments", {})}
            hist.append((c, s["next_obs"]))
    random.Random(a.seed).shuffle(recs)
    recs = recs[:a.max]
    print(f"{len(recs)} decisions", flush=True)
    P = OrnithPolicy("cuda")
    tools = {}
    feats_s, feats_sa = [], []
    with torch.no_grad():
        for i, r in enumerate(recs):
            key = (r["family"], r["seed"], r["variant"])
            if key not in tools:
                tools[key] = make_task(*key).tools
            prompt = P.render(P.messages(r["objective"], r["hist"], r["obs"], ""), tools[key])
            pid = P.tok(prompt, add_special_tokens=False).input_ids
            rid = P.tok(r["response"], add_special_tokens=False).input_ids[:160] or [P.tok.eos_token_id]
            ids = torch.tensor([pid + rid], device="cuda")
            hs = P.model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
            feats_s.append(torch.stack([hs[l][0, len(pid) - 1] for l in layers]).to(torch.float16).cpu())
            feats_sa.append(torch.stack([hs[l][0, -1] for l in layers]).to(torch.float16).cpu())
            if i % 500 == 0:
                print(f"{i}/{len(recs)}", flush=True)
    meta = [{k: v for k, v in r.items() if k not in ("hist", "objective", "obs")} for r in recs]
    torch.save({"layers": layers, "s": torch.stack(feats_s), "sa": torch.stack(feats_sa), "meta": meta,
                "fail_classes": FAIL}, a.out)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
