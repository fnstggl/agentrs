"""EU part B: can CAM's full-size experiential network learn consequences that need its history, from its own
recorded experience? Offline training on some stores, measurement on a held-out store (never trained on).

Model: the real CamLiveModel (50m core, encoders, trunk, feature map, world / content heads, the EU consequence
head) on the real Qwen3-4B embeddings of every text (cache from eu_embed.py; the language model itself is not
loaded, LoRA stays at its zero initialisation = what a fresh agent computes). Initialisation: the configured seed.

Arms (same seed, same batches):
  wm          the agent's frequent prediction providers as configured (world model + fast prior + content)
  cq_z        wm + ConsequenceLoss with the head reading z only (no readout): the right targets, current representation
  cq          wm + ConsequenceLoss with the action-conditioned history readout
  cq_cut3     cq, every context (training and measurement) cut to goal / tools + newest 3 items
  cq_free     cq, contexts cut to goal / tools only (history-free)
Measured on the held-out store's executed records (needs_approval skipped): AUC / NLL / Brier of p(ok), AUC of
p(refused), AUC of p(new result); the world model's action.succeeded head; heuristics from the objective's own
earlier records.

    python eu_replay.py --train a,b,... --test c --arms wm,cq --epochs 8 --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import Cut, auc, boot_auc_diff, brier, build, nll_bin, open_store  # noqa: E402

DS = "/workspace/camlive/runs/cam_live/eu/data"


def store_path(name: str) -> str:
    """The EU copy when it exists, else the original run's store (the copies were pruned 2026-11-29)."""
    import os
    R = "/workspace/camlive/runs/cam_live"
    if name.startswith("la_"):                       # LA's workshop runs (read-only copies)
        return f"{DS}/la/{name[3:]}/experience.sqlite"
    if name.startswith("snap_"):                     # EU's snapshot of a run's learner store (runs that were still live)
        return f"/workspace/camlive/runs/cam_live/eu/ornith/snap/{name[5:]}/agent/learner/experience.sqlite"
    if name.startswith("bb_"):                       # BB's competence runs (e.g. the Ornith CAM loop)
        return f"{R}/cb/bb/{name[3:]}/agent/learner/experience.sqlite"
    if name.startswith("live_"):
        p = f"{DS}/live/discord-100-planning-20261128T{name[5:]}/learner/experience.sqlite"
        return p if os.path.exists(p) else f"{R}/live/discord-100-planning-20261128T{name[5:]}/learner/experience.sqlite"
    rest = name[4:]
    for pre in ("ev_", "gpu_head_", "gpu_sustained_", "gpu_", "staging_"):
        if rest.startswith(pre):
            sub = pre.rstrip("_").replace("_", "/")
            p = f"{DS}/staging/{sub}/{rest[len(pre):]}/agent/learner/experience.sqlite"
            if os.path.exists(p):
                return p
            base = f"{R}/ct/staging" if sub == "staging" else f"{R}/cb/{sub}"
            return f"{base}/{rest[len(pre):]}/agent/learner/experience.sqlite"
    raise ValueError(name)


WRITE_HINTS = ("create", "modify", "delete", "edit", "send", "post", "update", "set_", "add_", "remove", "ban",
               "kick", "pin", "invite")


def is_write(op: str) -> bool:
    tail = op.split(".", 1)[-1]
    return op.startswith("discord.") and any(tail.startswith(h) for h in WRITE_HINTS)


def executed(recs: List[Any]) -> List[Any]:
    from cam_live.predict.consequence import outcome_class
    return [r for r in recs if r.result is not None and outcome_class(r.result.status) is not None]


def heuristics(recs: List[Any]) -> Dict[str, Dict[str, float]]:
    """Per exp_id: rule, op_last, key_last, op_rate (p(ok)); rep_seen / count-based novelty (p(new))."""
    from cam_live.predict.candidates import content_key
    from cam_live.predict.consequence import result_identity
    out: Dict[str, Dict[str, float]] = {}
    st: Dict[str, Any] = {}
    for r in sorted(recs, key=lambda r: (r.decision.ts, r.exp_id)):
        s = st.setdefault(r.objective_id, {"op": defaultdict(list), "key": defaultdict(list), "lw": None,
                                           "sig": set(), "ksig": defaultdict(set)})
        a = r.decision.chosen
        op, key = a.operation, content_key(a)
        oph, kh = s["op"][op], s["key"][key]
        w = is_write(op)
        ch = next((c for c in r.decision.candidates if c.action.action_id == a.action_id), None)
        nl = (ch.extras or {}).get("novelty_logp") if ch is not None else None
        out[r.exp_id] = {"rule": 0.2 if (w and s["lw"] == "denied") else 0.8,
                         "op_last": oph[-1] if oph else 0.5, "key_last": kh[-1] if kh else (oph[-1] if oph else 0.5),
                         "op_rate": (1 + sum(oph)) / (2 + len(oph)), "rep_seen_new": 0.0 if kh else 1.0,
                         "count_novelty": math.exp(nl) if nl is not None else None,
                         "recorded_p_exec": next((p.dist.mean for p in ch.predictions
                                                  if p.query.metric == "action.succeeded"), None) if ch else None}
        y = 1 if str(r.result.status) == "ok" else 0
        oph.append(y)
        kh.append(y)
        if w:
            s["lw"] = str(r.result.status)
    return out


def novelty_targets(recs: List[Any]) -> Dict[str, float]:
    from cam_live.predict.consequence import result_identity
    out, seen = {}, defaultdict(set)
    for r in sorted(recs, key=lambda r: (r.decision.ts, r.exp_id)):
        sig = result_identity(r.result)
        out[r.exp_id] = 0.0 if sig in seen[r.objective_id] else 1.0
        seen[r.objective_id].add(sig)
    return out


@torch.no_grad()
def measure(model: Any, heads: Any, store: Any, recs: List[Any], cut: Any, use_cq: bool, cfg_cq: Any
            ) -> Dict[str, Any]:
    from cam_live.learning_api import encode_decisions
    from cam_live.predict.consequence import consequence_forward, ensure_consequence_head
    from cam_live.predict.heads import world_batch
    from cam_live.predict.providers import record_rows
    rows: Dict[str, Dict[str, float]] = {}
    with Cut(model, cut):
        for i in range(0, len(recs), 16):
            chunk = recs[i:i + 16]
            batch = encode_decisions(model, store, chunk, grad=False)
            rr = record_rows(chunk)
            keep = [k for k, row in enumerate(rr) if row]
            if keep:
                wb = world_batch(model, heads, batch.z_chosen[keep], [rr[k] for k in keep])
                for jj, k in enumerate(keep):
                    q = next((j for j, (qq, _) in enumerate(rr[k]) if qq.metric == "action.succeeded"), None)
                    if q is not None:
                        rows.setdefault(chunk[k].exp_id, {})["wm_p_ok"] = float(
                            torch.sigmoid(wb.out.logit[:, jj, 0, q].double()).mean())
            if use_cq:
                head = ensure_consequence_head(model, cfg_cq)
                out = consequence_forward(model, head, store, chunk)
                cp = out.class_probs()[:, 0].cpu()
                pn = out.p_new()[:, 0].cpu()
                for k, r in enumerate(chunk):
                    d = rows.setdefault(r.exp_id, {})
                    d.update(cq_p_ok=float(cp[k, 0]), cq_p_refused=float(cp[k, 1]), cq_p_failed=float(cp[k, 2]),
                             cq_p_new=float(pn[k]))
    return rows


def scores(recs: List[Any], pred: Dict[str, Dict[str, float]], heur: Dict[str, Dict[str, float]],
           nov: Dict[str, float]) -> Dict[str, Any]:
    ys = {r.exp_id: (1 if str(r.result.status) == "ok" else 0) for r in recs}
    ref = {r.exp_id: (1 if str(r.result.status) == "denied" else 0) for r in recs}
    out: Dict[str, Any] = {"n": len(recs), "base_rate_ok": sum(ys.values()) / max(1, len(ys)),
                           "n_refused": sum(ref.values()), "base_rate_new": sum(nov.values()) / max(1, len(nov))}
    srcs = {}
    for k in ("wm_p_ok", "cq_p_ok"):
        srcs[k] = {e: pred[e][k] for e in pred if k in pred[e]}
    for k in ("rule", "op_last", "key_last", "op_rate", "recorded_p_exec"):
        srcs["h_" + k] = {e: heur[e][k] for e in heur if heur[e].get(k) is not None}
    for k, m in srcs.items():
        pairs = [(m[e], ys[e]) for e in m if e in ys]
        out[f"ok:{k}"] = {"auc": auc(pairs), "nll": nll_bin(pairs), "brier": brier(pairs), "n": len(pairs)}
    if any("cq_p_refused" in pred[e] for e in pred):
        pairs = [(pred[e]["cq_p_refused"], ref[e]) for e in pred if "cq_p_refused" in pred[e]]
        out["refused:cq"] = {"auc": auc(pairs), "nll": nll_bin(pairs)}
        pairs = [(pred[e]["cq_p_new"], int(nov[e])) for e in pred if "cq_p_new" in pred[e]]
        out["new:cq"] = {"auc": auc(pairs), "nll": nll_bin(pairs), "brier": brier(pairs)}
    for k in ("rep_seen_new", "count_novelty"):
        pairs = [(heur[e][k], int(nov[e])) for e in heur if heur[e].get(k) is not None]
        out[f"new:h_{k}"] = {"auc": auc(pairs), "nll": nll_bin(pairs), "brier": brier(pairs), "n": len(pairs)}
    # refusal heuristics: 1 - p_ok of the rules
    for k in ("rule", "op_last"):
        pairs = [(1 - heur[e][k], ref[e]) for e in heur]
        out[f"refused:h_{k}"] = {"auc": auc(pairs)}
    if any("cq_p_ok" in pred[e] for e in pred):
        es = [e for e in pred if "cq_p_ok" in pred[e]]
        out["cq_minus_op_last_auc"] = boot_auc_diff([pred[e]["cq_p_ok"] for e in es], [heur[e]["op_last"] for e in es],
                                                    [ys[e] for e in es])
        out["cq_minus_rule_auc"] = boot_auc_diff([pred[e]["cq_p_ok"] for e in es], [heur[e]["rule"] for e in es],
                                                 [ys[e] for e in es])
    return out


def run_arm(a: Any, cfg: Any, arm: str, train: List[str], test: List[str]) -> Dict[str, Any]:
    from cam_live.learning_api import encode_decisions
    from cam_live.nn.api import GROUP_EXPERIENTIAL, GROUP_HEADS
    from cam_live.predict.consequence import ConsequenceConfig, ConsequenceLoss, ensure_consequence_head
    from cam_live.predict.content import ContentLoss, ensure_content_head
    from cam_live.predict.heads import attach_heads
    from cam_live.predict.providers import FastPriorLoss, WorldModelLoss
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    if "_cb" in arm:                                        # 3A: belief centering before the trunk
        import copy as _copy
        cfg = _copy.deepcopy(cfg)
        cfg.sections["representation"] = {**dict(cfg.sections.get("representation", {})), "center_belief": True}
    model = build(cfg, a.cache, a.device)
    heads = attach_heads(model)
    ensure_content_head(model)
    use_cq = arm.startswith("cq")
    ccfg = ConsequenceConfig.from_cfg(cfg)
    ccfg = ConsequenceConfig(**{**ccfg.__dict__, "enabled": True, "readout": not arm.startswith("cq_z"),
                                "collapse_weight": 0.04 if arm.endswith(("_ac", "_acb")) else 0.0,
                                "collapse_on": "b" if arm.endswith("_acb") else "z"})
    if use_cq:
        ensure_consequence_head(model, ccfg)
    cut = {"cq_cut3": 3, "cq_free": 0}.get(arm)
    if arm.startswith("cq") and arm.endswith(("_ac", "_acb", "_cb")):
        cut = None
    provs: List[Any] = [WorldModelLoss(heads), FastPriorLoss(heads), ContentLoss(heads)]
    if use_cq:
        provs.append(ConsequenceLoss(heads, ccfg))
    groups = model.param_groups()
    o = cfg.optim
    pe = [p for p in groups[GROUP_EXPERIENTIAL] if p.requires_grad]
    ph = [p for p in groups[GROUP_HEADS] if p.requires_grad]
    opt = torch.optim.AdamW([{"params": pe, "lr": o.lr_experiential}, {"params": ph, "lr": o.lr_heads}],
                            weight_decay=0.0)
    stores = {n: open_store(store_path(n)) for n in train + test}
    recs = {n: executed(sorted(stores[n].all(), key=lambda r: (r.decision.ts, r.exp_id))) for n in stores}
    t0 = time.time()
    log: List[Dict[str, Any]] = []
    rng = random.Random(a.seed)
    tr = [(n, r) for n in train for r in recs[n]]

    def evaluate(tag: str) -> Dict[str, Any]:
        res = {}
        for n in test:
            pred = measure(model, heads, stores[n], recs[n], cut, use_cq, ccfg)
            res[n] = scores(recs[n], pred, heuristics(recs[n]), novelty_targets(recs[n]))
        return res

    hist = []
    for ep in range(a.epochs):
        rng.shuffle(tr)
        by: Dict[str, List[Any]] = defaultdict(list)
        for n, r in tr:
            by[n].append(r)
        batches = []
        for n, rs in by.items():
            for i in range(0, len(rs), a.batch):
                batches.append((n, rs[i:i + a.batch]))
        rng.shuffle(batches)
        ep_loss = defaultdict(float)
        for n, chunk in batches:
            with Cut(model, cut):
                batch = encode_decisions(model, stores[n], chunk, with_next=True)
                opt.zero_grad(set_to_none=True)
                total = None
                for p in provs:
                    l, m = p.loss(model, batch, stores[n])
                    if l is None:
                        continue
                    ep_loss[p.name] += float(l.detach())
                    total = p.weight * l if total is None else total + p.weight * l
            if total is None:
                continue
            total.backward()
            torch.nn.utils.clip_grad_norm_(pe, 1.0)
            torch.nn.utils.clip_grad_norm_(ph, 1.0)
            opt.step()
        ev = evaluate(f"ep{ep}") if (ep + 1) in a.eval_at else None
        hist.append({"epoch": ep + 1, "loss": dict(ep_loss), "elapsed_s": time.time() - t0, "eval": ev})
        print(json.dumps({"arm": arm, "epoch": ep + 1, "loss": {k: round(v / max(1, len(batches)), 4)
                                                                 for k, v in ep_loss.items()},
                          "t": round(time.time() - t0, 1),
                          **({"test": {n: {k: (v.get("auc") if isinstance(v, dict) else v)
                                           for k, v in ev[n].items() if k.startswith(("ok:", "refused:", "new:"))}
                                       for n in ev}} if ev else {})}), flush=True)
    res = {"arm": arm, "train": train, "test": test, "epochs": a.epochs, "seed": a.seed, "cut": cut,
           "history": hist, "final": hist[-1]["eval"] if hist and hist[-1]["eval"] else evaluate("final"),
           "misses": model.backbone.misses}
    if a.online:
        # prequential continuation on each test store in order: score record t with the current weights, then
        # ``online_steps`` steps on t + up to batch-1 earlier records of that store (the agent's frequent update)
        res["online"] = {}
        for n in test:
            rs = recs[n]
            pred: Dict[str, Dict[str, float]] = {}
            for t, r in enumerate(rs):
                pred.update(measure(model, heads, stores[n], [r], cut, use_cq, ccfg))
                for _ in range(a.online_steps):
                    chunk = [r] + rng.sample(rs[:t], min(t, a.batch - 1))
                    with Cut(model, cut):
                        batch = encode_decisions(model, stores[n], chunk, with_next=True)
                        opt.zero_grad(set_to_none=True)
                        total = None
                        for p in provs:
                            l, _m = p.loss(model, batch, stores[n])
                            if l is not None:
                                total = p.weight * l if total is None else total + p.weight * l
                    if total is not None:
                        total.backward()
                        torch.nn.utils.clip_grad_norm_(pe, 1.0)
                        torch.nn.utils.clip_grad_norm_(ph, 1.0)
                        opt.step()
            res["online"][n] = scores(rs, pred, heuristics(rs), novelty_targets(rs))
            res["online"][n]["pred"] = {r.exp_id: pred.get(r.exp_id, {}) for r in rs}
            res["online"][n]["order"] = [r.exp_id for r in rs]
            print(json.dumps({"arm": arm, "online": n, **{k: (v.get("auc") if isinstance(v, dict) else v)
                                                         for k, v in res["online"][n].items()
                                                         if k.startswith(("ok:", "refused:", "new:"))}}), flush=True)
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        torch.save(model.trainable_state(), os.path.join(a.save, f"{arm}.pt"))
    del model, opt
    torch.cuda.empty_cache()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--arms", default="wm,cq_z,cq,cq_cut3,cq_free")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--eval-at", default="")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="/workspace/camlive/runs/cam_live/eu/emb_cache.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="")
    ap.add_argument("--online", action="store_true", help="prequential continuation on the test stores")
    ap.add_argument("--online-steps", dest="online_steps", type=int, default=1)
    ap.add_argument("--set", action="append", default=[], help="consequence.KEY=VALUE")
    a = ap.parse_args()
    a.eval_at = {int(x) for x in a.eval_at.split(",") if x} or {a.epochs}
    from cam_live.config import CamLiveConfig
    cfg = __import__("eu_common").load_cfg()
    cfg.device = a.device
    cfg.seed = a.seed
    sec = dict(cfg.sections.get("consequence", {}))
    for kv in a.set:
        k, v = kv.split("=", 1)
        sec[k.split(".", 1)[-1]] = json.loads(v)
    cfg.sections["consequence"] = sec
    train, test = a.train.split(","), a.test.split(",")
    results = []
    for arm in a.arms.split(","):
        results.append(run_arm(a, cfg, arm, train, test))
        json.dump(results, open(a.out, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
