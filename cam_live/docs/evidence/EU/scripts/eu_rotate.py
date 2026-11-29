"""EU part B, held-out protocol: for each live store T, the consequence head is trained on the other two live
stores (A, B) and measured on T, never trained on. The number of epochs is chosen by inner validation only
(train A -> validate B and B -> A, mean validation NLL of p(ok)); nothing about T enters any choice.
The experiential network's encoding is frozen at its seeded initialisation (inputs precomputed, eu_probe.py).

    python eu_rotate.py --arms ro_kd_lin,ro_kd_lin_cut3,ro_kd_lin_free,z_lin --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import auc, boot_auc_diff, brier, build, nll_bin, open_store  # noqa: E402
from eu_heur import history_features  # noqa: E402
from eu_probe import collate, precompute  # noqa: E402
from eu_replay import executed, heuristics, novelty_targets, store_path  # noqa: E402

LIVE = ("live_104208Z", "live_144554Z", "live_223555Z")


def arm_cfg(arm: str, extra: Dict[str, Any]):
    from cam_live.predict.consequence import ConsequenceConfig
    kw: Dict[str, Any] = {}
    if "_ev" in arm:
        kw["values"] = "event"
    if "_kd" in arm:
        kw["values"], kw["d_head"] = "kind", 8
    if "_act" in arm:
        kw["head_input"] = "action"
    if "_lin" in arm:
        kw["hidden"] = 0
    cut = 3 if "cut3" in arm else (0 if "free" in arm else None)
    return ConsequenceConfig(enabled=True, readout=arm.startswith("ro"), **{**extra, **kw}), cut


def predict(head: Any, rows: List[Dict[str, Any]], cut: Any) -> Dict[str, Dict[str, float]]:
    from cam_live.predict.consequence import C_OK, C_REFUSED
    head.eval()
    pred = {}
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            rr = rows[i:i + 64]
            c_a, e_a, c, h, x, pad, dt, z, kind = collate(rr, cut, "cuda")
            r_a = head.readout(c_a, e_a, c, h, x, pad, dt, kind) if head.readout is not None else None
            o = head(head.first_input(z, e_a), r_a)
            cp, pn = o.class_probs()[:, 0].cpu(), o.p_new()[:, 0].cpu()
            for k, r in enumerate(rr):
                pred[r["exp_id"]] = {"ok": float(cp[k, C_OK]), "ref": float(cp[k, C_REFUSED]), "new": float(pn[k])}
    return pred


def train(rows: List[Dict[str, Any]], ccfg: Any, cut: Any, epochs: int, lr: float, wd: float, seed: int,
          d_model: int, val: Any = None) -> Any:
    """Train a fresh head; with ``val`` = (rows, labels) also return the validation NLL of p(ok) after each epoch
    (and, in ``train.last_new``, the validation NLL of p(new))."""
    from cam_live.predict.consequence import ConsequenceHead
    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = ConsequenceHead(d_model, ccfg).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    tr = list(rows)
    curve = []
    train.last_new = []
    for ep in range(epochs):
        head.train()
        rng.shuffle(tr)
        for i in range(0, len(tr), 32):
            rr = tr[i:i + 32]
            c_a, e_a, c, h, x, pad, dt, z, kind = collate(rr, cut, "cuda")
            r_a = head.readout(c_a, e_a, c, h, x, pad, dt, kind) if head.readout is not None else None
            o = head(head.first_input(z, e_a), r_a)
            yc = torch.tensor([r["y"] for r in rr], device="cuda")
            yn = torch.tensor([r["new"] for r in rr], device="cuda", dtype=torch.float64)
            lc = -torch.log_softmax(o.cls[:, :, 0].double(), -1).gather(
                -1, yc[None, :, None].expand(o.n_members, -1, 1)).mean()
            ln = torch.nn.functional.binary_cross_entropy_with_logits(o.novel[:, :, 0].double(),
                                                                      yn[None].expand(o.n_members, -1))
            opt.zero_grad()
            (lc + ln).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        if val is not None:
            vrows, vy = val
            p = predict(head, vrows, cut)
            curve.append(nll_bin([(p[r["exp_id"]]["ok"], vy[r["exp_id"]]) for r in vrows]))
            train.last_new.append(nll_bin([(p[r["exp_id"]]["new"], int(r["new"])) for r in vrows]))
    return head, curve


def score(recs: List[Any], raw_rows: List[Dict[str, Any]], pred: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    hh = heuristics(recs)
    nov = novelty_targets(recs)
    y = {r.exp_id: int(str(r.result.status) == "ok") for r in recs}
    yr = {r.exp_id: int(str(r.result.status) == "denied") for r in recs}
    es = [r.exp_id for r in recs]
    hist = {x_id: hf for x_id, hf in zip([r["exp_id"] for r in raw_rows if r["status"] != "needs_approval"],
                                         history_features(raw_rows))}
    wr = [e for e in es if e in hist and hist[e]["write"]]
    out = {"n": len(es), "n_writes": len(wr), "base_ok": sum(y.values()) / len(y), "base_new": sum(nov.values()) / len(nov)}
    for name, f in (("model", lambda e: pred[e]["ok"]), ("op_last", lambda e: hh[e]["op_last"]),
                    ("rule", lambda e: hh[e]["rule"]), ("op_rate", lambda e: hh[e]["op_rate"]),
                    ("recorded_cam", lambda e: hh[e]["recorded_p_exec"])):
        pairs = [(f(e), y[e]) for e in es if f(e) is not None]
        out[f"ok_auc:{name}"] = auc(pairs)
        out[f"ok_nll:{name}"] = nll_bin(pairs)
        out[f"ok_brier:{name}"] = brier(pairs)
        out[f"ok_auc_writes:{name}"] = auc([(f(e), y[e]) for e in wr if f(e) is not None])
    out["refused_auc:model"] = auc([(pred[e]["ref"], yr[e]) for e in es])
    out["refused_auc:rule"] = auc([(1 - hh[e]["rule"], yr[e]) for e in es])
    out["refused_auc:op_last"] = auc([(1 - hh[e]["op_last"], yr[e]) for e in es])
    for name, f in (("model", lambda e: pred[e]["new"]), ("rep_seen", lambda e: hh[e]["rep_seen_new"]),
                    ("count_novelty", lambda e: hh[e]["count_novelty"])):
        pairs = [(f(e), int(nov[e])) for e in es if f(e) is not None]
        out[f"new_auc:{name}"] = auc(pairs)
        out[f"new_nll:{name}"] = nll_bin(pairs)
    out["ok_auc_diff_vs_op_last"] = boot_auc_diff([pred[e]["ok"] for e in es], [hh[e]["op_last"] for e in es],
                                                  [y[e] for e in es], n=1000)
    out["ok_auc_diff_vs_rule"] = boot_auc_diff([pred[e]["ok"] for e in es], [hh[e]["rule"] for e in es],
                                               [y[e] for e in es], n=1000)
    out["new_auc_diff_vs_rep_seen"] = boot_auc_diff([pred[e]["new"] for e in es], [hh[e]["rep_seen_new"] for e in es],
                                                    [int(nov[e]) for e in es], n=1000)
    out["pred"] = pred
    return out


def augment(store: Any, recs: List[Any]) -> int:
    """D-EU-3 replay: what the agent records with ``refusal_detail_items`` - each refusal's detail item, placed right
    after the refused action's item in every later window that holds it (in-memory record copies; the store copy
    gets the items)."""
    from cam_live.agent import refusal_item
    n = 0
    for r in recs:
        if r.result is None:
            continue
        it = refusal_item(r.decision.chosen, r.decision.ts, r.result)
        if it is None:
            continue
        store.put_item(it)
        key = f"{r.decision.chosen.action_id}:act"
        for x in recs:
            refs = x.context_item_refs
            if key in refs and it.ref not in refs:
                i = refs.index(key)
                x.context_item_refs = refs[:i + 1] + [it.ref] + refs[i + 1:]
            prefs = x.post_item_refs or []
            if key in prefs and it.ref not in prefs:
                i = prefs.index(key)
                x.post_item_refs = prefs[:i + 1] + [it.ref] + prefs[i + 1:]
        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="ro_kd_lin,ro_kd_lin_cut3,ro_kd_lin_free,z_lin")
    ap.add_argument("--tests", default=",".join(LIVE))
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--cache", default="/workspace/camlive/runs/cam_live/eu/emb_cache.pt")
    ap.add_argument("--weights", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--detail", action="store_true", help="D-EU-3: refusal detail items in the windows")
    ap.add_argument("--stores", default=",".join(LIVE), help="store names (eu_replay.store_path)")
    ap.add_argument("--ds-dirs", default="/workspace/camlive/runs/cam_live/eu/ds,/workspace/camlive/runs/cam_live/eu/ds_la,"
                    "/workspace/camlive/runs/cam_live/eu/ornith/ds_orn", help="where each store's eu_extract dataset is")
    ap.add_argument("--sim-temps", default="1", help="content-match temperatures tried (consequence.sim_temp); the "
                    "one chosen is the inner-validation minimum (with the epochs), per held-out unit")
    ap.add_argument("--select", default="ok", choices=("ok", "ok+new"),
                    help="inner-validation criterion: NLL of p(ok), or NLL of p(ok) + NLL of p(new)")
    ap.add_argument("--train-extra", default="", help="stores always in training, never held out or validated on "
                    "(e.g. the re-embedded Qwen-era runs beside a one-run Ornith family)")
    ap.add_argument("--unit", default="run", choices=("run", "objective"),
                    help="held-out unit: a whole run (store), or one objective of a store (one-run families)")
    a = ap.parse_args()
    import pickle
    from cam_live.config import CamLiveConfig
    cfg = __import__("eu_common").load_cfg()
    cfg.device = "cuda"
    model = build(cfg, a.cache, "cuda")
    model.keep_content = True
    if a.weights:                          # a replay's .pt, a checkpoint dir or its weights/ dir (experiential core)
        if a.weights.endswith(".pt"):
            sd = torch.load(a.weights, map_location="cuda")
        else:
            from safetensors.torch import load_file
            wd = os.path.join(a.weights, "weights") if os.path.isdir(os.path.join(a.weights, "weights")) else a.weights
            sd = {}
            for g in ("experiential",):
                p = os.path.join(wd, f"{g}.safetensors")
                if os.path.exists(p):
                    sd.update(load_file(p, device="cuda"))
        rep = model.load_trainable_state(sd, strict=False)
        print("loaded", {k: len(v) for k, v in rep.items()} if isinstance(rep, dict) else rep, flush=True)
    model.eval()
    data, recs, raw = {}, {}, {}
    stores = [x for x in a.stores.split(",") if x]
    extra = [x for x in a.train_extra.split(",") if x and x not in stores]
    for n in stores + extra:
        st = open_store(store_path(n))
        recs[n] = executed(sorted(st.all(), key=lambda r: (r.decision.ts, r.exp_id)))
        if a.detail:
            print(n, "refusal detail items", augment(st, recs[n]), flush=True)
        data[n] = precompute(model, st, recs[n])
        nov = novelty_targets(recs[n])
        for row in data[n]:
            row["new"] = nov[row["exp_id"]]
        dsp = next((os.path.join(d, f"{n}.pkl") for d in a.ds_dirs.split(",") if os.path.exists(os.path.join(d, f"{n}.pkl"))), None)
        if dsp is None:
            raise SystemExit(f"no eu_extract dataset for {n} in {a.ds_dirs}")
        raw[n] = pickle.load(open(dsp, "rb"))["rows"]
    dX = [x for n in extra for x in data[n]]               # always trained on (empty without --train-extra)
    yX = {k: v for n in extra for r in recs[n] for k, v in [(r.exp_id, int(str(r.result.status) == "ok"))]}
    if a.unit == "objective":               # every objective of every store is a unit of its own
        d2, r2, w2 = {}, {}, {}
        for n in stores:
            for oid in sorted({r.objective_id for r in recs[n]}):
                u = f"{n}#{oid}"
                ids = {r.exp_id for r in recs[n] if r.objective_id == oid}
                r2[u] = [r for r in recs[n] if r.exp_id in ids]
                d2[u] = [x for x in data[n] if x["exp_id"] in ids]
                w2[u] = [x for x in raw[n] if x["objective_id"] == oid]
        data, recs, raw = d2, r2, w2
    units = sorted(recs) if a.unit == "objective" else stores
    yok = {n: {r.exp_id: int(str(r.result.status) == "ok") for r in recs[n]} for n in units}
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        extra[k] = json.loads(v)
    results = []
    for arm in a.arms.split(","):
        ccfg, cut = arm_cfg(arm, extra)
        for seed in [int(s) for s in a.seeds.split(",")]:
            tests = units if (a.unit == "objective" or a.tests == "all") else [t for t in a.tests.split(",") if t in units]
            for T in tests:
                rest = [n for n in units if n != T and data[n]]
                if not data[T] or not rest:
                    continue
                if len(rest) >= 2:
                    A, B = rest[0::2], rest[1::2]      # inner validation: the other units in two halves
                    dA = [x for n in A for x in data[n]]
                    dB = [x for n in B for x in data[n]]
                else:                                  # one other run (two-run family): its objectives in two halves
                    A = B = rest
                    oids = sorted({r.objective_id for r in recs[rest[0]]})
                    if len(oids) < 2:
                        continue
                    ha = {r.exp_id for r in recs[rest[0]] if r.objective_id in set(oids[0::2])}
                    dA = [x for x in data[rest[0]] if x["exp_id"] in ha]
                    dB = [x for x in data[rest[0]] if x["exp_id"] not in ha]
                yA = {k: v for n in A for k, v in yok[n].items()}
                yB = {k: v for n in B for k, v in yok[n].items()}
                import dataclasses as _dc
                best, by_temp = None, {}
                for tau in [float(t) for t in a.sim_temps.split(",")]:
                    cc = _dc.replace(ccfg, sim_temp=tau)
                    _, c1 = train(dA + dX, cc, cut, a.max_epochs, a.lr, a.wd, seed, model.d_model, (dB, yB))
                    n1 = list(train.last_new)
                    _, c2 = train(dB + dX, cc, cut, a.max_epochs, a.lr, a.wd, seed, model.d_model, (dA, yA))
                    n2 = list(train.last_new)
                    ok = [(x + y) / 2 for x, y in zip(c1, c2)]
                    crit = ok if a.select == "ok" else [o + (u + v) / 2 for o, u, v in zip(ok, n1, n2)]
                    e = min(range(len(crit)), key=lambda i: crit[i])
                    by_temp[tau] = {"epochs": e + 1, "criterion": crit[e], "ok_nll": ok[e], "curve": crit}
                    if best is None or crit[e] < best[0]:
                        best = (crit[e], tau, e + 1, ok)
                _, tau_star, e_star, mean = best
                head, _ = train([x for n in rest for x in data[n]] + dX, _dc.replace(ccfg, sim_temp=tau_star), cut,
                                e_star, a.lr, a.wd, seed, model.d_model)
                res = score(recs[T], raw[T], predict(head, data[T], cut))
                row = {"arm": arm, "seed": seed, "test": T, "train": [A, B], "epochs": e_star, "sim_temp": tau_star,
                       "inner_by_temp": by_temp, "select": a.select,
                       "inner_val_nll": mean, "cfg": ccfg.__dict__, **res}
                results.append(row)
                show = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()
                        if isinstance(v, (int, float)) and (k.startswith(("ok_auc", "new_auc", "refused_auc")))}
                print(json.dumps({"arm": arm, "seed": seed, "test": T, "epochs": e_star, "sim_temp": tau_star, **show,
                                  "diff_op_last": [round(x, 3) for x in [res["ok_auc_diff_vs_op_last"]["diff"]]
                                                   + res["ok_auc_diff_vs_op_last"]["ci95"]]}), flush=True)
                json.dump(results, open(a.out, "w"), indent=1, default=str)
    if a.unit == "objective":            # per run: record-weighted mean of the per-objective held-out AUCs (pooling the
        # predictions of different leave-one-out heads would add their base-rate offsets: anti-correlated by design)
        for arm in a.arms.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                for n in stores:
                    us = [r for r in results if r["arm"] == arm and r["seed"] == seed and r["test"].startswith(n + "#")
                          and not r["test"].endswith("#mean")]
                    if not us:
                        continue
                    res = {"units": len(us)}
                    for k in sorted({k for r in us for k in r if k.startswith(("ok_auc:", "new_auc:", "refused_auc:"))}):
                        v = [(r[k], r["n"]) for r in us if isinstance(r.get(k), (int, float)) and r[k] == r[k]]
                        res[k] = sum(x * w for x, w in v) / sum(w for _, w in v) if v else None
                        res[k + ":units"] = len(v)
                    results.append({"arm": arm, "seed": seed, "test": f"{n}#mean", **res})
                    print(json.dumps({"arm": arm, "seed": seed, "test": f"{n}#mean", **{
                        k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()
                        if k.startswith(("ok_auc", "new_auc", "refused_auc")) and not k.endswith(":units")}}), flush=True)
        json.dump(results, open(a.out, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
