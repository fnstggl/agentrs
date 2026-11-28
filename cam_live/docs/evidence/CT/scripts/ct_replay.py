"""CT: does a history-dependent self-supervised target make CAM's experiential core use its history on the REAL
experience? Paired prequential replay of fixed stores (read-only copies), arms differing only in the loss set.

Arms (same seed, same record order, same replay batches):
  base         world-model loss + IMP's content loss (the agent's frequent-timescale prediction providers)
  ct           base + predict.cpc.HistoryCPCLoss (novelty + result + recall)
  ct_norecall  base + HistoryCPCLoss without the recall term (novelty + result only)
  ct_cut3      as ct, but every context the model reads (training and measurement) is cut to the goal + newest 3
               items: the separating control - how well can the SAME objective be met without the history?

For each record r_t in order: (1) prequential scores before any training on r_t (world NLL, CT metrics with a fixed
key set = the whole store), (2) ``--steps`` AdamW steps on a replay batch (r_t + uniform earlier eligible records) with
the learner's combination (per-provider gradients, max_share 0.9 on the experiential group, per-group clipping 1.0,
config learning rates). At the end, with the trained weights:
  * NLL with the full window vs goal + newest 3 (targets and keys always from the stored, full context) for the CT
    terms, the world model and IMP's content target;
  * G3-act's belief sensitivity: ||b_with - b_without|| / ||b_with|| of the 2 later decisions when one decision's
    returned items are removed from their contexts, and the consecutive-decision scale;
  * collapse: mean pairwise relative distance and effective rank of single-item beliefs / content vectors over the
    store's distinct texts (PS's measure) and of the decision beliefs, before and after;
  * novelty: calibration of the prequential prediction (Spearman, slope) and its dependence on repetition.

    python ct_replay.py --source S1[,S2] --arms base,ct,ct_norecall,ct_cut3 --out OUT.json [--real] [--steps 2]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

torch.set_num_threads(int(os.environ.get("CT_THREADS", "4")))


def _cut(model: Any, n: int) -> Any:
    orig = model.tokenize

    def tokenize(contexts: Any, **kw: Any) -> Any:
        return orig([list(c) if len(c) <= n + 1 else [c[0]] + list(c)[-n:] for c in contexts], **kw)
    return orig, tokenize


class Cut:
    """Context manager: the model reads only the goal item + newest n items of every context."""

    def __init__(self, model: Any, n: int):
        self.model, self.n = model, n

    def __enter__(self):
        if self.n:
            self.orig, self.model.tokenize = _cut(self.model, self.n)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.n:
            self.model.tokenize = self.orig


def stats(u: torch.Tensor) -> Dict[str, float]:
    u = u.double()
    n = u.shape[0]
    if n < 3:
        return {"pairwise_rel_distance": float("nan"), "effective_rank": float("nan")}
    d = torch.cdist(u, u)
    pair = float(d.sum() / (n * (n - 1))) / max(float(u.norm(dim=1).mean()), 1e-12)
    c = u - u.mean(0, keepdim=True)
    s = torch.linalg.svdvals(c)
    return {"pairwise_rel_distance": pair, "effective_rank": float((s.pow(2).sum() ** 2) / s.pow(4).sum().clamp_min(1e-30))}


@torch.no_grad()
def collapse(model: Any, texts: List[str]) -> Dict[str, Any]:
    from cam_live.contracts import ExperienceItem, ItemKind
    items = [[ExperienceItem(kind=ItemKind.OBSERVATION, text=t, ts=1.0e9, ref=f"t{i}")] for i, t in enumerate(texts)]
    batch = model._to_device(model.exp.tokenizer.collate(items))
    sem = model._semantic(batch, False)
    content = model.exp.tokenizer.content(sem, batch["has_text"])[:, 0]
    b = model.core_forward(model.tokenize(items), None).b
    return {"content": stats(content), "single_item_belief": stats(b)}


def spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) < 4:
        return None

    def rank(xs: Sequence[float]) -> List[float]:
        o = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        for k, i in enumerate(o):
            r[i] = float(k)
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den > 0 else None


def mean(xs: Sequence[Optional[float]]) -> Optional[float]:
    v = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(v) / len(v) if v else None


def action_key(r: Any) -> str:
    return r.decision.chosen.operation + "|" + json.dumps(r.decision.chosen.arguments, sort_keys=True, default=str)


@torch.no_grad()
def sensitivity(model: Any, store: Any, recs: List[Any], later_n: int = 2, max_n: int = 60) -> Dict[str, Any]:
    """G3-act's measure on the replayed records (rel ||db|| when one decision's returned items leave the later
    contexts) and the consecutive-decision scale; also the policy-free downstream change of the decision latent."""
    from cam_live.learning_api import encode_decisions
    rel, rel_z, neigh = [], [], []
    by_seq = sorted(recs, key=lambda r: r.seq)
    for k, rec in enumerate(by_seq):
        new = set(rec.post_item_refs or []) - set(rec.context_item_refs or [])
        if not new:
            continue
        later = [r for r in by_seq[k + 1:] if new & set(r.context_item_refs or [])][:later_n]
        if len(later) < later_n:
            continue
        cf = [dataclasses.replace(r, context_item_refs=[x for x in r.context_item_refs if x not in new]) for r in later]
        bw = encode_decisions(model, store, later, grad=False)
        bo = encode_decisions(model, store, cf, grad=False)
        rel.append(float(((bw.b - bo.b).float().norm(dim=-1) / bw.b.float().norm(dim=-1).clamp_min(1e-12)).mean()))
        rel_z.append(float(((bw.z_chosen - bo.z_chosen).float().norm(dim=-1)
                            / bw.z_chosen.float().norm(dim=-1).clamp_min(1e-12)).mean()))
        if len(rel) >= max_n:
            break
    for a, b in list(zip(by_seq, by_seq[1:]))[:max_n]:
        e = encode_decisions(model, store, [a, b], grad=False).b.float()
        neigh.append(float((e[0] - e[1]).norm() / e[0].norm().clamp_min(1e-12)))
    med = lambda xs: float(sorted(xs)[len(xs) // 2]) if xs else None             # noqa: E731
    return {"n": len(rel), "rel_db_median": med(rel), "rel_db_mean": mean(rel), "rel_dz_median": med(rel_z),
            "rel_db_neighbour_median": med(neigh)}


@torch.no_grad()
def information_values(model: Any, heads: Any, store: Any, recs: List[Any], later_n: int = 2, max_n: int = 60
                       ) -> Dict[str, Any]:
    """ST's realised information value (agent._information_value's protocol) of each decision's returned items for
    the next ``later_n`` decisions that hold them: NLL(later | without them) - NLL(later | with them), for the world
    model's targets, IMP's content target and the history-CPC result target (keys from the stored records)."""
    from cam_live.predict import cpc
    from cam_live.predict.content import record_content_nll
    from cam_live.predict.providers import record_world_nll
    rows = []
    by_seq = sorted(recs, key=lambda r: r.seq)
    for k, rec in enumerate(by_seq):
        new = set(rec.post_item_refs or []) - set(rec.context_item_refs or [])
        if not new:
            continue
        later = [r for r in by_seq[k + 1:] if new & set(r.context_item_refs or [])][:later_n]
        if len(later) < later_n:
            continue
        cf = [dataclasses.replace(r, context_item_refs=[x for x in r.context_item_refs if x not in new]) for r in later]
        row = {"op": rec.decision.chosen.operation, "seq": rec.seq}
        for name, fn in (("world", lambda rs: record_world_nll(model, heads, store, rs)),
                         ("imp_content", lambda rs: record_content_nll(model, store, rs)),
                         ("hcpc_result", lambda rs: cpc.record_history_nll(model, store, rs))):
            w, wo = fn(later), fn(cf)
            pairs = [(x, y) for x, y in zip(w, wo) if x is not None and y is not None]
            row[name] = sum(y - x for x, y in pairs) / len(pairs) if pairs else None
        rows.append(row)
        if len(rows) >= max_n:
            break
    out: Dict[str, Any] = {"n": len(rows), "rows": rows}
    for name in ("world", "imp_content", "hcpc_result"):
        v = [r[name] for r in rows if r[name] is not None]
        out[name] = {"mean": mean(v), "median": float(sorted(v)[len(v) // 2]) if v else None,
                     "abs_mean": mean([abs(x) for x in v]), "frac_positive": (sum(1 for x in v if x > 0) / len(v)) if v else None}
    return out


@torch.no_grad()
def candidate_novelty(model: Any, store: Any, recs: List[Any], repeats: List[int]) -> Dict[str, Any]:
    """Predicted novelty of every recorded candidate of each decision (the decision-time candidate set, the stored
    context): does the executed action's predicted novelty fall with the number of identical earlier actions whose
    results are in the window, and would other candidates have been predicted to return more that is new?"""
    from cam_live.learning_api import encode_decisions
    from cam_live.predict import cpc
    head = model.head(cpc.HEAD_HCPC)
    rows = []
    for s in range(0, len(recs), 4):
        part = recs[s:s + 4]
        bt = encode_decisions(model, store, part, grad=False)
        mu, _lv = head.novelty_dist(head.novelty_in(bt.z, bt.e_a, bt.h, bt.pad_mask))
        for j, r in enumerate(part):
            n = int(bt.a_mask[j].sum())
            m = mu[j, :n].float().cpu().tolist()
            c = int(bt.chosen[j])
            rows.append({"seq": r.seq, "op": r.decision.chosen.operation, "repeats": repeats[s + j], "n_cand": n,
                         "chosen_pred": m[c], "cand_mean": sum(m) / n, "cand_max": max(m),
                         "chosen_rank_desc": sorted(m, reverse=True).index(m[c]) + 1})
    groups = {}
    for lo, hi, name in ((0, 0, "0"), (1, 1, "1"), (2, 4, "2-4"), (5, 10 ** 9, ">=5")):
        g = [r for r in rows if lo <= r["repeats"] <= hi]
        groups[name] = {"n": len(g), "chosen_pred": mean([r["chosen_pred"] for r in g]),
                        "cand_mean": mean([r["cand_mean"] for r in g]),
                        "frac_other_higher": (sum(1 for r in g if r["cand_max"] > r["chosen_pred"] + 1e-6) / len(g))
                        if g else None}
    return {"by_repeats": groups, "spearman_chosen_pred_vs_repeats": spearman([r["chosen_pred"] for r in rows],
                                                                             [float(r["repeats"]) for r in rows]),
            "rows": rows}


def _open_store(source: str) -> Any:
    from cam_live.credit.replay import SqliteExperienceStore
    work = tempfile.mkdtemp(prefix="ct_replay_")
    for suffix in ("", "-wal"):
        if os.path.exists(source + suffix):
            shutil.copyfile(source + suffix, os.path.join(work, "experience.sqlite" + suffix))
    if os.path.isdir(source + ".blobs"):
        shutil.copytree(source + ".blobs", os.path.join(work, "experience.sqlite.blobs"))
    return work, SqliteExperienceStore(os.path.join(work, "experience.sqlite"), durable=False)


def _texts(store: Any, recs: List[Any], n: int) -> List[str]:
    seen, texts = set(), []
    for r in recs:
        for it in store.items(r.context_item_refs) + store.items(r.post_item_refs or []):
            t = (it.text or "").strip()
            if t and t not in seen:
                seen.add(t)
                texts.append(t)
    return texts[::max(1, len(texts) // n)][:n]


@torch.no_grad()
def window_measure(model: Any, heads: Any, store: Any, recs: List[Any], cut_n: int, cache: Dict[str, Any]
                   ) -> Dict[str, Any]:
    """Every target on every record, with the full window and with the goal + newest 3 (targets / keys fixed)."""
    from cam_live.predict import cpc
    from cam_live.predict.content import record_content_nll
    from cam_live.predict.providers import record_world_nll
    fin: Dict[str, Any] = {}
    for cond, n in (("full", cut_n), ("cut3", 3)):
        with Cut(model, n):
            ev = cpc.evaluate_records(model, store, [r for r in recs if r.post_item_refs], bank=recs, cache=cache)
            wn = record_world_nll(model, heads, store, recs)
            cn = record_content_nll(model, store, recs)
        fin[cond] = {"novelty_nll": mean([e["novelty_nll"] for e in ev]),
                     "result_nll": mean([e["result_nll"] for e in ev]),
                     "recall_nll": mean([e["recall_nll"] for e in ev]),
                     "world_nll": mean(wn), "imp_content_nll": mean(cn),
                     "per_record_novelty_nll": [e["novelty_nll"] for e in ev],
                     "per_record_result_nll": [e["result_nll"] for e in ev],
                     "novelty_pred": [e["novelty_pred"] for e in ev],
                     "novelty_target": [e["novelty_target"] for e in ev], "ops": [e["op"] for e in ev]}
    pf, pc = fin["full"]["per_record_novelty_nll"], fin["cut3"]["per_record_novelty_nll"]
    d = [c - f for f, c in zip(pf, pc) if f is not None and c is not None]
    fin["novelty_cut3_minus_full"] = {"mean": mean(d), "frac_positive": (sum(1 for x in d if x > 0) / len(d)) if d else None,
                                      "n": len(d)}
    fin["novelty_spearman_full"] = spearman([x for x, t in zip(fin["full"]["novelty_pred"], fin["full"]["novelty_target"])
                                             if t is not None], [t for t in fin["full"]["novelty_target"] if t is not None])
    return fin


def run_arm(a: Any, cfg: Any, sources: List[str], arm: str, shared: Dict[str, Any]) -> Dict[str, Any]:
    """One arm over ``sources`` in order: the same weights and optimizer carried from store to store (replay batches
    within the current store); prequential scores per store; at the start of every later store a held-out window
    measurement with the weights trained on the earlier stores only; final measurements on the last store."""
    from cam_live.credit.learner import take
    from cam_live.learning_api import encode_decisions
    from cam_live.nn.api import GROUP_EXPERIENTIAL, GROUP_HEADS
    from cam_live.nn.model import CamLiveModel, build_model
    from cam_live.predict import cpc
    from cam_live.predict.content import ContentLoss, ensure_content_head
    from cam_live.predict.heads import attach_heads
    from cam_live.predict.providers import WorldModelLoss, record_world_nll
    t0 = time.time()
    torch.manual_seed(a.seed)
    if shared.get("bb") is None:
        model = build_model(cfg)
        shared["bb"] = model.backbone
    else:
        model = CamLiveModel(cfg, backbone=shared["bb"])
    model.exp.tokenizer.freeze_semantic_projection = True                    # F1, the configuration's default
    heads = attach_heads(model)
    ensure_content_head(model)
    ccfg = cpc.HistoryCPCConfig.from_cfg(cfg)
    ccfg = dataclasses.replace(ccfg, enabled=True, recall=0.0 if "norecall" in arm else ccfg.recall,
                               counterfactual=0.0 if "nocf" in arm else ccfg.counterfactual,
                               action_readout=("xattn" in arm) or ccfg.action_readout)
    cpc.ensure_history_cpc_head(model, ccfg)               # created in every arm (same init), trained only in ct*
    cut_n = 3 if "cut3" in arm else 0
    provs: List[Any] = [WorldModelLoss(heads), ContentLoss(heads)]
    if arm.startswith("ct"):
        provs.append(cpc.HistoryCPCLoss(heads, ccfg))
    groups = model.param_groups()
    o = cfg.optim
    pe = [p for p in groups[GROUP_EXPERIENTIAL] if p.requires_grad]
    ph = [p for p in groups[GROUP_HEADS] if p.requires_grad]
    opt = torch.optim.AdamW([{"params": pe, "lr": o.lr_experiential}, {"params": ph, "lr": o.lr_heads}],
                            weight_decay=0.0)
    params = pe + ph
    ne = len(pe)
    rng = random.Random(a.seed)
    out: Dict[str, Any] = {"sources": sources, "arm": arm, "seed": a.seed, "real": a.real, "steps": a.steps,
                           "batch": a.batch, "lr": [o.lr_experiential, o.lr_heads], "hcpc_cfg": dataclasses.asdict(ccfg),
                           "stores": []}
    shares: List[Dict[str, float]] = []
    for si, source in enumerate(sources):
        work, store = _open_store(source)
        recs = sorted([r for r in store.all() if r.result is not None and r.decision is not None], key=lambda r: r.seq)
        if a.max_records:
            recs = recs[:a.max_records]
        texts = _texts(store, recs, a.n_texts)
        lay_cache: Dict[str, Any] = {}
        st_out: Dict[str, Any] = {"source": source, "n_records": len(recs)}
        model.eval()
        with Cut(model, cut_n):
            st_out["collapse_initial"] = collapse(model, texts)
            st_out["sensitivity_initial"] = sensitivity(model, store, recs) if not cut_n else None
        if si > 0:                                         # held out: weights trained on the earlier stores only
            st_out["heldout"] = window_measure(model, heads, store, recs, cut_n, lay_cache)
            print(json.dumps({"arm": arm, "heldout_store": si, **{c: {k: v for k, v in d.items()
                              if not isinstance(v, list)} for c, d in st_out["heldout"].items() if isinstance(d, dict)}}),
                  flush=True)
        rows: List[Dict[str, Any]] = []
        trained: List[int] = []
        if si > 0 and a.stop_after_heldout and si == len(sources) - 1:
            out["stores"].append(st_out)
            print(json.dumps({"arm": arm, "store": si, "stopped_after_heldout": True, "t": round(time.time() - t0, 1)}),
                  flush=True)
            store.close()
            shutil.rmtree(work, ignore_errors=True)
            break
        for i, r in enumerate(recs):
            model.eval()
            with Cut(model, cut_n), torch.no_grad():
                wn = record_world_nll(model, heads, store, [r])[0]
                cm = cpc.evaluate_records(model, store, [r], bank=recs, cache=lay_cache)[0] if r.post_item_refs else {}
            rows.append({"i": i, "seq": r.seq, "op": r.decision.chosen.operation, "world_nll": wn,
                         "repeats_in_window": sum(1 for x in recs[:i] if action_key(x) == action_key(r)
                                                  and set(x.post_item_refs or []) & set(r.context_item_refs or [])),
                         **{k: v for k, v in cm.items() if k not in ("exp_id",)}})
            if any(p.eligible(r) for p in provs):
                trained.append(i)
            if not trained:
                continue
            model.train()
            for _ in range(a.steps):
                idx = [trained[-1]] + [rng.choice(trained) for _ in range(a.batch - 1)]
                brec = [recs[j] for j in idx]
                with Cut(model, cut_n):
                    b = encode_decisions(model, store, brec, with_next=True)
                    live = []
                    for p in provs:
                        rows_p = [k for k, x in enumerate(brec) if p.eligible(x)]
                        if not rows_p:
                            continue
                        sub = take(b, rows_p) if len(rows_p) < len(brec) else b
                        loss, _m = p.loss(model, sub, store)
                        if loss is None or not loss.requires_grad or not torch.isfinite(loss):
                            continue
                        live.append((p, loss))
                    if not live:
                        continue
                    grads = {}
                    for k, (p, loss) in enumerate(live):
                        grads[p.name] = list(torch.autograd.grad(p.weight * loss, params,
                                                                 retain_graph=k < len(live) - 1, allow_unused=True))
                nrm = {k: math.sqrt(sum(float(g.pow(2).sum()) for g in gs[:ne] if g is not None))
                       for k, gs in grads.items()}
                tot = sum(nrm.values())
                scale = {k: 1.0 for k in grads}
                nz = [k for k, v in nrm.items() if v > 0]
                if len(nz) > 1:
                    top = max(nz, key=lambda k: nrm[k])
                    if nrm[top] / tot > 0.9:
                        scale[top] = 0.9 * (tot - nrm[top]) / (0.1 * nrm[top])
                t2 = sum(nrm[k] * scale[k] for k in grads)
                shares.append({k: nrm[k] * scale[k] / t2 if t2 > 0 else 0.0 for k in grads})
                for j, prm in enumerate(params):
                    g = None
                    for k, gs in grads.items():
                        if gs[j] is not None:
                            part = gs[j] * scale[k] if j < ne else gs[j]
                            g = part if g is None else g + part
                    prm.grad = None if g is None else g.contiguous()
                if any(prm.grad is not None and not bool(torch.isfinite(prm.grad).all()) for prm in params):
                    continue
                torch.nn.utils.clip_grad_norm_([q for q in pe if q.grad is not None], 1.0)
                torch.nn.utils.clip_grad_norm_([q for q in ph if q.grad is not None], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if (i + 1) % 20 == 0:
                print(json.dumps({"arm": arm, "store": si, "i": i + 1, "t": round(time.time() - t0, 1),
                                  "world_nll": mean([x["world_nll"] for x in rows[-20:]]),
                                  "novelty_nll": mean([x.get("novelty_nll") for x in rows[-20:]]),
                                  "result_nll": mean([x.get("result_nll") for x in rows[-20:]])}), flush=True)
        pre_pred = [x.get("novelty_pred") for x in rows if x.get("novelty_target") is not None]
        pre_tgt = [x.get("novelty_target") for x in rows if x.get("novelty_target") is not None]
        first = [x for x in rows if x["repeats_in_window"] == 0 and x.get("novelty_nll") is not None]
        rep = [x for x in rows if x["repeats_in_window"] > 0 and x.get("novelty_nll") is not None]
        st_out["prequential"] = {"world_nll": mean([x["world_nll"] for x in rows]),
                                 "novelty_nll": mean([x.get("novelty_nll") for x in rows]),
                                 "result_nll": mean([x.get("result_nll") for x in rows]),
                                 "recall_nll": mean([x.get("recall_nll") for x in rows]),
                                 "novelty_nll_first_time": mean([x["novelty_nll"] for x in first]), "n_first": len(first),
                                 "novelty_nll_repeat": mean([x["novelty_nll"] for x in rep]), "n_repeat": len(rep),
                                 "novelty_spearman_all": spearman(pre_pred, pre_tgt),
                                 "novelty_spearman_second_half": spearman(pre_pred[len(pre_pred) // 2:],
                                                                          pre_tgt[len(pre_tgt) // 2:])}
        st_out["rows"] = rows
        last = si == len(sources) - 1
        if last:
            model.eval()
            st_out["final"] = window_measure(model, heads, store, recs, cut_n, lay_cache)
            with torch.no_grad(), Cut(model, cut_n):
                st_out["collapse_final"] = collapse(model, texts)
                st_out["sensitivity_final"] = sensitivity(model, store, recs) if not cut_n else None
                st_out["information_value"] = information_values(model, heads, store, recs) if not cut_n else None
                st_out["candidate_novelty"] = candidate_novelty(model, store, recs,
                                                                [x["repeats_in_window"] for x in rows])
                bt = torch.cat([encode_decisions(model, store, recs[s:s + 8], grad=False).b.float().cpu()
                                for s in range(0, len(recs), 8)], 0)
            st_out["decision_beliefs_final"] = stats(bt)
        out["stores"].append(st_out)
        print(json.dumps({"arm": arm, "store": si, "src": os.path.basename(os.path.dirname(source)),
                          "prequential": st_out["prequential"],
                          **({"final": {c: {k: v for k, v in d.items() if not isinstance(v, list)}
                                        for c, d in st_out["final"].items() if isinstance(d, dict)},
                              "sens": [st_out["sensitivity_initial"], st_out["sensitivity_final"]],
                              "collapse": [st_out["collapse_initial"], st_out["collapse_final"]],
                              "beliefs": st_out["decision_beliefs_final"],
                              "iv": {k: v for k, v in (st_out["information_value"] or {}).items() if k != "rows"},
                              "cand": st_out["candidate_novelty"]["by_repeats"],
                              "cand_spearman": st_out["candidate_novelty"]["spearman_chosen_pred_vs_repeats"]}
                             if last else {}),
                          "t": round(time.time() - t0, 1)}), flush=True)
        store.close()
        shutil.rmtree(work, ignore_errors=True)
    out["share_mean"] = {k: mean([s.get(k) for s in shares]) for k in (shares[0] if shares else {})}
    out["seconds"] = time.time() - t0
    if a.save_weights:
        os.makedirs(a.save_weights, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in model.trainable_state().items()},
                   os.path.join(a.save_weights, f"{arm}.pt"))
    return out


def eval_only(a: Any, cfg: Any, sources: List[str], weights: str, shared: Dict[str, Any]) -> Dict[str, Any]:
    """Held-out measurement with saved weights (``--load-weights``): no training; every measure of the final phase
    on each source (stores the weights never saw)."""
    from cam_live.learning_api import encode_decisions
    from cam_live.nn.model import CamLiveModel, build_model
    from cam_live.predict import cpc
    from cam_live.predict.content import ensure_content_head
    from cam_live.predict.heads import attach_heads
    t0 = time.time()
    torch.manual_seed(a.seed)
    if shared.get("bb") is None:
        model = build_model(cfg)
        shared["bb"] = model.backbone
    else:
        model = CamLiveModel(cfg, backbone=shared["bb"])
    model.exp.tokenizer.freeze_semantic_projection = True
    heads = attach_heads(model)
    ensure_content_head(model)
    cpc.ensure_history_cpc_head(model, dataclasses.replace(cpc.HistoryCPCConfig.from_cfg(cfg), enabled=True,
                                                           action_readout="xattn" in os.path.basename(weights)))
    init = {k: v.detach().clone() for k, v in model.trainable_state().items()}
    st = torch.load(weights, map_location="cpu") if weights != "init" else None
    rep = model.load_trainable_state(st, strict=False) if st is not None else {"missing": [], "unexpected": []}
    model.eval()
    cut_n = 3 if "cut3" in os.path.basename(weights) else 0
    out: Dict[str, Any] = {"weights": weights, "cut_n": cut_n, "missing": len(rep.get("missing", [])),
                           "unexpected": len(rep.get("unexpected", [])), "stores": []}
    for source in sources:
        work, store = _open_store(source)
        recs = sorted([r for r in store.all() if r.result is not None and r.decision is not None], key=lambda r: r.seq)
        if a.max_records:
            recs = recs[:a.max_records]
        texts = _texts(store, recs, a.n_texts)
        rep_counts = [sum(1 for x in recs[:i] if action_key(x) == action_key(r)
                          and set(x.post_item_refs or []) & set(r.context_item_refs or [])) for i, r in enumerate(recs)]
        so: Dict[str, Any] = {"source": source, "n_records": len(recs)}
        cache: Dict[str, Any] = {}
        so["heldout"] = window_measure(model, heads, store, recs, cut_n, cache)
        with torch.no_grad(), Cut(model, cut_n):
            so["collapse"] = collapse(model, texts)
            so["sensitivity"] = sensitivity(model, store, recs) if not cut_n else None
            so["information_value"] = information_values(model, heads, store, recs) if not cut_n else None
            so["candidate_novelty"] = candidate_novelty(model, store, recs, rep_counts)
            bt = torch.cat([encode_decisions(model, store, recs[s:s + 8], grad=False).b.float().cpu()
                            for s in range(0, len(recs), 8)], 0)
        so["decision_beliefs"] = stats(bt)
        out["stores"].append(so)
        print(json.dumps({"weights": os.path.basename(weights), "src": os.path.basename(os.path.dirname(source)),
                          "heldout": {c: {k: v for k, v in d.items() if not isinstance(v, list)}
                                      for c, d in so["heldout"].items() if isinstance(d, dict)},
                          "sens": so["sensitivity"], "collapse": so["collapse"], "beliefs": so["decision_beliefs"],
                          "iv": {k: v for k, v in (so["information_value"] or {}).items() if k != "rows"},
                          "cand": so["candidate_novelty"]["by_repeats"],
                          "cand_spearman": so["candidate_novelty"]["spearman_chosen_pred_vs_repeats"],
                          "t": round(time.time() - t0, 1)}), flush=True)
        store.close()
        shutil.rmtree(work, ignore_errors=True)
    model.load_trainable_state(init, strict=False)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--arms", default="base,ct,ct_norecall,ct_cut3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--n-texts", type=int, default=96)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--budget-s", type=float, default=0.0, help="no further arm starts after this many seconds")
    ap.add_argument("--chain", action="store_true", help="the sources in order with the same weights (continual)")
    ap.add_argument("--save-weights", default="", help="directory for each arm's trained weights")
    ap.add_argument("--stop-after-heldout", action="store_true", help="chain: no training on the last store")
    ap.add_argument("--load-weights", default="", help="comma-separated weight files (or 'init'): evaluation only")
    ap.add_argument("--set", action="append", default=[], help="history_cpc.KEY=VALUE")
    a = ap.parse_args()
    from cam_live.config import CamLiveConfig
    cfg = CamLiveConfig.load() if a.real else CamLiveConfig.debug()
    cfg.device = "cuda" if a.real else "cpu"
    if not a.real:
        cfg.backbone.tiny_vocab = 4096
    cfg.seed = int(a.seed)
    sec = dict(cfg.sections.get("history_cpc", {}))
    for kv in a.set:
        k, v = kv.split("=", 1)
        sec[k.split(".", 1)[-1]] = json.loads(v)
    cfg.sections["history_cpc"] = sec
    lock = None
    if a.real and not a.no_lock:
        from cam_live.nn.gpu import gpu_lock
        lock = gpu_lock(min_free_gb=12.0, timeout_s=4 * 3600.0, poll_s=1.0)
        lock.__enter__()
    results: List[Dict[str, Any]] = []
    shared: Dict[str, Any] = {}
    t0 = time.time()
    try:
        if a.load_weights:
            for w in a.load_weights.split(","):
                results.append(eval_only(a, cfg, a.source.split(","), w, shared))
                json.dump(results, open(a.out, "w"), indent=1, default=str)
            return 0
        groups_src = [a.source.split(",")] if a.chain else [[x] for x in a.source.split(",")]
        for srcs in groups_src:
            for arm in a.arms.split(","):
                if a.budget_s and time.time() - t0 > a.budget_s:
                    print(json.dumps({"skipped": [srcs, arm], "elapsed": time.time() - t0}), flush=True)
                    continue
                results.append(run_arm(a, cfg, srcs, arm, shared))
                json.dump(results, open(a.out, "w"), indent=1, default=str)
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
