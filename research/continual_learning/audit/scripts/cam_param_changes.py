#!/usr/bin/env python3
"""AUDIT-1: which CAM Live weights change with experience, and plasticity indicators over the live lifetime.

READ-ONLY on the run directories. Reads only ``weights/*.safetensors`` and ``MANIFEST.json`` of runtime / init /
promoted checkpoints (never the backbone, never optimizer files, never any credential store). Safetensors are parsed
with a minimal reader (header JSON + raw little-endian buffer) so no extra package is needed.

Usage (research lane, 4 threads):
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 taskset -c 48-55,96-103 /workspace/venvs/clr/bin/python -I \
      audit/scripts/cam_param_changes.py --live /workspace/agentrs/runs/cam_live/live \
      --current discord-100-live-20261206T054034Z --out audit/cam_live_param_changes.json \
      --plasticity-out audit/cam_live_plasticity.json

Outputs
  cam_live_param_changes.json: lineage (warm-start chain), checkpoints (model_version = m<frequent>.<slow>), and for
      every comparison A->B: per group and per module ||dtheta||, ||theta_A||, relative change, per frequent update;
      per-tensor relative changes for the detailed comparisons (runs 18-22, cumulative, promoted/rollback pairs).
  cam_live_plasticity.json: per lineage point: group / module norms, effective rank (exp entropy of normalised
      singular values) and stable rank of every 2-D matrix with both dims >= 16, RMSNorm gain statistics, SwiGLU
      hidden-unit weight-dead proxy, persist_rho, LoRA / bridge-out norms (zero at their initialisation).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    torch.set_num_threads(4)
except Exception:  # noqa: BLE001
    torch = None

GROUPS = ("experiential", "heads", "reward", "semantic_adapters", "buffers")
#: matrices whose spectra are tracked (the shared representation and the value / policy / world heads; the frozen
#: semantic projection and the many small credit-head matrices are skipped to bound compute on a shared CPU lane)
MATRIX_PREFIXES = ("exp.core.", "exp.trunk.", "exp.feature_map.", "exp.action_enc.", "exp.goal_enc.", "exp.query_enc.",
                   "heads.lcl_", "heads.predict_policy.", "heads.predict_world.in", "heads.predict_transition.",
                   "backbone.bridge.")
_NP = {"F32": np.float32, "F64": np.float64, "I64": np.int64, "BOOL": np.bool_, "F16": np.float16}

# operator numbering of the live runs (operator notes, cross-checked with init/source.json warm-start links)
RUN_NUMBERS = {"discord-100-live-20261204T071323Z": 18, "discord-100-live-20261205T073710Z": 19,
               "discord-100-live-20261205T204716Z": 20, "discord-100-live-20261206T025356Z": 21,
               "discord-100-live-20261206T054034Z": 22}


def read_safetensors(path: str) -> Dict[str, np.ndarray]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in header.items():
        a, b = v["data_offsets"]
        dt = _NP[v["dtype"]]
        arr = np.frombuffer(mm[base + a: base + b], dtype=dt).reshape(v["shape"]) if b > a else \
            np.zeros(v["shape"], dtype=dt)
        out[k] = arr
    return out


def load_ckpt(path: str) -> Dict[str, Dict[str, np.ndarray]]:
    w = os.path.join(path, "weights")
    return {g: read_safetensors(os.path.join(w, g + ".safetensors")) for g in GROUPS
            if os.path.exists(os.path.join(w, g + ".safetensors"))}


def manifest(path: str) -> dict:
    with open(os.path.join(path, "MANIFEST.json")) as f:
        m = json.load(f)
    mv = m.get("model_version") or ""
    freq = slow = None
    if mv.startswith("m") and "." in mv:
        freq, slow = (int(x) for x in mv[1:].split("."))
    return {"path": path, "checkpoint_id": m.get("checkpoint_id"), "model_version": mv, "frequent": freq,
            "slow": slow, "created_at": m.get("created_at"), "notes": (m.get("notes") or "")[:200],
            "group_hashes": m.get("group_hashes"), "n_params": m.get("n_params")}


def module_of(name: str) -> str:
    p = name.split(".")
    if name.startswith("backbone.lm."):
        kind = "lora_B" if name.endswith("lora_B") else "lora_A"
        tgt = "linear_attn" if "linear_attn" in name else "self_attn"
        return f"backbone.lora.{tgt}.{kind}"
    if name.startswith("backbone.bridge.xattn"):
        return "backbone.bridge.xattn." + p[-2]          # q / k / v / out across hooked layers
    if name.startswith("exp.core.blocks."):
        return "exp.core.blocks." + ".".join(p[4:-1])     # same sub-module across the 6 blocks
    return ".".join(p[:3]) if len(p) > 3 else ".".join(p[:-1])


def sq(x: np.ndarray) -> float:
    x = np.asarray(x)
    if x.dtype == np.bool_ or x.dtype.kind in "iu":
        x = x.astype(np.float64)
    x = x.astype(np.float64, copy=False).ravel()
    return float(np.dot(x, x))


def compare(A: Dict[str, Dict[str, np.ndarray]], B: Dict[str, Dict[str, np.ndarray]], per_tensor: bool) -> dict:
    out = {"groups": {}, "modules": {}, "tensors": {} if per_tensor else None, "only_in_A": [], "only_in_B": []}
    for g in GROUPS:
        if g not in A or g not in B:
            continue
        ga, gb = A[g], B[g]
        out["only_in_A"] += sorted(set(ga) - set(gb))
        out["only_in_B"] += sorted(set(gb) - set(ga))
        tot_d = tot_a = 0.0
        n_changed = n_tensors = 0
        for k in sorted(set(ga) & set(gb)):
            a, b = ga[k], gb[k]
            if a.shape != b.shape or a.dtype.kind not in "f":
                continue
            d = sq(b.astype(np.float64) - a.astype(np.float64))
            na = sq(a)
            nb = sq(b)
            tot_d += d
            tot_a += na
            n_tensors += 1
            n_changed += int(d > 0)
            m = module_of(k)
            mm = out["modules"].setdefault(m, {"group": g, "d2": 0.0, "a2": 0.0, "b2": 0.0, "n": 0, "changed": 0})
            mm["d2"] += d
            mm["a2"] += na
            mm["b2"] += nb
            mm["n"] += 1
            mm["changed"] += int(d > 0)
            if per_tensor:
                out["tensors"][k] = {"group": g, "rel": (math.sqrt(d / na) if na > 0 else None),
                                     "abs": math.sqrt(d), "norm_A": math.sqrt(na), "norm_B": math.sqrt(nb)}
        out["groups"][g] = {"delta": math.sqrt(tot_d), "norm_A": math.sqrt(tot_a),
                            "rel": (math.sqrt(tot_d / tot_a) if tot_a > 0 else None),
                            "tensors": n_tensors, "tensors_changed": n_changed}
    for m, v in out["modules"].items():
        v["delta"] = math.sqrt(v.pop("d2"))
        v["norm_A"] = math.sqrt(v.pop("a2"))
        v["norm_B"] = math.sqrt(v.pop("b2"))
        v["rel"] = (v["delta"] / v["norm_A"]) if v["norm_A"] > 0 else None
    return out


def _round(o, nd=5):
    if isinstance(o, float):
        if not math.isfinite(o):
            return None
        return float(f"{o:.{nd}g}")
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v, nd) for v in o]
    return o


# ------------------------------------------------------------------------------------------------ plasticity
def plasticity(ck: Dict[str, Dict[str, np.ndarray]]) -> dict:
    res = {"group_norm": {}, "module_norm": {}, "matrices": {}, "rmsnorm": {}, "swiglu_dead_proxy": {},
           "persist_rho": None, "zero_init_norms": {}}
    for g, ts in ck.items():
        res["group_norm"][g] = math.sqrt(sum(sq(v) for v in ts.values() if v.dtype.kind == "f"))
        for k, v in ts.items():
            if v.dtype.kind != "f":
                continue
            m = module_of(k)
            res["module_norm"][m] = res["module_norm"].get(m, 0.0) + sq(v)
    res["module_norm"] = {k: math.sqrt(v) for k, v in res["module_norm"].items()}
    allt = {k: v for ts in ck.values() for k, v in ts.items()}
    for k, v in allt.items():
        if v.dtype.kind != "f":
            continue
        if v.ndim == 2 and min(v.shape) >= 16 and not k.startswith("backbone.lm."):
            # singular values from the eigenvalues of the smaller Gram matrix (float64; LAPACK SVD of some of these
            # float32 matrices was pathologically slow on this host)
            if not k.startswith(MATRIX_PREFIXES):
                continue
            w = torch.from_numpy(np.array(v, dtype=np.float64))
            gram = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
            ev = torch.linalg.eigvalsh(gram).flip(0).numpy()
            s = np.sqrt(np.clip(ev, 0.0, None))
            s = s[s > 1e-12 * max(1.0, float(s[0]) if s.size else 1.0)]
            if s.size == 0:
                res["matrices"][k] = {"erank": 0.0, "stable_rank": 0.0, "min_dim": int(min(v.shape))}
                continue
            p = s / s.sum()
            er = float(np.exp(-(p * np.log(p)).sum()))
            res["matrices"][k] = {"erank": er, "erank_frac": er / min(v.shape), "stable_rank": float((s ** 2).sum() / s[0] ** 2),
                                  "sigma_max": float(s[0]), "min_dim": int(min(v.shape))}
        is_norm = v.ndim == 1 and (k.endswith("norm.weight") or ".norm" in k or "_norm" in k or k.endswith(".n1.weight")
                                   or k.endswith(".n2.weight") or k.endswith(".nx.weight"))
        if is_norm and k.endswith("weight"):
            x = v.astype(np.float64)
            res["rmsnorm"][k] = {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
                                 "max": float(x.max()), "frac_abs_lt_0.1": float((np.abs(x) < 0.1).mean())}
        if k.endswith("persist_rho"):
            res["persist_rho"] = [float(x) for x in v]
        if k.endswith("lora_B") or (k.startswith("backbone.bridge.xattn") and k.endswith("out.weight")):
            res["zero_init_norms"][k] = math.sqrt(sq(v))
    # SwiGLU hidden units: unit j is "weight-dead" when ||w1_j|| * ||w2_j|| * ||w3[:, j]|| is < 1e-3 of the median
    for k in allt:
        if k.endswith(".w1.weight"):
            pre = k[:-len(".w1.weight")]
            w1, w2, w3 = allt.get(pre + ".w1.weight"), allt.get(pre + ".w2.weight"), allt.get(pre + ".w3.weight")
            if w1 is None or w2 is None or w3 is None:
                continue
            u = (np.linalg.norm(w1.astype(np.float64), axis=1) * np.linalg.norm(w2.astype(np.float64), axis=1)
                 * np.linalg.norm(w3.astype(np.float64), axis=0))
            med = float(np.median(u))
            res["swiglu_dead_proxy"][pre] = {"units": int(u.size), "frac_lt_1e-3_median": float((u < 1e-3 * med).mean()),
                                             "frac_lt_0.1_median": float((u < 0.1 * med).mean()),
                                             "cv": float(u.std() / u.mean()) if u.mean() > 0 else None}
    # LoRA effective update ||B A||_F (scale alpha / r = 1.0 in the live config)
    lora = {}
    for k in allt:
        if k.endswith("lora_B"):
            a = allt.get(k[:-1] + "A")
            if a is None:
                continue
            Bm = allt[k].astype(np.float64)
            if not Bm.any():
                lora[k[:-7]] = 0.0
                continue
            # ||BA||_F^2 = tr(A^T B^T B A) = tr((B^T B)(A A^T))
            lora[k[:-7]] = math.sqrt(max(0.0, float(np.trace((Bm.T @ Bm) @ (a.astype(np.float64) @ a.astype(np.float64).T)))))
    res["lora_delta_fro"] = lora
    res["lora_delta_fro_total"] = math.sqrt(sum(v * v for v in lora.values()))
    # summary
    mats = res["matrices"]
    core = [v for k, v in mats.items() if k.startswith("exp.core.blocks.")]
    res["summary"] = {
        "mean_erank_frac_core_blocks": float(np.mean([v["erank_frac"] for v in core])) if core else None,
        "mean_stable_rank_core_blocks": float(np.mean([v["stable_rank"] for v in core])) if core else None,
        "mean_erank_frac_all": float(np.mean([v["erank_frac"] for v in mats.values() if "erank_frac" in v])) if mats else None,
        "max_swiglu_dead_frac": max((v["frac_lt_1e-3_median"] for v in res["swiglu_dead_proxy"].values()), default=None),
        "rmsnorm_mean_of_means": float(np.mean([v["mean"] for v in res["rmsnorm"].values()])) if res["rmsnorm"] else None,
    }
    return res


# ------------------------------------------------------------------------------------------------ lineage
def build_lineage(live: str, current: str) -> List[dict]:
    chain = []
    run = current
    seen = set()
    while run and run not in seen:
        seen.add(run)
        d = os.path.join(live, run)
        if not os.path.isdir(d):
            break
        with open(os.path.join(d, "init", "source.json")) as f:
            src = json.load(f)
        ck = sorted(x for x in os.listdir(os.path.join(d, "checkpoints")) if x.startswith("ckpt_")) \
            if os.path.isdir(os.path.join(d, "checkpoints")) else []
        prom_dir = os.path.join(d, "learner", "promoted")
        prom = sorted(x for x in os.listdir(prom_dir) if x.startswith("ckpt_")) if os.path.isdir(prom_dir) else []
        init = os.path.join(d, "init", "checkpoint")
        chain.append({"run": run, "number": RUN_NUMBERS.get(run), "dir": d,
                      "init": init if os.path.exists(os.path.join(init, "MANIFEST.json")) else None,
                      "runtime_ckpts": [os.path.join(d, "checkpoints", x) for x in ck],
                      "promoted_ckpts": [os.path.join(prom_dir, x) for x in prom],
                      "source_run": os.path.basename(src.get("source_run", "")),
                      "source_checkpoint": src.get("checkpoint_id")})
        run = os.path.basename(src.get("source_run", ""))
    return list(reversed(chain))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", required=True)
    ap.add_argument("--current", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plasticity-out", required=True)
    ap.add_argument("--detail-runs", default="18,19,20,21,22")
    ap.add_argument("--plasticity-stride", type=int, default=4, help="every k-th lineage init (0 = skip plasticity)")
    ap.add_argument("--plasticity-only", action="store_true", help="skip the comparisons (keep an existing --out)")
    ap.add_argument("--threads", type=int, default=1, help="torch threads (1 is fastest on an oversubscribed host)")
    args = ap.parse_args()
    if torch is not None:
        torch.set_num_threads(max(1, args.threads))
    t0 = time.time()
    lineage = build_lineage(args.live, args.current)
    detail = {int(x) for x in args.detail_runs.split(",") if x}
    info = {}

    def mf(p: str) -> dict:
        if p not in info:
            info[p] = manifest(p)
        return info[p]

    # integrity: the init of run k+1 is the last checkpoint of run k (group hashes equal)
    links = []
    for prev, nxt in zip(lineage, lineage[1:]):
        src = os.path.join(prev["dir"], "checkpoints", nxt["source_checkpoint"]) if nxt["source_checkpoint"] else None
        ok = None
        if src and os.path.exists(os.path.join(src, "MANIFEST.json")):
            ok = mf(src)["group_hashes"] == mf(nxt["init"])["group_hashes"]
        links.append({"from": prev["run"], "to": nxt["run"], "source_checkpoint": nxt["source_checkpoint"],
                      "init_hashes_equal_source": ok,
                      "source_is_last_runtime_ckpt": bool(prev["runtime_ckpts"]) and
                      os.path.basename(prev["runtime_ckpts"][-1]) == nxt["source_checkpoint"]})

    comps = []   # (kind, label, pathA, pathB, per_tensor)
    for r in lineage:
        num = r["number"]
        dt = num in detail
        lab = f"run{num}" if num else r["run"][-16:]
        if r["runtime_ckpts"] and r["init"]:
            comps.append(("within_run_init_to_last", lab, r["init"], r["runtime_ckpts"][-1], dt))
        if len(r["runtime_ckpts"]) >= 2:
            comps.append(("consecutive_runtime_ckpts", lab, r["runtime_ckpts"][-2], r["runtime_ckpts"][-1], dt))
        pc = r["promoted_ckpts"]
        for a, b in zip(pc, pc[1:]):
            comps.append(("consecutive_promoted_ckpts", lab, a, b, True))
        if pc and r["init"]:
            comps.append(("init_to_first_promoted", lab, r["init"], pc[0], dt))
            if r["runtime_ckpts"]:
                comps.append(("first_promoted_to_last_runtime", lab, pc[0], r["runtime_ckpts"][-1], dt))
    by_num = {r["number"]: r for r in lineage if r["number"]}
    if 18 in by_num:
        for n in sorted(k for k in by_num if k > 18):
            if by_num[n]["runtime_ckpts"]:
                comps.append(("cumulative_from_run18_init", f"run18init->run{n}last", by_num[18]["init"],
                              by_num[n]["runtime_ckpts"][-1], n == max(by_num)))
    first_live = next((r for r in lineage if r["run"].startswith("discord-100-live")), None)
    last = lineage[-1]
    if first_live and last["runtime_ckpts"]:
        comps.append(("cumulative_whole_live_lineage", "run1init->run22last", first_live["init"],
                      last["runtime_ckpts"][-1], True))
    if lineage[0]["run"] != (first_live or {}).get("run") and last["runtime_ckpts"] and lineage[0]["runtime_ckpts"]:
        # the planning run's init checkpoint is not on disk: start from its first kept runtime checkpoint
        comps.append(("cumulative_from_planning_ckpt", "planning_ckpt->run22last", lineage[0]["runtime_ckpts"][0],
                      last["runtime_ckpts"][-1], False))

    cache: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    def get(p: str):
        if p not in cache:
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[p] = load_ckpt(p)
        return cache[p]

    results = []
    if args.plasticity_only:
        comps = []
    for kind, lab, a, b, pt in comps:
        A, B = get(a), get(b)
        c = compare(A, B, pt)
        ma, mb = mf(a), mf(b)
        nfreq = (mb["frequent"] - ma["frequent"]) if (ma["frequent"] is not None and mb["frequent"] is not None) else None
        c["frequent_updates_between_counter"] = nfreq
        if nfreq and nfreq > 0:
            for g, v in c["groups"].items():
                v["rel_per_100_frequent"] = (v["rel"] or 0.0) * 100.0 / nfreq
        results.append({"kind": kind, "label": lab, "A": {k: ma[k] for k in ("path", "checkpoint_id", "model_version", "notes")},
                        "B": {k: mb[k] for k in ("path", "checkpoint_id", "model_version", "notes")}, **c})
        print(f"[{time.time() - t0:6.0f}s] {kind:34s} {lab:28s} " + " ".join(
            f"{g[:5]}={v['rel']:.3g}" for g, v in c["groups"].items() if v["rel"] is not None), flush=True)

    meta = {"generated_by": "audit/scripts/cam_param_changes.py", "code_commit": "c8db8c48a",
            "generated_at_unix": time.time(), "live_dir": args.live, "current_run": args.current,
            "run_numbers": RUN_NUMBERS,
            "notes": ["rel = ||theta_B - theta_A||_2 / ||theta_A||_2 (per tensor, module or group; float64 accumulation)",
                      "frequent_updates_between_counter = difference of the learner's frequent counter in model_version "
                      "(m<frequent>.<slow>); a rollback resets the counter, so updates discarded by a rollback are not counted",
                      "runtime checkpoints: only the newest 2 are kept per run (runtime.keep_checkpoints: 2); init/checkpoint "
                      "is a verified copy of the previous run's last checkpoint (warm start)",
                      "module names aggregate the same sub-module across core blocks / bridge layers / LoRA targets",
                      "tensors present only in B (heads registered later, initialised fresh) are listed in only_in_B and "
                      "excluded from the relative changes"]}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if not args.plasticity_only:
        with open(args.out, "w") as f:
            json.dump(_round({"meta": meta, "lineage": [{k: v for k, v in r.items() if k != "dir"} for r in lineage],
                              "links": links, "comparisons": results}), f, indent=1)
        print("wrote", args.out, flush=True)
    if args.plasticity_stride <= 0:
        return
    # plasticity along the lineage: every k-th run's init (= previous run's last) + the current run's last
    points = [(r["run"], r["number"], r["init"]) for i, r in enumerate(lineage)
              if r["init"] and (i % args.plasticity_stride == 0 or r["number"] in (18, 22))]
    if not lineage[0]["init"] and lineage[0]["runtime_ckpts"]:
        points.insert(0, (lineage[0]["run"] + ":" + os.path.basename(lineage[0]["runtime_ckpts"][0]), None,
                          lineage[0]["runtime_ckpts"][0]))
    if last["runtime_ckpts"]:
        points.append((last["run"] + ":last", last["number"], last["runtime_ckpts"][-1]))
    for p in last["promoted_ckpts"]:
        if not mf(p)["notes"].startswith("rollback"):          # a rollback copy equals its target bit for bit
            points.append((last["run"] + ":promoted:" + os.path.basename(p), last["number"], p))
    plast = []
    for name, num, p in points:
        cache.clear()
        ck = load_ckpt(p)
        pl = plasticity(ck)
        m = mf(p)
        plast.append({"point": name, "run_number": num, "checkpoint": m["checkpoint_id"], "model_version": m["model_version"],
                      "frequent": m["frequent"], "slow": m["slow"], **pl})
        print(f"[{time.time() - t0:6.0f}s] plasticity {name[-40:]:40s} {m['model_version']:>10s} "
              f"erank_core={pl['summary']['mean_erank_frac_core_blocks']:.4f} "
              f"norm_exp={pl['group_norm'].get('experiential', float('nan')):.2f}", flush=True)
        del ck

    with open(args.plasticity_out, "w") as f:
        json.dump(_round({"meta": meta, "points": plast}), f, indent=1)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
