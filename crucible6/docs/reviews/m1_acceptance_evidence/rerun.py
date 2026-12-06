"""Re-execute a random subset of acceptance units from the fresh clone (b30608a42) and compare with the raw outputs.
usage: rerun.py ID OUTDIR  (run with PYTHONPATH=<fresh clone>/crucible6/src, cwd = fresh clone crucible6/)"""
import json, os, sys, hashlib, shutil
from pathlib import Path
from multiprocessing import get_context
import numpy as np
ID, OUT = sys.argv[1], Path(sys.argv[2])
RAW = {"E1": "/workspace/crucible6-runs/acceptance/E1/20261206T052124Z-b30608a42",
       "E2": "/workspace/crucible6-runs/acceptance/E2/20261206T051512Z-b30608a42",
       "E6": "/workspace/crucible6-runs/acceptance/E6/20261206T052849Z-b30608a42",
       "E10": "/workspace/crucible6-runs/acceptance/E10/20261206T051626Z-b30608a42",
       "E12": "/workspace/crucible6-runs/acceptance/E12/20261206T052713Z-b30608a42"}[ID]
picks = json.load(open("/workspace/crucible6-work/tmp-r-data/picks.json"))
import crucible6.evalx as EV
assert "tmp-r" in EV.__file__, EV.__file__
from crucible6.evalx import worlds as W
OUT.mkdir(parents=True, exist_ok=True)
def jl(p): return [json.loads(l) for l in open(p)]
def strip(d, keys):
    if isinstance(d, dict): return {k: strip(v, keys) for k, v in d.items() if k not in keys}
    if isinstance(d, list): return [strip(v, keys) for v in d]
    return d
def canon(x): return json.loads(json.dumps(x, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else int(o)))
report = {"id": ID, "units": []}

if ID == "E2":
    from crucible6.evalx import proc_e2 as M
    seeds = W.world_seeds("E2", M.FULL["counts"])
    first, tasks = {}, []
    for name, seed in seeds:
        tasks.append({"config": name, "seed": seed, "ticks": 2000, "power": first.get(name, 0) < 2})
        first[name] = first.get(name, 0) + 1
    sel = [tasks[i] for i in picks["E2"]]
    with get_context("fork").Pool(6) as p:
        res = p.map(M.world_task, sel)
    raw_runs, raw_pow, raw_w = jl(f"{RAW}/runs.jsonl"), jl(f"{RAW}/power.jsonl"), jl(f"{RAW}/worlds.jsonl")
    for t, r in zip(sel, res):
        su = r["world"]["seed_used"]
        rw = [w for w in raw_w if w["seed"] == t["seed"]][0]
        rr = [x for x in raw_runs if x["seed"] == t["seed"]]
        rp = [x for x in raw_pow if x["world_seed"] == su and x["config"] == t["config"]] if t["power"] else []
        mine_p = [dict(p_, world_seed=su, config=t["config"]) for p_ in r["power"]]
        u = {"task": t, "seed_used": su,
             "world_equal": canon(strip(r["world"], {"generate_s"})) == canon(strip(rw, {"generate_s"})),
             "runs_equal": canon(strip(r["runs"], {"wall_s"})) == canon(strip(rr, {"wall_s"})),
             "power_equal": canon(mine_p) == canon(rp), "n_power": len(mine_p),
             "violations": [x["violations"] for x in r["runs"]],
             "final_hashes": [x["final_state_hash"][:12] for x in r["runs"]]}
        report["units"].append(u)

elif ID == "E10":
    from crucible6.evalx import proc_e10 as M
    from crucible6.evalx.common import Context
    seeds = W.world_seeds("E10", M.FULL["counts"])
    for sub in ("worlds", "trajectories"): (OUT / sub).mkdir(exist_ok=True)
    sel = [{"config": n, "seed": s, "ticks": 1000, "raw_dir": str(OUT)} for n, s in (seeds[i] for i in picks["E10"])]
    with get_context("fork").Pool(6) as p:
        res = p.map(M.traj_task, sel)
    raw_tr = {t["file"]: t for t in jl(f"{RAW}/trajectories.jsonl")}
    raw_eq = {t["file"]: t for t in jl(f"{RAW}/equivalence.jsonl")}
    trajs = [t for r in res for t in r["trajectories"]]
    for t in trajs:
        a = np.load(OUT / t["file"]); b = np.load(Path(RAW) / t["file"])
        wa = np.load(OUT / t["world_file"]); wb = np.load(Path(RAW) / t["world_file"])
        report["units"].append({"file": t["file"],
            "row_equal": canon(strip(t, {"ref_wall_s"})) == canon(strip(raw_tr[t["file"]], {"ref_wall_s"})),
            "arrays_equal": all(np.array_equal(a[k], b[k]) for k in ("actions", "state_digest", "events_digest")),
            "npz_bytes_equal": (OUT / t["file"]).read_bytes() == (Path(RAW) / t["file"]).read_bytes(),
            "world_arrays_equal": sorted(wa.files) == sorted(wb.files) and all(np.array_equal(wa[k], wb[k]) for k in wa.files),
            "world_npz_bytes_equal": (OUT / t["world_file"]).read_bytes() == (Path(RAW) / t["world_file"]).read_bytes()})
    plan = {"counts": {n: sum(1 for x in sel if x["config"] == n) for n in M.FULL["counts"]}, "ticks": 1000}
    ctx = Context(raw_dir=OUT, procs=1)
    b = M.phase_b(ctx, plan, trajs)
    for r in b["results"]:
        keys = ("step_state_first_mismatch", "step_events_first_mismatch", "batch_state_first_mismatch",
                "batch_events_first_mismatch", "rollout_final_equal", "batch_rollout_final_equal")
        report["units"].append({"phase_b": r["file"], "mine": {k: r[k] for k in keys},
                                "raw": {k: raw_eq[r["file"]][k] for k in keys}})
    report["power"] = b["power"]

elif ID == "E1":
    from crucible6.evalx import proc_e1 as M
    plan = M.FULL
    seeds = W.world_seeds("E1", plan["counts"])
    base = {"raw_dir": str(OUT)}
    tasks = [dict(base, config=n, seed=s, label="w", ticks=plan["ticks"], checkpoint_every=plan["checkpoint_every"],
                  chunk_ticks=plan["chunk_ticks"], trace_level=plan["trace_level"]) for n, s in seeds]
    lg = plan["long"]
    tasks.insert(0, dict(base, config=lg["config"], seed=W.seed_base("E1", lg["config"]) + M.LONG_SEED_OFFSET,
                         label="long", ticks=lg["ticks"], checkpoint_every=lg["checkpoint_every"],
                         chunk_ticks=lg["chunk_ticks"], trace_level=lg["trace_level"]))
    idx = sorted(set(picks["E1"] + ([0] if os.environ.get("WITH_LONG") else [])))
    sel = [tasks[i] for i in idx]
    with get_context("fork").Pool(len(sel)) as p:
        rows = p.map(M.world_task, sel)
    from crucible6.evalx.common import Context
    M.jaxb_replays(Context(raw_dir=OUT, procs=1), rows)
    raw_rows = {(r["label"], r["seed_used"]): r for r in jl(f"{RAW}/worlds.jsonl")}
    from crucible6.evalx import provenance as P
    for r in rows:
        rr = raw_rows[(r["label"], r["seed_used"])]
        drop = {"wall_s", "created_at", "generate_s"}
        diffs = []
        def walk(a, b, path=""):
            if isinstance(a, dict) and isinstance(b, dict):
                for k in set(a) | set(b):
                    if k in drop: continue
                    walk(a.get(k), b.get(k), path + "/" + str(k))
            elif a != b:
                diffs.append(path)
        walk(canon(r), canon(rr))
        # store trees: compare every file except manifest.json (timestamps/host/code), runner.jsonl, LOCK
        mine_root, raw_root = OUT / r["store_root"], Path(RAW) / rr["store_root"]
        def files(root):
            out = {}
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.name not in ("manifest.json", "runner.jsonl", "LOCK"):
                    out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
            return out
        fm, fr = files(mine_root), files(raw_root)
        mm = {k for k in set(fm) | set(fr) if fm.get(k) != fr.get(k)}
        def mani(root):
            out = {}
            for p in root.rglob("manifest.json"):
                m = json.loads(p.read_text())
                for k in ("created_at", "host", "code"): m.pop(k, None)
                out[str(p.relative_to(root))] = m
            return out
        report["units"].append({"unit": f"{r['label']}-{r['config']}-{r['seed_used']}", "row_diffs": sorted(diffs),
                                "store_files": len(fm), "store_files_differing": sorted(mm)[:20],
                                "n_store_files_differing": len(mm),
                                "manifests_equal_except_time_host_code": mani(mine_root) == mani(raw_root)})

elif ID == "E12":
    from crucible6.evalx import proc_e12 as M
    plan = M.FULL
    seeds = W.world_seeds("E12", plan["counts"])
    (OUT / "worlds").mkdir(exist_ok=True)
    sel_seeds = [seeds[i] for i in picks["E12"]]
    infos = [M._gen_task({"config": n, "seed": s, "raw_dir": str(OUT)}) for n, s in sel_seeds]
    tasks = [dict(raw_dir=str(OUT), config=g["config"], seed_used=g["seed_used"], world_file=g["world_file"],
                  ticks=plan["ticks"], checkpoint_every=plan["checkpoint_every"], chunk_ticks=plan["chunk_ticks"],
                  plan=M.kill_plan(g["seed_used"])) for g in infos]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(M.run_task, tasks))
    raw_rows = {r["seed_used"]: r for r in jl(f"{RAW}/runs.jsonl")}
    from crucible6.evalx import provenance as P
    for r in res:
        rr = raw_rows[r["seed_used"]]
        u = {"run": f"{r['config']}-{r['seed_used']}",
             "ref_equal_raw_ref": {k: r["reference"].get(k) == rr["reference"].get(k) for k in ("tick", "sha", "history", "learner_sha")},
             "int_equal_raw_int": {k: r["interrupted_final"].get(k) == rr["interrupted_final"].get(k) for k in ("tick", "sha", "history", "learner_sha")},
             "compare": strip(r["compare"], set()),
             "kills": [(a["kill"]["mode"], a["kill"].get("stage"), a["landed"], a.get("progress_at_kill"), a["checkpoint_after"]) for a in r["attempts"]],
             "raw_kills": [(a["kill"]["mode"], a["kill"].get("stage"), a["landed"], a.get("progress_at_kill"), a["checkpoint_after"]) for a in rr["attempts"]]}
        for sub in ("log", "checkpoints"):
            u[f"ref_{sub}_tree_equal_raw"] = P.tree_digest(OUT / r["store_base"] / "ref" / "runs" / "run" / sub) == \
                P.tree_digest(Path(RAW) / rr["store_base"] / "ref" / "runs" / "run" / sub)
            u[f"int_{sub}_tree_equal_raw_ref"] = P.tree_digest(OUT / r["store_base"] / "int" / "runs" / "run" / sub) == \
                P.tree_digest(Path(RAW) / rr["store_base"] / "ref" / "runs" / "run" / sub)
        report["units"].append(u)

elif ID == "E6":
    from crucible6.evalx import proc_e6 as M
    raw = {(r["set"], r["seed"]): r for r in jl(f"{RAW}/worlds.jsonl")}
    tasks = []
    for i in picks["E6"]["train"]: tasks.append({"set": "train", "config": "default", "seed": W.seed_base("E6", "default") + i})
    for i in picks["E6"]["heldout"]: tasks.append({"set": "heldout", "config": "default", "seed": W.seed_base("E6", "default") + M.HELDOUT_OFFSET + i})
    for i in picks["E6"]["ood"]: tasks.append({"set": "ood", "config": "ood_e6", "seed": W.seed_base("E6", "ood_e6") + i})
    with get_context("fork").Pool(8) as p:
        res = p.map(M.world_task, tasks)
    eq = [canon(r) == canon(raw[(r["set"], r["seed"])]) for r in res]
    report["units"] = {"n": len(res), "equal": sum(eq), "missing_in_raw": sum((r["set"], r["seed"]) not in raw for r in res),
                       "unequal": [ (r["set"], r["seed"]) for r, e in zip(res, eq) if not e][:10]}
json.dump(report, open(OUT / "rerun_report.json", "w"), indent=1, default=str)
print(json.dumps(report, default=str)[:6000])
