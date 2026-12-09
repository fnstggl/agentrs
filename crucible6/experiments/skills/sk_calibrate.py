"""WS-SK: calibration of the skill-verification instrument (docs/SKILLS.md section 5). DEVELOPMENT; scripted
controllers are calibration references only.

    python experiments/skills/sk_calibrate.py run --reps 0,1,2          # every case on 3 independent world draws
    python experiments/skills/sk_calibrate.py table                     # aggregate -> experiments/skills/results/

World sets per replicate r (development seeds, public; a batch mixes Family C `C-fuel` and Family A `A-ignition`, both
v1 profile): D = split "val" (12 + 12 worlds), V = split "test-same" (16 + 16), N = split "test-novel" (8 + 8), with
dev-seed offset 100 r. The open-loop macro is recorded in C-fuel "train" world 100 r (never in D, V or N) and its
in-sample statistics come from that world (12 episodes). Two episodes per world in every rollout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("SK_ROOT", "/workspace/crucible6-runs/sk"))
OUT = ROOT / "calibration"
RESULTS = Path(__file__).resolve().parent / "results"
FAMS = ("C-fuel", "A-ignition")
SIZES = {"D": ("val", 12), "V": ("test-same", 16), "N": ("test-novel", 8)}
EPISODES = 2


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def mixed(split: str, n: int, start: int):
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import worlds as WD
    parts = [DM.family_set(f, n, split, start=start) for f in FAMS]
    ws = WD.WorldSet(parts[0][0].cfg, sum((p[0].params for p in parts), []), sum((p[0].states for p in parts), []),
                     sum((p[0].aliases for p in parts), []), sum((p[0].seeds for p in parts), []),
                     {"kind": "WS-SK calibration set (development, public seeds)", "families": list(FAMS),
                      "split": split, "start": start, "per_family": n})
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return ws


def sets_for(rep: int) -> dict:
    from crucible6.discovery import disc_metric as DM
    out = {k: mixed(split, n, 100 * rep) for k, (split, n) in SIZES.items()}
    tr, rtr = DM.family_set("C-fuel", 1, "train", start=100 * rep)
    return out, (tr, rtr)


def cmd_run(a):
    from crucible6.evalx.l2.isolation import private_dir
    from crucible6.skills import calibration as CB
    from crucible6.skills import verifier as VF
    from crucible6.skills.records import dumps
    cases = a.cases.split(",") if a.cases else list(CB.CASES)
    for rep in [int(r) for r in a.reps.split(",")]:
        d = private_dir(OUT / f"rep{rep}")
        sets, (w0, r0) = sets_for(rep)
        cfg = sets["D"].cfg
        for name in cases:
            f = d / f"{name}.json"
            if f.exists() and not a.force:
                continue
            t0 = time.time()
            mw = (w0.params[0], w0.states[0], r0[0]) if name == "A-open-loop-macro" else None
            mk, is_learner, implicit = CB.make_case_policy(name, cfg, 1000 + rep, mw)
            s = dict(sets)
            if name == "A-open-loop-macro":
                s["train"] = w0.tile(6)                   # in-sample: the macro's own world (reported, not gated)
            res = VF.verify_policy(mk, cfg, s, episodes=EPISODES, label=f"cal/{name}/rep{rep}", implicit=implicit,
                                   learner=is_learner)
            res.pop("_full")
            res["case"], res["rep"], res["utc"] = name, rep, utc()
            res["score"] = CB.score_case(name, res)
            f.write_text(dumps(res))
            os.chmod(f, 0o600)
            v = {cid: c["verdict"] for cid, c in res["candidates"].items() if c["verdict"] not in ("UNUSED",
                                                                                                  "NOT_EVALUATED")}
            print(f"[{utc()}] rep{rep} {name}: {time.time() - t0:.0f}s {v}", flush=True)


def cmd_table(a):
    from crucible6.skills import calibration as CB
    rows, per_case, files = [], {}, {}
    for f in sorted(OUT.glob("rep*/*.json")):
        res = json.loads(f.read_text())
        files[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
        rows += [dict(r, rep=res["rep"]) for r in res["score"]]
        pc = per_case.setdefault(res["case"], {"reps": [], "edges": [], "metrics": []})
        pc["reps"].append(res["rep"])
        pc["edges"].append([{k: e.get(k) for k in ("kind", "parent", "child", "from", "to", "containment_fraction")}
                            for e in res["edges"]])
        pc["metrics"].append({k: res["metrics"].get(k) for k in ("n_validated_skills", "n_motor_routines",
                                                                  "max_composition_depth", "evaluation_transitions",
                                                                  "wall_seconds")})
        if res["case"] == "A-open-loop-macro":
            c = res["candidates"].get("L0:1", {})
            ins = (c.get("train") or {}).get("pred", {})
            pc.setdefault("macro_in_sample", []).append({p: {"rate_skill": s.get("rate_skill"), "excess": s.get("mean")}
                                                         for p, s in ins.items() if p in ("grasp", "react",
                                                                                          "credit_pos")})
            pc.setdefault("macro_V", []).append({p: {"rate_skill": s.get("rate_skill"), "excess": s.get("mean")}
                                                 for p, s in ((c.get("V") or {}).get("pred") or {}).items()
                                                 if p in ("grasp", "react", "credit_pos")})
    known = {"P-forager-heater": [("L1:1", "L0:2"), ("L1:2", "L0:3")], "A-fidget-watch": [("L1:1", "L0:2"),
                                                                                         ("L1:2", "L0:3")]}
    for case, want in known.items():
        if case in per_case:
            per_case[case]["known_composition_edges_recovered"] = [
                all(any(e["kind"] == "composition" and e["parent"] == p and e["child"] == c for e in es)
                    for p, c in want) for es in per_case[case]["edges"]]
    table = CB.calibration_table(rows)
    out = {"schema": "crucible6/sk-calibration/v1", "development": True, "utc": utc(),
           "note": "scripted controllers are calibration references only, never evidence of discovery",
           "protocol_version": None, "summary": table, "per_case": per_case, "rows": rows, "files_sha256": files}
    from crucible6.skills.protocol import SKILL_PROTOCOL, protocol_sha256
    out["protocol_version"], out["protocol_sha256"] = SKILL_PROTOCOL["version"], protocol_sha256()
    RESULTS.mkdir(parents=True, exist_ok=True)
    from crucible6.skills.records import dumps
    (RESULTS / "calibration.json").write_text(json.dumps(json.loads(dumps(out)), indent=1, sort_keys=True))
    print(json.dumps(table, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--reps", default="0,1,2")
    p.add_argument("--cases", default="")
    p.add_argument("--force", action="store_true")
    sub.add_parser("table")
    a = ap.parse_args(argv)
    {"run": cmd_run, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    main()
