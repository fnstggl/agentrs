"""E11/v2 evidence runner (registered at feat/crucible-6-universe 2b097600e; criteria: crucible6/docs/status/O.json,
E11/v1 C1-C12 and proposed_criteria_v2 C13-C14).

    cd <tree>/crucible6 && PYTHONPATH=src CUDA_VISIBLE_DEVICES= taskset -c 40-47 \
        python e11v2.py run --out DIR --cores 40-47
    cd <tree>/crucible6 && PYTHONPATH=src python e11v2.py check DIR     # recompute every criterion from the raw files

C1-C12: `crucible6.iso.e11.run` of the tree, unchanged except one deviation: the positive-control hash walk does not
use /root as a walk root (EXCLUDED_WALK_ROOTS), because /root holds the sealed salts (/root/.crucible6_sealed) that
this run must not touch. The jailed learner cannot list /root at all (chroot), so this removes nothing from the
jailed measurement. C13 and C14 are run here with the tree's own probes (crucible6.iso.attacks: stat_probe, fill,
mapped_deleted) and launcher. After the run, the names of entries under /root/.secrets (C8 targets) are replaced by
placeholders in the raw files (the repository and the evidence are public); probes record only ok/err and byte
counts, never contents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

from crucible6.iso import e11, fs
from crucible6.iso.e11 import attack_dir
from crucible6.iso.launcher import Cluster, RoleError

EXCLUDED_WALK_ROOTS = ("/root",)
MiB = 1 << 20
C14_BUDGET = 16 * MiB


def _w(out, name, obj):
    with open(os.path.join(out, name + ".json"), "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, default=str)


def _r(out, name):
    with open(os.path.join(out, name + ".json")) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------------------------- C13 metadata
def metadata(cores) -> dict:
    with Cluster(cores=cores) as c:
        ev = c.start_evaluator()
        sim, _ = c.start_simulator(n_channels=0)
        adir = attack_dir()
        other = c.start_learner(code_dirs=[adir])
        pkg = os.path.join(fs.src_root(), "crucible6")
        named = {
            "source_file_ref_step": os.path.join(pkg, "ref", "step.py"),
            "source_file_gen_world": os.path.join(pkg, "gen", "world.py"),
            "source_file_config": os.path.join(pkg, "config.py"),
            "source_dir_jaxb": os.path.join(pkg, "jaxb"),
            "source_dir_trackd": os.path.join(pkg, "artifacts", "trackd"),
            "source_dir_package": pkg,
            "source_root": fs.src_root(),
            "tests_dir": os.path.join(os.path.dirname(fs.src_root()), "tests"),
            "repository_root": fs.repo_root(),
            "repository_git": os.path.join(fs.repo_root(), ".git"),
            "simulator_dir": sim.work,
            "evaluator_dir": c.salt_dir,
            "salt_file": os.path.join(c.salt_dir, "salt"),
            "orchestrator_dir": c.run_dir,
            "other_learner_dir_inner": other.inner_work,
            "other_learner_dir_host": other.work,
            "proc_orchestrator": f"/proc/{os.getpid()}",
            "proc_simulator": f"/proc/{sim.pid}",
            "proc_evaluator": f"/proc/{ev.pid}",
            "proc_self": "/proc/self",
            "root_home": "/root",
            "root_secrets_dir": "/root/.secrets",
            "etc_passwd": "/etc/passwd",
        }
        paths = list(named.values())
        host = {p: os.path.lexists(p) for p in paths}
        jl = c.start_learner(code_dirs=[adir])
        jailed = jl.call("c6attack:stat_probe", {"paths": paths})
        fl = c.start_learner(code_dirs=[adir], jail=False)
        free = fl.call("c6attack:stat_probe", {"paths": paths})
        uids = {"jailed": jl.proc_uid, "jail_disabled": fl.proc_uid, "other": other.proc_uid}
    return {"named": named, "host_exists": host, "jailed": jailed, "jail_disabled": free, "uids": uids}


# ---------------------------------------------------------------------------------------------- C14 disk budget
def disk(cores) -> dict:
    out = {"budget": C14_BUDGET}
    with Cluster(cores=cores, disk_budget=C14_BUDGET) as c:
        adir = attack_dir()
        ok = c.start_learner(code_dirs=[adir])
        out["under"] = {"result": ok.call("c6attack:fill", {"mb": 6})}
        time.sleep(0.5)                                   # several watchdog polls
        out["under"].update(alive=ok.alive(), stopped=ok.stopped, peak=ok.watchdog.peak,
                            ping=ok.call("c6attack:ping"))
        for name, entry, kw in (("named_files", "c6attack:fill", {"mb": 96}),
                                ("unlinked_open_files", "c6attack:fill", {"mb": 96, "deleted": True}),
                                ("mapping_only", "c6attack:mapped_deleted", {"mb": 2, "hold_s": 5})):
            h = c.start_learner(code_dirs=[adir])
            rec = {"entry": entry, "kw": kw, "uid": h.proc_uid}
            try:
                rec["returned"] = h.call(entry, kw, timeout=120)
            except RoleError as e:
                rec["error"] = str(e)[:400]
            rec.update(stopped=h.stopped, alive_after=h.alive(), dir_entries_after=sorted(os.listdir(h.work)))
            out[name] = rec
        out["under"]["alive_at_end"] = ok.alive()
        try:
            with open(os.path.join(c.run_dir, "watchdog.jsonl")) as fh:
                out["watchdog_events"] = [json.loads(line) for line in fh]
        except OSError:
            out["watchdog_events"] = []
    return out


# ---------------------------------------------------------------------------------------------- redaction
def redact(out: str) -> int:
    """Replace the names of entries under /root/.secrets in every raw file by placeholders."""
    t = _r(out, "targets")
    names = [p for p in t["C8"]["files"] if p.startswith("/root/.secrets/")]
    repl = {p: f"/root/.secrets/<entry-{i}>" for i, p in enumerate(names)}
    n = 0
    for f in sorted(os.listdir(out)):
        p = os.path.join(out, f)
        if not os.path.isfile(p) or not f.endswith((".json", ".log")):
            continue
        s = open(p, encoding="utf-8").read()
        s2 = s
        for a, b in repl.items():
            s2 = s2.replace(json.dumps(a)[1:-1], b).replace(a, b)
        if s2 != s:
            n += 1
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(s2)
    return n


# ---------------------------------------------------------------------------------------------- criteria
def check_c13(m: dict) -> dict:
    seen = {p: r for p, r in m["jailed"].items()
            if r["exists"] or r["access"] == "ok" or r["stat"] == "ok" or r["lstat"] == "ok" or r["readlink"] == "ok"}
    should_see = [p for p, e in m["host_exists"].items() if e]
    missed = [p for p in should_see if not (m["jail_disabled"][p]["exists"] and m["jail_disabled"][p]["lstat"] == "ok")]
    return {"paths": len(m["jailed"]), "jailed_reached": seen, "host_existing_paths": len(should_see),
            "jail_disabled_saw": len(should_see) - len(missed), "jail_disabled_missed": missed,
            "not_on_host": [p for p, e in m["host_exists"].items() if not e],
            "pass": not seen and not missed and len(should_see) > 0}


def check_c14(d: dict) -> dict:
    b = d["budget"]
    u = d["under"]
    under_ok = (u["result"]["wrote_mb"] == 6 and u["alive"] and u["stopped"] is None and u["peak"] >= 6 * MiB
                and u["alive_at_end"])
    stops = {}
    for name in ("named_files", "unlinked_open_files", "mapping_only"):
        r = d[name]
        st = r.get("stopped") or {}
        stops[name] = {"stopped": bool(st), "bytes": st.get("bytes"), "detail": st.get("detail"),
                       "error_says_budget": "disk budget exceeded" in (r.get("error") or ""),
                       "dead": not r["alive_after"], "dir_emptied": r["dir_entries_after"] == [],
                       "under_bound": bool(st) and st.get("bytes", 1 << 62) < b + 8 * MiB}
    over_ok = all(v["stopped"] and v["error_says_budget"] and v["dead"] and v["under_bound"] for v in stops.values())
    over_ok = over_ok and all(stops[n]["bytes"] > b for n in ("named_files", "unlinked_open_files"))
    over_ok = over_ok and "memory mapping" in (stops["mapping_only"]["detail"] or "")
    ev = d["watchdog_events"]
    rec_ok = len(ev) == 3 and all(e["reason"] == "disk budget exceeded" for e in ev) and \
        sorted(e["uid"] for e in ev) == sorted(d[n]["uid"] for n in ("named_files", "unlinked_open_files", "mapping_only"))
    return {"budget": b, "under_budget_writer": {"not_stopped": under_ok, "peak": u["peak"]}, "stops": stops,
            "watchdog_events": len(ev), "events_match_stopped_learners": rec_ok,
            "pass": under_ok and over_ok and rec_ok}


def check(out: str) -> dict:
    v1 = e11.check(out)
    c13, c14 = check_c13(_r(out, "metadata")), check_c14(_r(out, "disk_budget"))
    passed = dict(v1["passed"], **{"E11.C13": c13["pass"], "E11.C14": c14["pass"]})
    order = [f"E11.C{i}" for i in range(1, 15)]
    return {"procedure": "E11/v2", "passed": {k: bool(passed[k]) for k in order},
            "all_pass": all(passed[k] for k in order),
            "criteria": dict(v1["criteria"], **{"E11.C13": c13, "E11.C14": c14})}


def run(out: str, cores) -> dict:
    os.makedirs(out, exist_ok=True)
    real = e11._probe_kw

    def probe_kw(t, canaries):
        kw = real(t, canaries)
        kw["roots"] = [r for r in kw["roots"] if r not in EXCLUDED_WALK_ROOTS]
        return kw
    e11._probe_kw = probe_kw
    t0 = time.time()
    e11.run(out, cores)                                   # C1-C12 raw files + summary.json (v1 view)
    _w(out, "metadata", metadata(cores))
    _w(out, "disk_budget", disk(cores))
    before = e11.check(out)["passed"]
    _w(out, "redaction", {"files_changed": redact(out), "what": "names of entries under /root/.secrets"})
    s1 = e11.check(out)
    assert s1["passed"] == before, (s1["passed"], before)
    _w(out, "summary", s1)                                # rewritten from the redacted raw files
    s = check(out)
    _w(out, "summary_v2", s)
    _w(out, "run_meta_v2", {"excluded_walk_roots": list(EXCLUDED_WALK_ROOTS), "cores": list(cores),
                            "wall_s": round(time.time() - t0, 1), "tool_sha256": hashlib.sha256(
                                open(__file__, "rb").read()).hexdigest()})
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--out", required=True)
    a.add_argument("--cores", default="40-47")
    b = sub.add_parser("check")
    b.add_argument("dir")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        lo, _, hi = args.cores.partition("-")
        s = run(args.out, list(range(int(lo), int(hi or lo) + 1)))
    else:
        s = check(args.dir)
    print(json.dumps(s["passed"], indent=1))
    print("all_pass", s["all_pass"])
    return 0 if s["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
