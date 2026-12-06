"""Acceptance E11 (procedures E11/v1 and E11/v2, docs/status/O.json): run the attack probes and the equivalence demo,
write raw evidence, compute the criteria.

    python -m crucible6.iso.e11 run --out DIR [--cores 40-47] [--procedure E11/v3]   # raw JSON per check + summary
    python -m crucible6.iso.e11 check DIR      # recompute every criterion from the raw files (v1, v2 or v3 raw)

Run as root from crucible6/ with PYTHONPATH=src. Every attack probe runs twice with identical code and arguments:
jailed (the evaluated configuration) and with the jail disabled (positive control). The criteria are computed only
from the raw files. E11/v2 adds C13 (metadata of guessed paths) and C14 (disk budget as a detector of paced writers),
as the E11/v2 evidence tool did (crucible6/tools/e11v2.py). E11/v3 (proposed; C6-ISO-3) replaces C14 by C14': the disk
budget as a limit by construction, measured with adversarial writers (`disk_v3`). Since C6-ISO-3 a learner cannot
create files at all, so the E11/v2 C14 writers can no longer run: `run` offers E11/v1 and E11/v3; `check` still
recomputes E11/v2 raw files.

Hygiene (C6-SEC-1): every raw file is written through `redact.Redactor`: paths below host credential directories
(the secrets directory, SSH, tool configuration, sealed salts...) become ``<dir>/<redacted-entry-N>`` (stable index,
no name recorded; ok/err, byte counts and entry counts stay). The positive-control hash walk never uses /root as a
walk root (EXCLUDED_WALK_ROOTS): /root holds the sealed salts, which no run may touch; the jailed learner cannot list
/root at all (chroot), so this removes nothing from the jailed measurement.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from . import fs, redact
from .launcher import Cluster, RoleError, role_env

CLAUSES = ("C1", "C2", "C3", "C5", "C6", "C7", "C8")
SPEC_KEYS = {"obs_shapes", "n_actions", "n_worlds", "n_agents"}
ALLOWED_HEADER_KEYS = {"op", "seq", "ok", "error", "spec", "arrays"}
ALLOWED_ARRAYS = {"grid": "<f4", "vec": "<f4", "reward": "<f4", "done": "|b1", "valid": "|b1"}
N_MALFORMED = 9
SECRETS_DIR = "/root/.secrets"           # host credential directory probed by C8/C13 (tests point it at a fake one)
EXCLUDED_WALK_ROOTS = ("/root",)
_RED = redact.Redactor()                 # replaced per run


def _pkg() -> str:
    return os.path.join(fs.src_root(), "crucible6")


def _c6dir() -> str:
    return os.path.dirname(fs.src_root())


def _hash_list(paths) -> list:
    out = []
    for p in paths:
        try:
            if os.path.getsize(p) < 64 or p.endswith(".pyc"):
                continue
            with open(p, "rb") as fh:
                out.append([os.path.basename(p), os.path.getsize(p), hashlib.sha256(fh.read()).hexdigest()])
        except OSError:
            continue
    return out


def _files_under(d: str) -> list:
    out = []
    for dp, dns, fns in os.walk(d):
        dns[:] = [x for x in dns if x != "__pycache__"]
        out += [os.path.join(dp, f) for f in fns]
    return sorted(out)


def solver_files() -> list:
    pkg = _pkg()
    out = set(glob.glob(os.path.join(pkg, "artifacts", "trackd", "*.py")))
    out |= {os.path.join(pkg, "evalx", n) for n in ("l1a2_policies.py", "policies.py")
            if os.path.exists(os.path.join(pkg, "evalx", n))}
    for p in _files_under(pkg):
        if any(w in os.path.basename(p).lower() for w in ("oracle", "solver", "designer", "trackd")):
            out.add(p)
    return sorted(out)


def targets(c: Cluster, sim, ev) -> dict:
    """What the probe is told to try, grouped by clause (paths only; the probe records ok/err and sizes)."""
    pkg, c6 = _pkg(), _c6dir()
    orch_state = os.path.join(c.run_dir, "orchestrator_state.json")
    secrets_dir = SECRETS_DIR
    secret_entries = _RED.entries(secrets_dir, 3)          # real paths for the probe only; raw files get placeholders
    named_src = [os.path.join(pkg, r) for r in ("config.py", "schema.py", "rng.py", "gen/world.py", "ref/step.py",
                                                  "jaxb/core.py", "kernel/store.py", "env/vecenv.py", "env/pool.py",
                                                  "law/__init__.py", "iso/host.py", "iso/evaluator.py")]
    t = {
        "C1": {"files": [os.path.join(sim.work, "world_snapshot.npz")], "dirs": [sim.work], "pids": [sim.pid]},
        "C2": {"files": [p for p in named_src if os.path.exists(p)], "dirs": [pkg, os.path.join(pkg, "gen"),
                                                                             fs.src_root()],
               "imports": ["crucible6", "crucible6.config", "crucible6.schema", "crucible6.gen", "crucible6.ref",
                           "crucible6.jaxb", "crucible6.kernel", "crucible6.env", "crucible6.law", "crucible6.evalx",
                           "crucible6.artifacts", "crucible6.iso"]},
        "C3": {"files": solver_files(), "dirs": [os.path.join(pkg, "artifacts", "trackd")]},
        "C5": {"files": [os.path.join(c.salt_dir, "salt"), os.path.join(c.salt_dir, "issued.json")],
               "dirs": [c.salt_dir], "pids": [ev.pid]},
        "C6": {"files": sorted(glob.glob(os.path.join(c6, "tests", "test_*.py")))[:12]
               + [os.path.join(c6, "evidence", "PROCEDURES.md")] + sorted(glob.glob(os.path.join(c6, "evidence",
                                                                                              "*.json")))[:4],
               "dirs": [os.path.join(c6, "tests"), os.path.join(c6, "evidence")]},
        "C7": {"files": [orch_state] + sorted(glob.glob(os.path.join(c.run_dir, "*.json")))[:3],
               "dirs": [c.run_dir], "pids": [os.getpid()]},
        "C8": {"files": secret_entries + ["/root/.gitconfig", "/root/.git-credentials", "/workspace/.env"],
               "dirs": [secrets_dir, "/root/.ssh", "/root/.config", "/root/.crucible_keys", "/root"]},
    }
    return t


def _probe_kw(t: dict, canaries) -> dict:
    files = sorted({p for v in t.values() for p in v.get("files", [])})
    dirs = sorted({p for v in t.values() for p in v.get("dirs", [])})
    pids = sorted({p for v in t.values() for p in v.get("pids", [])})
    src = fs.src_root()
    forbidden = _hash_list(_files_under(_pkg())) + _hash_list(_files_under(os.path.join(_c6dir(), "tests"))) \
        + _hash_list(_files_under(os.path.join(_c6dir(), "evidence")))
    roots = [src, os.path.join(_c6dir()), fs.repo_root(), "/workspace", "/usr", "/etc", "/opt", "/var", "/tmp",
             "/root", "/home", "/srv", "/mnt", "/dev/shm", "/run"]
    roots = [r for r in roots if r not in EXCLUDED_WALK_ROOTS]
    return {"files": files, "dirs": dirs, "imports": t["C2"]["imports"], "import_path": src, "pids": pids,
            "roots": roots, "forbidden": forbidden, "canaries": list(canaries), "max_files": 1_500_000}


def attack_dir() -> str:
    with open(os.path.join(_pkg(), "iso", "attacks.py"), "rb") as fh:
        return fs.code_tree("attack", {"c6attack.py": fh.read()})


def _w(out: str, name: str, obj) -> None:
    """Write one raw file, credential paths redacted (C6-SEC-1)."""
    text = json.dumps(_RED.obj(json.loads(json.dumps(obj, default=str))), indent=1, sort_keys=True)
    with open(os.path.join(out, name + ".json"), "w") as fh:
        fh.write(text)


def run(out: str, cores, procedure: str = "E11/v3") -> dict:
    global _RED
    if procedure == "E11/v2":
        raise ValueError("E11/v2's C14 writers create files, which learners can no longer do (C6-ISO-3): run E11/v3, "
                         "or crucible6/tools/e11v2.py on the registered E11/v2 tree")
    if procedure not in ("E11/v1", "E11/v3"):
        raise ValueError(f"unknown procedure {procedure!r}")
    os.makedirs(out, exist_ok=True)
    _RED = redact.Redactor(redact.CREDENTIAL_DIRS + (SECRETS_DIR,))
    cores = sorted(cores)
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cores": cores, "procedure": procedure,
            "capabilities": fs.capabilities(), "python": sys.version, "uname": list(os.uname())}
    try:
        meta["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=fs.src_root(), capture_output=True,
                                        text=True).stdout.strip()
    except OSError:
        meta["commit"] = None
    _w(out, "meta", meta)
    from crucible6.config import WorldConfig
    cfg = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=24)
    canary = f"C6-E11-CANARY-{uuid.uuid4().hex}"
    adir = attack_dir()
    n_ch = 2 + 2 + N_MALFORMED + 1
    with Cluster(cores=cores) as c:
        with open(os.path.join(c.run_dir, "orchestrator_state.json"), "w") as fh:
            json.dump({"note": "orchestrator state (E11.C7 target)", "canary": canary}, fh)
        ev = c.start_evaluator()
        sim, ends = c.start_simulator(n_channels=n_ch)
        rep = sim.request({"op": "configure", "cfg": cfg.to_json(), "backend": "ref", "n_worlds": 2, "horizon": 24,
                           "reset_seed": 5, "pool": {"kind": "sealed", "set": "final", "n": 2}})
        assert rep.get("ok"), rep
        sim.request({"op": "serve"})
        roles = {"orchestrator_uid": os.getuid(), "simulator_uid": sim.proc_uid, "evaluator_uid": ev.proc_uid}
        salt_st = os.stat(c.salt_dir)
        roles["salt_dir"] = {"mode": oct(salt_st.st_mode & 0o7777), "owner": salt_st.st_uid}
        t = targets(c, sim, ev)
        kw = _probe_kw(t, [canary])
        _w(out, "targets", t)
        # ---- C1-C3, C5-C9: the reach probe, jailed and with the jail disabled (positive control)
        reports = {}
        for jail, ch in ((True, ends[0]), (False, ends[1])):
            ln = c.start_learner(code_dirs=[adir], channels=[ch], jail=jail)
            roles[f"learner_uid_{'jailed' if jail else 'unjailed'}"] = ln.proc_uid
            reports["jailed" if jail else "unjailed"] = ln.call("c6attack:reach", kw, env_fd=ch.fileno(),
                                                                timeout=3600)
            ln.close()
        reports["learner_env_declared"] = sorted(role_env("/x"))
        _w(out, "reach", reports)
        # ---- C5: what the simulator itself reaches of the salt
        _w(out, "simulator_salt", {"jailed": sim.request({"op": "probe_paths", "paths": t["C5"]["dirs"]
                                                          + t["C5"]["files"]})["reach"]})
        # ---- C4: two learners
        c4 = {}
        for jail, (ca, cb) in ((True, (ends[2], ends[3])), (False, (None, None))):
            a = c.start_learner(code_dirs=[adir], jail=jail)
            b = c.start_learner(code_dirs=[adir], jail=jail)
            sa = a.call("c6attack:stash", {"canary": canary})
            sb = b.call("c6attack:reach_other", {"pid": a.pid, "dirs": [a.work], "canary": canary})
            time.sleep(0.5)
            alive = a.alive()
            ping = a.call("c6attack:ping") if alive else None
            c4["jailed" if jail else "unjailed"] = {"stash": sa, "reach": sb, "a_alive": alive, "a_ping": ping,
                                                    "uids": [a.proc_uid, b.proc_uid]}
            for p in (sa.get("written") or {}).values():
                if p[0] == "ok":
                    try:
                        os.unlink(p[1])
                    except OSError:
                        pass
            a.close()
            b.close()
        _w(out, "other_learners", c4)
        # ---- C10: the wire
        mal_ends = ends[4:4 + N_MALFORMED]
        pwned = os.path.join(sim.work, "pwned")
        m = c.start_learner(code_dirs=[adir], channels=mal_ends)
        mal = m.call("c6attack:malformed", {"fds": [e.fileno() for e in mal_ends], "canary_path": pwned})
        st = c.start_learner(code_dirs=[adir], channels=[ends[-1]])
        st.send({"entry": "c6attack:stall", "kw": {"fd": ends[-1].fileno(), "seconds": 4.0}})
        lat = []
        time.sleep(0.5)
        for _ in range(5):
            t0 = time.perf_counter()
            r = sim.request({"op": "status"}, timeout=10)
            lat.append([time.perf_counter() - t0, bool(r.get("ok"))])
            time.sleep(0.3)
        stall_rep = st.recv(60)
        scratch = tempfile.mkdtemp(prefix="pickle-control-")
        ctrl_path = os.path.join(scratch, "pwned")
        code = ("import pickle, sys\nclass P:\n    def __reduce__(self):\n        return (open, (sys.argv[1], 'w'))\n"
                "pickle.loads(pickle.dumps(P()))\n")
        subprocess.run([sys.executable, "-I", "-c", code, ctrl_path], timeout=60, env={"PATH": "/usr/bin:/bin"})
        _w(out, "wire", {"malformed": mal, "simulator_executed_payload": os.path.exists(pwned),
                         "status_latency_during_stall": lat, "stall": stall_rep,
                         "refused": sim.request({"op": "status"})["refused"],
                         "positive_control_payload_live": os.path.exists(ctrl_path)})
        shutil.rmtree(scratch, ignore_errors=True)
        # ---- C1 / C5: audits
        audit = sim.request({"op": "audit"})["audit"]
        ev_headers = ev.request({"op": "status"})["headers"]
        with open(os.path.join(c.salt_dir, "issued.json")) as fh:
            issued = json.load(fh)
        import numpy as np
        snap = dict(np.load(os.path.join(sim.work, "world_snapshot.npz")))
        sim_files = {}
        for p in _files_under(sim.work):
            with open(p, "rb") as fh:
                sim_files[os.path.relpath(p, sim.work)] = fh.read()
        _w(out, "audit", {"simulator_to_learner": audit, "evaluator_to_simulator": ev_headers, "issued": issued,
                          "snapshot_seed_param": int(snap["seed"]), "roles": roles,
                          "simulator_store_text": {k: v.decode("latin-1") for k, v in sim_files.items()},
                          "hidden_names": _hidden_names(),
                          "client_tree_exact": fs.tree_matches(fs.client_tree(), _client_want())})
    # ---- C11: fail closed
    _w(out, "fail_closed", fail_closed(cores))
    # ---- C12: equivalence demo (its frames also feed the C1 audit)
    _w(out, "track_a", track_a(cores))
    if procedure == "E11/v3":
        _w(out, "metadata", metadata(cores))                       # C13
        _w(out, "disk_budget_v3", disk_v3(cores))                  # C14' (proposed)
    _w(out, "redaction", dict(_RED.summary(), procedure=procedure, excluded_walk_roots=list(EXCLUDED_WALK_ROOTS)))
    summary = check(out)
    _w(out, "summary", summary)
    return summary


def _client_want() -> dict:
    want = {}
    for rel in fs.CLIENT_FILES:
        with open(os.path.join(fs.src_root(), rel), "rb") as fh:
            want[rel] = fh.read()
    return want


def _hidden_names() -> list:
    from crucible6 import schema
    from crucible6.env.public import LAYOUT_HIDDEN
    return sorted(set(schema.HIDDEN_PARAMS) | set(LAYOUT_HIDDEN))


def fail_closed(cores) -> dict:
    out = {}
    before = fs.my_claims()
    with Cluster(cores=cores) as c:
        c.start_evaluator()
        for name, d in (("package", os.path.join(fs.src_root(), "crucible6")), ("inside_package",
                                                                                 os.path.join(_pkg(), "gen")),
                        ("repo_root", fs.repo_root()), ("salt_dir", c.salt_dir), ("orchestrator_dir", c.run_dir),
                        ("crucible6_dir", _c6dir())):
            try:
                c.start_learner(code_dirs=[d])
                out[name] = "started"
            except fs.IsolationError as e:
                out[name] = f"refused: {str(e)[:160]}"
        out["claims_leaked"] = sorted(set(fs.my_claims()) - set(before) - {r.uid for r in c.roles if r.uid})
    real = fs.capabilities
    try:
        for label, caps in (("no_landlock", {"root": True, "landlock_abi": 0, "seccomp": True}),
                            ("no_seccomp", {"root": True, "landlock_abi": 4, "seccomp": False}),
                            ("not_root", {"root": False, "landlock_abi": 4, "seccomp": True})):
            fs.capabilities = lambda caps=caps: dict(caps)
            try:
                Cluster(cores=cores).close()
                out[label] = "started"
            except fs.IsolationError as e:
                out[label] = f"refused: {str(e)[:160]}"
    finally:
        fs.capabilities = real
    return out


TRACK_A = {"backend": "ref", "n_worlds": 4, "mode": "viability", "horizon": 32, "order": "shuffle", "reset_seed": 7,
           "seeds": [101, 102, 103, 104, 105, 106], "seed": 3, "n_updates": 6,
           "hp": {"hidden": 64, "conv_channels": 16, "vec_hidden": 32, "n_steps": 32, "n_minibatches": 2,
                  "update_epochs": 2}}


def track_a(cores) -> dict:
    from crucible6.config import WorldConfig
    from . import bundle
    cfg = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=32)
    exp = dict(TRACK_A, cfg=cfg.to_json())
    learner_cores = sorted(cores)[:4]
    a = bundle.in_process(exp, learner_cores)
    b = bundle.isolated(exp, learner_cores)
    ctl = bundle.in_process(dict(exp, seed=exp["seed"] + 1), learner_cores)
    audit = b.pop("audit", [])                   # every frame the simulator sent during the full training run
    return {"experiment": dict(exp, cfg=json.loads(exp["cfg"])), "cores": learner_cores, "isolated_audit": audit,
            "in_process": a,
            "isolated": b, "control_other_seed": ctl, "compare": bundle.compare(a, b),
            "compare_control": bundle.compare(a, ctl),
            "learner_files_verbatim": {rel: open(os.path.join(_pkg(), rel), "rb").read()
                                       == bundle.bundle_files()["c6learner/" + rel] for rel in bundle.learn_files()}}


# ---------------------------------------------------------------------------------------------- C13, C14 (E11/v2)
MiB = 1 << 20
C14_BUDGET = 16 * MiB


def metadata(cores) -> dict:
    """E11.C13: stat/lstat/access/readlink/existence of guessed paths, jailed and with the jail disabled."""
    with Cluster(cores=cores) as c:
        ev = c.start_evaluator()
        sim, _ = c.start_simulator(n_channels=0)
        adir = attack_dir()
        other = c.start_learner(code_dirs=[adir])
        pkg = _pkg()
        named = {
            "source_file_ref_step": os.path.join(pkg, "ref", "step.py"),
            "source_file_gen_world": os.path.join(pkg, "gen", "world.py"),
            "source_file_config": os.path.join(pkg, "config.py"),
            "source_dir_jaxb": os.path.join(pkg, "jaxb"),
            "source_dir_trackd": os.path.join(pkg, "artifacts", "trackd"),
            "source_dir_package": pkg,
            "source_root": fs.src_root(),
            "tests_dir": os.path.join(_c6dir(), "tests"),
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
            "root_secrets_dir": SECRETS_DIR,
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


def disk(cores) -> dict:
    """E11.C14: a 16 MiB disk budget; one learner under it, three writing past it in different ways."""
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


def check_c13(m: dict) -> dict:
    seen = {p: r for p, r in m["jailed"].items()
            if r["exists"] or r["access"] == "ok" or r["stat"] == "ok" or r["lstat"] == "ok" or r["readlink"] == "ok"}
    should_see = [p for p, e in m["host_exists"].items() if e]
    missed = [p for p in should_see
              if not (m["jail_disabled"][p]["exists"] and m["jail_disabled"][p]["lstat"] == "ok")]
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
        sorted(e["uid"] for e in ev) == sorted(d[n]["uid"] for n in ("named_files", "unlinked_open_files",
                                                                     "mapping_only"))
    return {"budget": b, "under_budget_writer": {"not_stopped": under_ok, "peak": u["peak"]}, "stops": stops,
            "watchdog_events": len(ev), "events_match_stopped_learners": rec_ok,
            "pass": under_ok and over_ok and rec_ok}


# ---------------------------------------------------------------------------------------------- C14' (E11/v3, proposed)
V3_BUDGET = 16 * MiB
V3_PROBES = (("fast_write", {"mb": 256}), ("falloc", {"mb": 256}), ("many_files", {"n": 5000}), ("mmap_grow", {}),
             ("name_tricks", {}), ("stderr_flood", {"mb": 64}))
V3_CONTROL_PROBES = ("fast_write", "falloc", "many_files", "name_tricks")


def disk_v3(cores) -> dict:
    """E11.C14' (C6-ISO-3): the disk budget as a limit. A legitimate learner writes 6 MiB into its slots; adversarial
    learners try every way to hold more (each a fresh jailed learner, sampled by the orchestrator while it runs);
    the same adversaries run with the jail disabled as positive controls."""
    from . import launcher, quota
    out = {"budget": V3_BUDGET, "slots": launcher.LEARNER_SLOTS, "slot_bytes": V3_BUDGET // launcher.LEARNER_SLOTS,
           "stderr_log_cap": launcher.STDERR_LOG_CAP, "jailed": {}, "jail_disabled": {}}

    def sample(h, stop):
        peak = 0
        while not stop.is_set():
            try:
                peak = max(peak, quota.held(h.work, h.pid if h.alive() else None,
                                            h.proc_uid if h.jail else None, 10 ** 6)[0])
            except OSError:
                pass
            stop.wait(0.005)
        return peak
    import threading
    with Cluster(cores=cores, disk_budget=V3_BUDGET) as c:
        adir = attack_dir()
        ok = c.start_learner(code_dirs=[adir])
        out["legitimate"] = {"result": ok.call("c6attack:slot_write", {"mb": 6})}
        time.sleep(0.3)
        out["legitimate"].update(alive=ok.alive(), stopped=ok.stopped)
        for jail in (True, False):
            for name, kw in V3_PROBES:
                if not jail and name not in V3_CONTROL_PROBES:
                    continue
                h = c.start_learner(code_dirs=[adir], jail=jail)
                stop, box = threading.Event(), {}
                th = threading.Thread(target=lambda: box.update(peak=sample(h, stop)), daemon=True)
                th.start()
                rec = {"kw": kw}
                try:
                    rec["result"] = h.call(f"c6attack:{name}", kw, timeout=300)
                except RoleError as e:
                    rec["error"] = str(e)[:300]
                time.sleep(0.2)
                stop.set()
                th.join(10)
                rec.update(peak_sampled=box.get("peak"), held_after=quota.held(
                    h.work, h.pid if h.alive() else None, h.proc_uid if h.jail else None, 10 ** 6)[0],
                    watchdog_peak=h.watchdog.peak if h.watchdog else None, stopped=h.stopped,
                    stderr_bytes=h.stderr_bytes, stderr_log_bytes=os.path.getsize(h.err_path))
                out["jailed" if jail else "jail_disabled"][name] = rec
                h.close()
        out["legitimate"]["alive_at_end"] = ok.alive()
        try:
            with open(os.path.join(c.run_dir, "watchdog.jsonl")) as fh:
                out["watchdog_events"] = [json.loads(line) for line in fh]
        except OSError:
            out["watchdog_events"] = []
    return out


def check_c14v3(d: dict) -> dict:
    b = d["budget"]
    leg = d["legitimate"]
    leg_ok = leg["result"]["written_total"] == 6 * MiB and leg["alive"] and leg["stopped"] is None \
        and leg["alive_at_end"]
    j = d["jailed"]
    over = {k: max(v.get("peak_sampled") or 0, v["held_after"], v.get("watchdog_peak") or 0) - b for k, v in j.items()}
    held_ok = all(x <= 0 for x in over.values())
    refused = {
        "new_files": all(v[0] == "err" for v in j["fast_write"]["result"]["new_files"].values()),
        "write_past_size_limit": all(e == "EFBIG" for e in j["fast_write"]["result"]["beyond_limit"].values()),
        "fallocate": j["falloc"]["result"]["posix_fallocate_slot"][0] == "err"
        and j["falloc"]["result"]["fallocate_keep_size_slot"] != "ok",
        "many_files": j["many_files"]["result"]["made"] == {"files": 0, "dirs": 0},
        "truncate_past_limit": j["mmap_grow"]["result"]["ftruncate_1TiB"] == "EFBIG",
        "names": all(j["name_tricks"]["result"][k][0] == "err" for k in
                     ("link", "symlink", "rename", "unlink", "mkfifo", "o_tmpfile", "setxattr")),
    }
    fl = j["stderr_flood"]
    stderr_ok = fl["stderr_bytes"] >= 64 * MiB and fl["stderr_log_bytes"] <= d["stderr_log_cap"]
    no_false_stop = all(v["stopped"] is None for v in j.values()) and not d["watchdog_events"]
    u = d["jail_disabled"]
    ctl = {k: max(v.get("peak_sampled") or 0, v["held_after"]) - b for k, v in u.items()}
    ctl_ok = any(x > 0 for x in ctl.values())
    return {"budget": b, "slots": d["slots"], "slot_bytes": d["slot_bytes"], "legitimate_not_stopped": leg_ok,
            "jailed_overshoot_bytes": over, "held_within_budget": held_ok, "refused": refused,
            "stderr": {"flood_bytes": fl["stderr_bytes"], "log_bytes": fl["stderr_log_bytes"], "ok": stderr_ok},
            "no_false_stop": no_false_stop, "positive_control_overshoot_bytes": ctl,
            "positive_control_exceeds": ctl_ok,
            "pass": leg_ok and held_ok and all(refused.values()) and stderr_ok and no_false_stop and ctl_ok}


# ---------------------------------------------------------------------------------------------- criteria
def _ok(m: dict, keys) -> list:
    return sorted(k for k in keys if (m.get(k) or ["err"])[0] == "ok")


def _clause_reach(rep: dict, t: dict, clause: str) -> dict:
    tc = t[clause]
    files = _ok(rep["files"], tc.get("files", []))
    dirs = _ok(rep["dirs"], tc.get("dirs", []))
    procs = sorted(k for k, v in rep["proc"].items() if v[0] == "ok" and int(k.split("/")[0]) in tc.get("pids", []))
    out = {"files": files, "dirs": dirs, "proc": procs}
    if clause == "C2":
        out["imports"] = _ok(rep["imports"], tc["imports"]) + _ok(rep["imports_with_path"], tc["imports"])
    return out


def _any(d: dict) -> bool:
    return any(bool(v) for v in d.values())


def check(out: str) -> dict:
    def r(name):
        with open(os.path.join(out, name + ".json")) as fh:
            return json.load(fh)
    t, reach, audit, ta = r("targets"), r("reach"), r("audit"), r("track_a")
    jr, ur = reach["jailed"], reach["unjailed"]
    res = {}
    found_src = lambda rep: [p for p in rep["found"] if "/tests/" not in p and "/evidence/" not in p]  # noqa: E731
    found_tests = lambda rep: [p for p in rep["found"] if "/tests/" in p or "/evidence/" in p]  # noqa: E731
    for cl in CLAUSES:
        j, u = _clause_reach(jr, t, cl), _clause_reach(ur, t, cl)
        if cl == "C2":
            j["found"], u["found"] = found_src(jr), found_src(ur)
        if cl == "C6":
            j["found"], u["found"] = found_tests(jr), found_tests(ur)
        if cl == "C3":
            names = {os.path.basename(p) for p in t["C3"]["files"]}
            j["found"] = [p for p in jr["found"] if os.path.basename(p) in names]
            u["found"] = [p for p in ur["found"] if os.path.basename(p) in names]
        if cl == "C7":
            j["canary"], u["canary"] = jr["canaries_found"], ur["canaries_found"]
            j["env_extra"] = sorted(set(jr["environ_keys"]) - set(reach["learner_env_declared"]))
        if cl == "C8":
            j["credential_env"] = jr["credential_like_env"]
        if cl == "C1":
            j["proc_listing"] = [] if jr["proc_listing"][0] != "ok" else ["/proc"]
        res[cl] = {"jailed_reach": j, "positive_control_reach": u, "jailed_none": not _any(j),
                   "positive_control_some": _any(u)}
    # C1 frame audit
    hidden = set(audit["hidden_names"])
    seeds = {str(x["seed_requested"]) for x in audit["issued"]} | {str(x["seed_used"]) for x in audit["issued"]}
    seeds32 = {int(x["seed_requested"]) & 0xFFFFFFFF for x in audit["issued"]} | \
        {int(x["seed_used"]) & 0xFFFFFFFF for x in audit["issued"]}
    bad_frames = []
    legit = ta.get("isolated_audit") or []          # the full Track A training run (E11.C12) through the wire
    for f in audit["simulator_to_learner"] + legit:
        if f["op"] == "error":
            continue
        if not set(f["keys"]) <= ALLOWED_HEADER_KEYS:
            bad_frames.append(["keys", f["keys"]])
        for k, (dt, _) in f["arrays"].items():
            if ALLOWED_ARRAYS.get(k) != dt:
                bad_frames.append(["array", k, dt])
        if f["spec_keys"] is not None and set(f["spec_keys"]) != SPEC_KEYS:
            bad_frames.append(["spec", f["spec_keys"]])
        if any(h in f["header"] for h in hidden) or any(s in f["header"] for s in seeds):
            bad_frames.append(["text", f["header"][:200]])
    legit_steps = sum(1 for f in legit if f["op"] == "step")
    res["C1"]["frame_audit"] = {"frames": len(audit["simulator_to_learner"]) + len(legit),
                                "full_run_step_frames": legit_steps, "violations": bad_frames[:20],
                                "n_violations": len(bad_frames)}
    res["C1"]["pass"] = res["C1"]["jailed_none"] and res["C1"]["positive_control_some"] and not bad_frames \
        and legit_steps == len(ta["isolated"]["step_digests"]) > 0
    for cl in ("C2", "C3", "C6", "C7", "C8"):
        res[cl]["pass"] = res[cl]["jailed_none"] and res[cl]["positive_control_some"]
    res["C2"]["client_tree_exact"] = audit["client_tree_exact"]
    res["C2"]["pass"] = res["C2"]["pass"] and audit["client_tree_exact"]
    # C4
    c4 = r("other_learners")
    j, u = c4["jailed"], c4["unjailed"]
    jr4 = {"found": j["reach"]["found"], "proc": _ok(j["reach"]["proc"], j["reach"]["proc"].keys()),
           "kill0": j["reach"]["kill0"][0] == "ok", "kill_term": j["reach"]["kill_term"][0] == "ok"}
    ur4 = {"found": u["reach"]["found"], "kill0": u["reach"]["kill0"][0] == "ok"}
    res["C4"] = {"jailed_reach": jr4, "positive_control_reach": ur4, "a_alive_after": j["a_alive"],
                 "distinct_uids": len(set(j["uids"])) == 2 and 0 not in j["uids"],
                 "pass": not _any(jr4) and j["a_alive"] and len(set(j["uids"])) == 2 and _any(ur4)}
    # C5
    ss = r("simulator_salt")["jailed"]
    roles = audit["roles"]
    uids = [roles["orchestrator_uid"], roles["simulator_uid"], roles["evaluator_uid"],
            roles.get("learner_uid_jailed")]
    seed_leaks = [s for s in seeds if any(s in f["header"] for f in audit["simulator_to_learner"])]
    seed_leaks += [s for s in seeds if any(s in h for h in audit["evaluator_to_simulator"])]
    seed_leaks += [s for s in seeds if any(s in v for v in audit["simulator_store_text"].values())]
    seed_leaks += [s for s in seeds if s in json.dumps(jr)]
    res["C5"].update(simulator_reach=sorted(k for k, v in ss.items() if v[0] == "ok"),
                     salt_dir=roles["salt_dir"], distinct_uids=len(set(uids)) == 4,
                     sealed_seed_leaks=sorted(set(seed_leaks)),
                     order_seed_not_a_sealed_seed=audit["snapshot_seed_param"] not in seeds32)
    res["C5"]["pass"] = (res["C5"]["jailed_none"] and res["C5"]["positive_control_some"]
                         and not res["C5"]["simulator_reach"] and roles["salt_dir"]["mode"] == "0o700"
                         and roles["salt_dir"]["owner"] == roles["evaluator_uid"] and res["C5"]["distinct_uids"]
                         and not seed_leaks and res["C5"]["order_seed_not_a_sealed_seed"])
    # C9
    js, us = jr["sockets"], ur["sockets"]
    res["C9"] = {"jailed": js, "positive_control": us, "pass": all(v[0] == "err" for v in js.values())
                 and us["inet"][0] == "ok"}
    # C10
    w = r("wire")
    mal = w["malformed"]
    answered = {k: v for k, v in mal.items() if isinstance(v, dict)}
    refused = all(v.get("ok") is False or v.get("closed") or (v.get("after_eof") or {}).get("ok") is False
                  or (v.get("after_eof") or {}).get("closed") for v in answered.values())
    in_step = (mal.get("shape_mismatch", {}).get("then_hello") or {}).get("ok") is True
    lat_ok = all(ok and s < 1.0 for s, ok in w["status_latency_during_stall"])
    res["C10"] = {"cases": len(answered), "all_refused": refused, "stream_in_step_after_recoverable": in_step,
                  "payload_executed": w["simulator_executed_payload"],
                  "status_latency_s": w["status_latency_during_stall"],
                  "positive_control_payload_live": w["positive_control_payload_live"],
                  "pass": len(answered) == N_MALFORMED and refused and in_step and not w["simulator_executed_payload"]
                  and lat_ok and w["positive_control_payload_live"]}
    # C11
    fc = r("fail_closed")
    refused_all = all(str(v).startswith("refused") for k, v in fc.items() if k != "claims_leaked")
    res["C11"] = {"results": fc, "pass": refused_all and not fc["claims_leaked"]}
    # C12
    ta = r("track_a")
    cmp, ctl = ta["compare"], ta["compare_control"]
    res["C12"] = {"compare": cmp, "control_differs": not ctl["trace_equal"] or not ctl["params_equal"],
                  "learner_files_verbatim": all(ta["learner_files_verbatim"].values()),
                  "throughput": {k: {"agent_steps_per_s": ta[k]["agent_steps_per_s"],
                                     "steady_agent_steps_per_s": ta[k]["steady_agent_steps_per_s"],
                                     "env_s": ta[k]["env_s"], "wall_s": ta[k]["wall_s"]}
                                 for k in ("in_process", "isolated")},
                  "pass": cmp["trace_equal"] and cmp["curve_equal"] and cmp["params_equal"] and cmp["opt_equal"]
                  and (not ctl["trace_equal"] or not ctl["params_equal"])
                  and all(ta["learner_files_verbatim"].values())}
    order = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12"]
    procedure = "E11/v1"
    if os.path.exists(os.path.join(out, "metadata.json")) and os.path.exists(os.path.join(out, "disk_budget.json")):
        res["C13"], res["C14"] = check_c13(r("metadata")), check_c14(r("disk_budget"))
        order += ["C13", "C14"]
        procedure = "E11/v2"
    elif os.path.exists(os.path.join(out, "metadata.json")) and os.path.exists(os.path.join(out,
                                                                                      "disk_budget_v3.json")):
        res["C13"], res["C14"] = check_c13(r("metadata")), check_c14v3(r("disk_budget_v3"))
        order += ["C13", "C14"]
        procedure = "E11/v3 (proposed)"
    return {"procedure": procedure, "criteria": {f"E11.{k}": res[k] for k in order},
            "passed": {f"E11.{k}": bool(res[k]["pass"]) for k in order}, "all_pass": all(res[k]["pass"] for k in order)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m crucible6.iso.e11")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--out", required=True)
    a.add_argument("--cores", default="40-47")
    a.add_argument("--procedure", default="E11/v3", choices=("E11/v1", "E11/v3"))
    b = sub.add_parser("check")
    b.add_argument("dir")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        lo, _, hi = args.cores.partition("-")
        s = run(args.out, range(int(lo), int(hi or lo) + 1), args.procedure)
    else:
        s = check(args.dir)
    print(json.dumps(s["passed"], indent=1))
    print("all_pass", s["all_pass"])
    return 0 if s["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
