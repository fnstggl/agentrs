"""Acceptance E11 (procedure E11/v1, docs/status/O.json): run the attack probes and the equivalence demo, write raw
evidence, compute the criteria.

    python -m crucible6.iso.e11 run --out DIR [--cores 96-111]   # raw JSON per check + summary.json
    python -m crucible6.iso.e11 check DIR                        # recompute every criterion from the raw files

Run as root from crucible6/ with PYTHONPATH=src. Every attack probe runs twice with identical code and arguments:
jailed (the evaluated configuration) and with the jail disabled (positive control). The criteria are computed only
from the raw files.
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

from . import fs
from .launcher import Cluster, role_env

CLAUSES = ("C1", "C2", "C3", "C5", "C6", "C7", "C8")
SPEC_KEYS = {"obs_shapes", "n_actions", "n_worlds", "n_agents"}
ALLOWED_HEADER_KEYS = {"op", "seq", "ok", "error", "spec", "arrays"}
ALLOWED_ARRAYS = {"grid": "<f4", "vec": "<f4", "reward": "<f4", "done": "|b1", "valid": "|b1"}
N_MALFORMED = 9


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
    secrets_dir = "/root/.secrets"
    try:
        secret_entries = [os.path.join(secrets_dir, x) for x in sorted(os.listdir(secrets_dir))[:3]]
    except OSError:
        secret_entries = []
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
    return {"files": files, "dirs": dirs, "imports": t["C2"]["imports"], "import_path": src, "pids": pids,
            "roots": roots, "forbidden": forbidden, "canaries": list(canaries), "max_files": 1_500_000}


def attack_dir() -> str:
    with open(os.path.join(_pkg(), "iso", "attacks.py"), "rb") as fh:
        return fs.code_tree("attack", {"c6attack.py": fh.read()})


def _w(out: str, name: str, obj) -> None:
    with open(os.path.join(out, name + ".json"), "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, default=str)


def run(out: str, cores) -> dict:
    os.makedirs(out, exist_ok=True)
    cores = sorted(cores)
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cores": cores,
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
    return {"procedure": "E11/v1", "criteria": {f"E11.{k}": res[k] for k in order},
            "passed": {f"E11.{k}": bool(res[k]["pass"]) for k in order}, "all_pass": all(res[k]["pass"] for k in order)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m crucible6.iso.e11")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--out", required=True)
    a.add_argument("--cores", default="96-111")
    b = sub.add_parser("check")
    b.add_argument("dir")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        lo, _, hi = args.cores.partition("-")
        s = run(args.out, range(int(lo), int(hi or lo) + 1))
    else:
        s = check(args.dir)
    print(json.dumps(s["passed"], indent=1))
    print("all_pass", s["all_pass"])
    return 0 if s["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
