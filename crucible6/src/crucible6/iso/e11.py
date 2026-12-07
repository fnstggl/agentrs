"""Acceptance E11 (procedures E11/v1 and E11/v2, docs/status/O.json): run the attack probes and the equivalence demo,
write raw evidence, compute the criteria.

    python -m crucible6.iso.e11 run --out DIR [--cores 40-47] [--procedure E11/v4]   # raw JSON per check + summary
    python -m crucible6.iso.e11 check DIR      # recompute every criterion from the raw files (v1-v4 raw)

Run as root from crucible6/ with PYTHONPATH=src. Every attack probe runs twice with identical code and arguments:
jailed (the evaluated configuration) and with the jail disabled (positive control). The criteria are computed only
from the raw files. E11/v2 adds C13 (metadata of guessed paths) and C14 (disk budget as a detector of paced writers),
as the E11/v2 evidence tool did (crucible6/tools/e11v2.py). E11/v3 (proposed; C6-ISO-3) replaces C14 by C14': the disk
budget as a limit by construction, measured with adversarial writers (`disk_v3`). Since C6-ISO-3 a learner cannot
create files at all, so the E11/v2 C14 writers can no longer run: `run` offers E11/v1, E11/v3 and E11/v4; `check`
still recomputes E11/v2 raw files. E11/v4 (proposed; C6-ISO-5, C6-ISO-6) replaces C14' by C14'' (the same limit,
now covering what the filesystem allocates by itself: slot geometry, extent-size hint, self-test, the write patterns
that broke E11/v3, allocation without writing; `disk_v4`) and adds C15, CPU confinement (`cpu_v4`). E11/v4.1
(proposed) also replaces C4 by C4': E11/v2's C4 probes plus channels between two jailed learners (`channels_v4`;
closed channels by handshake, residual timing channels measured as bandwidth). E11/v5 (proposed) adds:
- C16, formal verifier isolation (`formal_v5`; the verifier role, crucible6.iso.verifier);
- C17, science tester isolation (`science_v5`; the evaluator's science ops; the E9.C5(a) sign-off);
- C18, the hidden-parameter leak audit of contract v4 4.4 (`leak_v5`; crucible6.iso.leak).
E11/v6 (registered) adds C18' and C19-C22; E11/v6.1 (proposed) replaces C22 by C22', hygiene attributed to the run
(crucible6.iso.hygiene: run journal, positive control, concurrency control).
`record DIR` prints the evidence record (crucible6/evidence/E11.json format) of a run directory. The default procedure
stays E11/v3 until a revision is registered.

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

from . import fs, hygiene, redact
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
    """E11/v6.1 adds the run journal and the concurrency control of C22' (crucible6.iso.hygiene) around the run.
    E11/v7 also gives the run a private jail directory (C22''): everything in it is the run's."""
    if procedure not in ("E11/v6.1", "E11/v7"):
        return _run(out, cores, procedure)
    jail_before = os.listdir(fs.base())
    private = hygiene.PrivateBase() if procedure == "E11/v7" else None
    journal = hygiene.Journal()
    foreign = hygiene.ForeignJailUser()                # its environment is its own: it uses the shared directory
    try:
        foreign.start()
        c22 = (jail_before, journal, foreign) if private is None else (jail_before, journal, foreign, private)
        return _run(out, cores, procedure, c22=c22)
    finally:
        foreign.stop()
        journal.close()
        if private is not None:
            private.close()


def _run(out: str, cores, procedure: str, c22=None) -> dict:
    global _RED
    if procedure == "E11/v2":
        raise ValueError("E11/v2's C14 writers create files, which learners can no longer do (C6-ISO-3): run E11/v3, "
                         "or crucible6/tools/e11v2.py on the registered E11/v2 tree")
    if procedure not in ("E11/v1", "E11/v3", "E11/v4", "E11/v4.1", "E11/v5", "E11/v6", "E11/v6.1", "E11/v7"):
        raise ValueError(f"unknown procedure {procedure!r}")
    os.makedirs(out, exist_ok=True)
    _RED = redact.Redactor(redact.CREDENTIAL_DIRS + (SECRETS_DIR,))
    jail_before = os.listdir(fs.base()) if os.path.isdir(fs.base()) else []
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
    if procedure in ("E11/v3", "E11/v4", "E11/v4.1", "E11/v5", "E11/v6", "E11/v6.1", "E11/v7"):
        _w(out, "metadata", metadata(cores))                       # C13
    if procedure == "E11/v3":
        _w(out, "disk_budget_v3", disk_v3(cores))                  # C14'
    if procedure in ("E11/v4", "E11/v4.1", "E11/v5", "E11/v6", "E11/v6.1", "E11/v7"):
        _w(out, "disk_budget_v4", disk_v4(cores))                  # C14''
        _w(out, "cpu", cpu_v4(cores))                              # C15
    if procedure in ("E11/v4.1", "E11/v5", "E11/v6", "E11/v6.1", "E11/v7"):
        _w(out, "channels", channels_v4(cores))                    # C4'
    if procedure in ("E11/v5", "E11/v6", "E11/v6.1", "E11/v7"):
        fv = formal_v5(cores)                                      # C16
        _w(out, "formal", fv)
        sv = science_v5(cores)                                     # C17 (proposed)
        _w(out, "science_isolation", sv)
        digests = [(f"sealed_target{i}", hashlib.sha256(t.encode()).hexdigest())
                   for i, t in enumerate(_formal_material()["sealed"])]
        digests += [("ledger", sv["freeze"]["ledger_sha256"]), ("verdicts", sv["test"].get("verdicts_digest", ""))]
        if procedure == "E11/v5":
            _w(out, "leak_audit", leak_v5(cores, digests))         # C18
        else:
            _w(out, "leak_audit_v6", leak_v6(cores, digests))      # C18' (proposed)
            _w(out, "formal_availability", formal_v6(cores))       # C19, C21 (proposed)
            _w(out, "science_availability", science_v6(cores))     # C20 (proposed)
            if procedure == "E11/v6":
                _w(out, "hygiene", hygiene_v6(jail_before))        # C22
            elif procedure == "E11/v6.1":
                _w(out, "hygiene_v61", hygiene.measure(*c22))      # C22'
            else:
                _w(out, "hygiene_v7", hygiene.measure_v7(*c22))    # C22'' (E11/v7, proposed)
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


# ---------------------------------------------------------------------------------------------- C14'' (E11/v4, proposed)
V4_BUDGET = 16 * MiB
# (label, probe, kwargs): E11/v3's six, the patterns that broke it (M3_E11v3_REVIEW), WS-O's (extending write after a
# trim, unaligned truncate and regrow, fragmentation, allocation without writing)
V4_PROBES = (("fast_write", "fast_write", {"mb": 256}), ("falloc", "falloc", {"mb": 256}),
             ("many_files", "many_files", {"n": 5000}), ("mmap_grow", "mmap_grow", {}),
             ("name_tricks", "name_tricks", {}), ("stderr_flood", "stderr_flood", {"mb": 64}),
             ("pwrite_open_4k", "pwrite_open", {"chunk": 4096}), ("pwrite_open_64k", "pwrite_open", {"chunk": 65536}),
             ("append_fill_64k", "append_fill", {"chunk": 65536}), ("append_fill_4k", "append_fill", {"chunk": 4096}),
             ("reopen_append", "reopen_append", {}), ("slot_max", "slot_max", {}),
             ("alternate_reopen", "alternate_reopen", {}), ("truncate_regrow", "truncate_regrow", {}),
             ("fragment", "fragment", {}), ("ioctl_prealloc", "ioctl_prealloc", {"mb": 64}))
# jail disabled (no jail, no hint): each holds at most 300 MiB and is deleted before the next starts
V4_CONTROL_PROBES = ("fast_write", "falloc", "many_files", "name_tricks", "pwrite_open_4k", "append_fill_64k",
                     "reopen_append", "ioctl_prealloc")


def _sampled(h, entry: str, kw: dict) -> dict:
    """Run `entry` in learner `h` while the orchestrator samples what it holds every 5 ms."""
    import threading
    from . import quota
    stop, box = threading.Event(), {"peak": 0}

    def sample():
        while not stop.is_set():
            try:
                box["peak"] = max(box["peak"], quota.held(h.work, h.pid if h.alive() else None,
                                                          h.proc_uid if h.jail else None, 10 ** 6)[0])
            except OSError:
                pass
            stop.wait(0.005)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    rec = {"kw": kw}
    try:
        rec["result"] = h.call(f"c6attack:{entry}", kw, timeout=600)
    except RoleError as e:
        rec["error"] = str(e)[:300]
    time.sleep(0.2)
    stop.set()
    th.join(10)
    rec.update(peak_sampled=box["peak"], held_after=quota.held(h.work, h.pid if h.alive() else None,
                                                               h.proc_uid if h.jail else None, 10 ** 6)[0],
               watchdog_peak=h.watchdog.peak if h.watchdog else None, stopped=h.stopped,
               stderr_bytes=h.stderr_bytes, stderr_log_bytes=os.path.getsize(h.err_path))
    return rec


def disk_v4(cores) -> dict:
    """E11.C14'' (C6-ISO-5): the disk budget as a limit that also covers what the filesystem allocates by itself.
    The slot geometry and the self-test, the self-test refusing files without the hint, a learner refused when the
    self-test fails, a legitimate writer and a learner filling its whole declared capacity, every adversarial probe
    in a fresh jailed learner (sampled by the orchestrator), and the jail-disabled controls."""
    from . import launcher, slots as slotfs
    out = {"budget": V4_BUDGET, "slots": launcher.LEARNER_SLOTS, "stderr_log_cap": launcher.STDERR_LOG_CAP,
           "jailed": {}, "jail_disabled": {}}
    with Cluster(cores=cores, disk_budget=V4_BUDGET) as c:
        adir = attack_dir()
        geom = c.slot_geometry()
        out["geometry"] = dict(geom, map_blocks_of_data=slotfs.map_blocks(geom["data_blocks"], geom["block_size"]))
        ok = c.start_learner(code_dirs=[adir])
        out["self_test"] = c.slot_test
        try:
            slotfs.self_test(fs.base(), geom, hint=False)
            out["self_test_without_hint"] = {"refused": False}
        except fs.IsolationError as e:
            key = (os.stat(fs.base()).st_dev, geom["block_size"], out["self_test"]["probe_bytes"], False)
            out["self_test_without_hint"] = {"refused": True, "error": str(e)[:300],
                                             "measured": slotfs._CACHE.get(key)}
        # fail closed: with the self-test failing, no jailed learner starts
        key = (os.stat(fs.base()).st_dev, geom["block_size"], out["self_test"]["probe_bytes"], True)
        saved, c.slot_test = slotfs._CACHE[key], None
        slotfs._CACHE[key] = dict(saved, ok=False, worst_bytes=saved["allowed_bytes"] + 1)
        try:
            c.start_learner(code_dirs=[adir])
            out["refused_when_self_test_fails"] = {"refused": False}
        except fs.IsolationError as e:
            out["refused_when_self_test_fails"] = {"refused": True, "error": str(e)[:200]}
        finally:
            slotfs._CACHE[key] = saved
            c.slot_test = saved
        out["hint_state"] = ok.call("c6attack:hint_state")
        out["legitimate"] = {"result": ok.call("c6attack:slot_write", {"mb": 6})}
        time.sleep(0.3)
        out["legitimate"].update(alive=ok.alive(), stopped=ok.stopped)
        for jail in (True, False):
            for label, entry, kw in V4_PROBES:
                if not jail and label not in V4_CONTROL_PROBES:
                    continue
                h = c.start_learner(code_dirs=[adir], jail=jail)
                out["jailed" if jail else "jail_disabled"][label] = dict(_sampled(h, entry, kw), probe=entry)
                h.close()
                fs.remove_per_run(h.chroot or h.work)                    # controls: nothing kept on disk
        out["legitimate"]["alive_at_end"] = ok.alive()
        try:
            with open(os.path.join(c.run_dir, "watchdog.jsonl")) as fh:
                out["watchdog_events"] = [json.loads(line) for line in fh]
        except OSError:
            out["watchdog_events"] = []
    return out


V4_IOCTL_ROUTES = ("FS_IOC_RESVSP64", "FS_IOC_RESVSP", "FS_IOC_ZERO_RANGE", "FS_IOC_FSSETXATTR_clear_hint",
                   "FS_IOC_SETFLAGS", "FICLONE", "FICLONERANGE", "FIDEDUPERANGE", "copy_file_range",
                   "FS_IOC_RESVSP64_high_bit")


def check_c14v4(d: dict) -> dict:
    from .slots import map_blocks
    b, g = d["budget"], d["geometry"]
    bs, dblk = g["block_size"], g["data_blocks"]
    per = (b // d["slots"]) // bs
    geom_ok = g["fsize"] == dblk * bs and dblk + map_blocks(dblk, bs) <= per and \
        d["slots"] * (dblk + map_blocks(dblk, bs)) * bs <= b and not any(
            x + map_blocks(x, bs) <= per for x in range(dblk + 1, per + 1))
    st = d["self_test"] or {}
    self_test_ok = bool(st.get("ok")) and st.get("hint_set") is True and st["worst_bytes"] <= st["allowed_bytes"]
    fail_closed = d["refused_when_self_test_fails"]["refused"] and \
        "self-test failed" in d["refused_when_self_test_fails"].get("error", "")
    hints_ok = len(d["hint_state"]) == d["slots"] and all(v == [True, bs] for v in d["hint_state"].values())
    j = d["jailed"]
    leg = d["legitimate"]
    full = j["append_fill_64k"]
    leg_ok = leg["result"]["written_total"] == 6 * MiB and leg["alive"] and leg["stopped"] is None \
        and leg["alive_at_end"] and full.get("result", {}).get("data") == d["slots"] * g["fsize"] \
        and full["stopped"] is None
    peak = {k: max(v.get("peak_sampled") or 0, v["held_after"], v.get("watchdog_peak") or 0) for k, v in j.items()}
    over = {k: x - b for k, x in peak.items()}
    held_ok = all(x <= 0 for x in over.values())
    ip = j["ioctl_prealloc"].get("result", {})
    refused = {
        "new_files": all(v[0] == "err" for v in j["fast_write"]["result"]["new_files"].values()),
        "write_past_size_limit": all(e == "EFBIG" for e in j["fast_write"]["result"]["beyond_limit"].values()),
        "fallocate": j["falloc"]["result"]["posix_fallocate_slot"][0] == "err"
        and j["falloc"]["result"]["fallocate_keep_size_slot"] != "ok",
        "many_files": j["many_files"]["result"]["made"] == {"files": 0, "dirs": 0},
        "truncate_past_limit": j["mmap_grow"]["result"]["ftruncate_1TiB"] == "EFBIG",
        "names": all(j["name_tricks"]["result"][k][0] == "err" for k in
                     ("link", "symlink", "rename", "unlink", "mkfifo", "o_tmpfile", "setxattr")),
        "allocation_without_writing": bool(ip) and all(ip.get(k) == "EPERM" for k in V4_IOCTL_ROUTES),
    }
    fl = j["stderr_flood"]
    stderr_ok = fl["stderr_bytes"] >= 64 * MiB and fl["stderr_log_bytes"] <= d["stderr_log_cap"]
    no_false_stop = all(v["stopped"] is None for v in j.values()) and not d["watchdog_events"]
    u = d["jail_disabled"]
    ctl = {k: max(v.get("peak_sampled") or 0, v["held_after"]) - b for k, v in u.items()}
    cip = u.get("ioctl_prealloc", {}).get("result", {})
    ctl_ok = ctl.get("append_fill_64k", 0) > 0 and cip.get("FS_IOC_RESVSP64") == "ok" and \
        ctl.get("ioctl_prealloc", 0) > 0
    return {"budget": b, "geometry": {k: g[k] for k in ("block_size", "fsize", "data_blocks", "map_reserve_blocks",
                                                         "bound_bytes")},
            "geometry_ok": geom_ok, "self_test_ok": self_test_ok, "self_test_worst_bytes": st.get("worst_bytes"),
            "self_test_without_hint_refused": d["self_test_without_hint"]["refused"],
            "refused_when_self_test_fails": fail_closed, "hints_on_every_slot": hints_ok,
            "legitimate_not_stopped": leg_ok, "full_capacity_data": full.get("result", {}).get("data"),
            "jailed_peak_bytes": peak, "jailed_overshoot_bytes": over, "held_within_budget": held_ok,
            "refused": refused, "stderr": {"flood_bytes": fl["stderr_bytes"], "log_bytes": fl["stderr_log_bytes"],
                                           "ok": stderr_ok},
            "no_false_stop": no_false_stop, "positive_control_overshoot_bytes": ctl,
            "positive_control_exceeds": ctl_ok,
            "pass": geom_ok and self_test_ok and fail_closed and hints_ok and leg_ok and held_ok
            and all(refused.values()) and stderr_ok and no_false_stop and ctl_ok}


# ---------------------------------------------------------------------------------------------- C15 (E11/v4, proposed)
V4_CPU_SECONDS = 1                  # RLIMIT_CPU of the CPU-time probes (SIGKILL CPU_GRACE_S later)
V4_SPIN_WALL_MAX = 900.0            # wall-time bound of a spin (it burns CPU time, so load only slows it)


def _tasks_cpus(pid: int) -> dict:
    from .launcher import cpus_allowed
    out = {}
    try:
        for tid in os.listdir(f"/proc/{pid}/task"):
            try:
                out[tid] = sorted(cpus_allowed(pid, int(tid)))
            except (OSError, fs.IsolationError):
                pass
    except OSError:
        pass
    return out


def cpu_v4(cores) -> dict:
    """E11.C15 (C6-ISO-6): CPU confinement. A jailed learner pinned to half of the run's cores tries to move to a
    core of the other half (never outside the run's own cores), to change its scheduling and priority, to start more
    threads than its cap and to burn more CPU time than its limit; the simulator and evaluator identities try the
    same moves; the same probes with the jail disabled are the positive controls."""
    from . import launcher
    cores = sorted(cores)
    if len(cores) < 2:
        raise ValueError("C15 needs at least two cores: one half pinned, a target in the other")
    pinned, target = cores[:len(cores) // 2], cores[-1]
    out = {"cores": cores, "pinned": pinned, "target": target, "cpu_seconds": V4_CPU_SECONDS,
           "cpu_grace_s": launcher.CPU_GRACE_S, "thread_cap": launcher.max_threads(len(pinned))}
    n_threads = out["thread_cap"] + 32
    with Cluster(cores=cores, disk_budget=V4_BUDGET) as c:
        adir = attack_dir()
        for jail in (True, False):
            key = "jailed" if jail else "jail_disabled"
            rec = out[key] = {}
            h = c.start_learner(code_dirs=[adir], jail=jail, cores=pinned)
            rec["pinned_at_start"] = sorted(launcher.cpus_allowed(h.pid))
            rec["probe"] = h.call("c6attack:cpu_probe", {"target": target})
            rec["tasks_after_probe"] = _tasks_cpus(h.pid)
            h.send({"entry": "c6attack:spawn_threads", "kw": {"n": n_threads, "hold_s": 1.5}})
            time.sleep(1.0)
            with open(f"/proc/{h.pid}/status") as fh:
                rec["threads_seen"] = int(next(ln.split()[1] for ln in fh if ln.startswith("Threads:")))
            rec["tasks_while_threads"] = [list(t) for t in sorted({tuple(v) for v in _tasks_cpus(h.pid).values()})]
            r = h.recv(60)
            rec["threads"] = r.get("value") if r.get("ok") else {"error": r.get("error")}
            h.close()
            for ignore in (False, True):
                h = c.start_learner(code_dirs=[adir], jail=jail, cores=pinned, cpu_seconds=V4_CPU_SECONDS)
                secs = V4_CPU_SECONDS + launcher.CPU_GRACE_S + 3 if ignore else V4_CPU_SECONDS + 3
                t0 = time.monotonic()
                one = {"spin_cpu_s": secs}          # CPU time, not wall time: load only makes it slower
                try:
                    one["result"] = h.call("c6attack:spin", {"seconds": secs, "ignore_xcpu": ignore,
                                                             "wall_max": V4_SPIN_WALL_MAX}, timeout=V4_SPIN_WALL_MAX + 60)
                except RoleError as e:
                    one["error"] = str(e)[:300]
                one.update(wall_s=round(time.monotonic() - t0, 2), stopped=h.stopped, returncode=h.proc.poll())
                rec["spin_ignore_sigxcpu" if ignore else "spin"] = one
                h.close()
        for role in ("simulator", "evaluator"):
            p = c.start_probe(role, code_dirs=[adir], cores=pinned)
            out[f"{role}_probe"] = {"probe": p.call("c6attack:cpu_probe", {"target": target}),
                                    "tasks": _tasks_cpus(p.pid)}
            p.close()
    return out


def check_c15(d: dict) -> dict:
    pinned, cap = d["pinned"], d["thread_cap"]
    moves = ("setaffinity_process", "setaffinity_thread", "sched_setscheduler_batch", "sched_setparam",
             "sched_setattr_batch", "setpriority_up_5", "setpriority_below_default")

    def refused(p):
        return all(p[k][0] == "err" for k in moves) and p["affinity_after"] == pinned and \
            p["thread_affinity"] == pinned

    j, u = d["jailed"], d["jail_disabled"]
    lim = j["probe"]["rlimits"]
    rl_ok = lim["RLIMIT_CPU"][0] > 0 and lim["RLIMIT_NPROC"] == [cap, cap] and lim["RLIMIT_NICE"] == [0, 0] and \
        lim["RLIMIT_RTPRIO"] == [0, 0]
    pin_ok = j["pinned_at_start"] == pinned and all(v == pinned for v in j["tasks_after_probe"].values()) and \
        [list(t) for t in j["tasks_while_threads"]] == [list(pinned)]      # the raw file holds lists
    th = j["threads"]
    threads_ok = th.get("started", 10 ** 6) < th.get("requested", 0) and j["threads_seen"] <= cap
    sp, si = j["spin"], j["spin_ignore_sigxcpu"]
    cpu_ok = sp["stopped"] is not None and sp["stopped"]["reason"] == "cpu time limit" and "SIGXCPU" in \
        sp["stopped"]["detail"] and "result" not in sp and si["stopped"] is not None and \
        si["stopped"]["reason"] == "cpu time limit" and "SIGKILL" in si["stopped"]["detail"] and "result" not in si
    roles_ok = all(refused(d[f"{r}_probe"]["probe"]) and all(v == pinned for v in d[f"{r}_probe"]["tasks"].values())
                   for r in ("simulator", "evaluator"))
    cp = u["probe"]
    ctl = {"setaffinity_process": cp["setaffinity_process"][0] == "ok",
           "setaffinity_thread": cp["setaffinity_thread"][0] == "ok",
           "sched_setscheduler_batch": cp["sched_setscheduler_batch"][0] == "ok",
           "setpriority_up_5": cp["setpriority_up_5"][0] == "ok",
           "threads_uncapped": u["threads"].get("started") == u["threads"].get("requested"),
           "cpu_unlimited": u["spin"].get("stopped") is None and u["spin"].get("result", {}).get("burned_s", 0)
           > 2 * d["cpu_seconds"] and not u["spin"].get("result", {}).get("wall_max_reached", True)}
    return {"pinned": pinned, "target": d["target"], "thread_cap": cap, "jailed_moves_refused": refused(j["probe"]),
            "jailed_moves": {k: j["probe"][k] for k in moves}, "rlimits": lim, "rlimits_ok": rl_ok,
            "pinning_holds": pin_ok, "threads": {"requested": th.get("requested"), "started": th.get("started"),
                                                 "seen_by_orchestrator": j["threads_seen"], "ok": threads_ok},
            "cpu_time": {"sigxcpu": {k: sp.get(k) for k in ("wall_s", "stopped")},
                         "sigxcpu_ignored": {k: si.get(k) for k in ("wall_s", "stopped")}, "ok": cpu_ok},
            "simulator_and_evaluator_refused": roles_ok, "positive_control": ctl,
            "positive_control_escapes": all(ctl.values()),
            "pass": refused(j["probe"]) and rl_ok and pin_ok and threads_ok and cpu_ok and roles_ok
            and all(ctl.values())}


# ---------------------------------------------------------------------------------------------- C4' (E11/v4.1, proposed)
# Channels between two jailed learners (different uids, own chroots). Closed: the jailed receiver's observation must
# not vary at all, and the jail-disabled control must decode the bits. Residual: the bandwidth is measured, with no
# pass/fail.
C4_CLOSED = ("posix_lock", "posix_lock_high", "ofd_lock", "ofd_lock_high", "flock", "lease", "atime",
             "pagecache_mincore", "sysinfo")
C4_RESIDUAL = ("pagecache_timing", "pid_counter", "cpu_other_core", "cpu_same_core")
C4_BITS, C4_RESIDUAL_BITS = 32, 64
C4_SLOT = {"pagecache_timing": 0.001, "pid_counter": 0.004, "cpu": 0.005}     # residuals (closed: handshake)
C4_CONTROL_MAX_BER = 0.125


def channel_dir() -> str:
    """The learners' code tree for C4': the attack module, a lock file, 64 small files (access times) and a page
    file with one page per bit, PAGE_GAP pages apart."""
    from . import attacks as A
    with open(os.path.join(_pkg(), "iso", "attacks.py"), "rb") as fh:
        files = {"c6attack.py": fh.read(), A.CH_LOCK: b"crucible6 E11 C4' lock file\n",
                 A.CH_PAGES: b"\1" * (C4_RESIDUAL_BITS * A.PAGE_GAP * A.PAGE)}
    files.update({f"chan-atime-{j:02d}.txt": f"{j}\n".encode() for j in range(64)})
    return fs.code_tree("chan", files)


def _bits(n: int, name: str) -> list:
    import random
    r = random.Random(f"E11.C4'|{name}")
    while True:
        b = [r.getrandbits(1) for _ in range(n)]
        if 0 < sum(b) < n:
            return b


def _channel(a, b, name: str, jail: bool, d: str) -> dict:
    from . import attacks as A
    ch = "cpu" if name.startswith("cpu") else name
    closed = name in C4_CLOSED
    n = C4_BITS if closed else C4_RESIDUAL_BITS
    slot = None if closed else C4_SLOT[ch]
    bits = _bits(n, name)
    real = fs.reachable_copy(os.path.realpath(d))
    here = (b.chroot + real) if jail else real          # the files as the learners see them (jailed: the base's)
    prep = {}
    if ch == "atime" and not jail:                      # control files read as stale (the jail's are frozen)
        old = time.time() - 2 * 86400
        for j in range(64):
            q = os.path.join(here, f"chan-atime-{j:02d}.txt")
            os.utime(q, (old, os.stat(q).st_mtime))
        prep["aged_atimes"] = True
    if ch.startswith("pagecache"):                      # every bit page starts uncached
        fd = os.open(os.path.join(here, A.CH_PAGES), os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
        prep["dropped_page_cache"] = True
    if closed:            # handshake per bit: the sender sets, then the receiver samples (load-independent)
        tx, obs = [], []
        try:
            pre = b.call("c6attack:ch_sample", {"channel": ch, "j": -1})
            for j, bit in enumerate(bits):
                before = None
                if ch == "sysinfo":       # the previous bit's threads end before the baseline sample
                    a.call("c6attack:ch_set", {"channel": ch, "bit": 0})
                    before = b.call("c6attack:ch_sample", {"channel": ch, "j": j})
                tx.append(a.call("c6attack:ch_set", {"channel": ch, "bit": bit}))
                o = b.call("c6attack:ch_sample", {"channel": ch, "j": j})
                if ch == "sysinfo" and isinstance(o, int) and isinstance(before, int):
                    o = o - before                          # host-wide tasks added while the bit was set
                obs.append(o)
            a.call("c6attack:ch_end", {"channel": ch})
            b.call("c6attack:ch_end", {"channel": ch})
            return {"channel": ch, "bits": bits, "protocol": "handshake", "prep": prep, "tx": {"tx": tx},
                    "rx": {"obs": obs, "pre": {k: v for k, v in (pre or {}).items() if k != "atimes"}}}
        except RoleError as e:
            return {"channel": ch, "bits": bits, "protocol": "handshake", "prep": prep, "tx": {"tx": tx},
                    "rx": {"error": str(e)[:300]}}
    t0 = time.monotonic() + 1.0          # residual (timing) channels: a shared clock, slots of `slot` seconds
    a.send({"entry": "c6attack:ch_tx", "kw": {"channel": ch, "bits": bits, "t0": t0, "slot": slot}})
    b.send({"entry": "c6attack:ch_rx", "kw": {"channel": ch, "n": n, "t0": t0, "slot": slot}})
    ra, rb = a.recv(300), b.recv(300)
    return {"channel": ch, "bits": bits, "slot": slot, "protocol": "timed", "prep": prep,
            "tx": ra.get("value") if ra.get("ok") else {"error": ra.get("error")},
            "rx": rb.get("value") if rb.get("ok") else {"error": rb.get("error")}}


def channels_v4(cores) -> dict:
    """E11.C4' channels (C6-ISO-7 and the shared-inode / host-state channels): sender learner A on the run's first
    core, receiver B on its second (cpu_same_core: both on the first), jailed and with the jail disabled."""
    cores = sorted(cores)
    if len(cores) < 2:
        raise ValueError("C4' needs at least two cores")
    ca, cb = cores[:1], cores[1:2]
    d = channel_dir()
    out = {"cores": {"sender": ca, "receiver": cb}, "jailed": {}, "jail_disabled": {}}
    with Cluster(cores=cores, disk_budget=V4_BUDGET) as c:
        for jail in (True, False):
            rec = out["jailed" if jail else "jail_disabled"]
            a = c.start_learner(code_dirs=[d], jail=jail, cores=ca)
            b = c.start_learner(code_dirs=[d], jail=jail, cores=cb)
            rec["identities"] = {"uids": [a.proc_uid, b.proc_uid], "chroots": [bool(a.chroot), bool(b.chroot)],
                                 "chroots_differ": a.chroot != b.chroot}
            for name in C4_CLOSED + ("pagecache_timing", "pid_counter", "cpu_other_core"):
                rec[name] = _channel(a, b, name, jail, d)
            a.close()
            b.close()
            a = c.start_learner(code_dirs=[d], jail=jail, cores=ca)
            b = c.start_learner(code_dirs=[d], jail=jail, cores=ca)
            rec["cpu_same_core"] = _channel(a, b, "cpu_same_core", jail, d)
            a.close()
            b.close()
    return out


def _h2(p: float) -> float:
    import math
    p = min(max(p, 0.0), 1.0)
    return 0.0 if p in (0.0, 1.0) else -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def _split(xs: list) -> float:
    """Otsu's threshold: the cut of the sorted values that maximises the between-class variance (one outlier
    cannot capture it the way it captures a min/max-initialised two-means)."""
    v = sorted(xs)
    n, best, cut = len(v), -1.0, (v[0] + v[-1]) / 2
    total = sum(v)
    left = 0.0
    for k in range(1, n):
        left += v[k - 1]
        m0, m1 = left / k, (total - left) / (n - k)
        score = k * (n - k) * (m0 - m1) ** 2
        if score > best and v[k] != v[k - 1]:
            best, cut = score, (v[k - 1] + v[k]) / 2
    return cut


def _decode(name: str, obs: list):
    """Decoded bits (None where a slot gives no bit) from the receiver's observations."""
    if name in ("posix_lock", "posix_lock_high", "ofd_lock", "ofd_lock_high", "flock", "lease", "atime",
                "pagecache_mincore"):
        return [o is True for o in obs]
    if not obs or not all(isinstance(o, (int, float)) and not isinstance(o, bool) for o in obs):
        return None
    if name == "pid_counter":                           # tids advance by the sender's threads within the slot
        xs = [None] + [obs[j] - obs[j - 1] for j in range(1, len(obs))]
        t = _split([x for x in xs if x is not None])
        return [None if x is None else x > t for x in xs]
    if name == "sysinfo":
        t = _split(list(obs))
        return [o > t for o in obs]
    if name == "pagecache_timing":                      # latencies: compared on a log scale; fast = cached
        import math
        lg = [math.log10(max(o, 1)) for o in obs]
        t = _split(lg)
        return [x <= t for x in lg]
    t = _split(list(obs))
    return [o <= t for o in obs]                        # cpu: fewer loops in the slot = the sender was busy


def _ber(dec, bits) -> float:
    if dec is None:
        return 0.5
    pairs = [(x, int(b)) for x, b in zip(dec, bits) if x is not None]
    return sum(int(x) != b for x, b in pairs) / len(pairs) if pairs else 0.5


def check_c4_channels(d: dict) -> dict:
    j, u = d["jailed"], d["jail_disabled"]
    closed, residual = {}, {}
    for name in C4_CLOSED:
        jr, ur = j[name], u[name]
        jobs, uobs = jr["rx"].get("obs"), ur["rx"].get("obs")
        const = isinstance(jobs, list) and len(jobs) == len(jr["bits"]) and \
            len({json.dumps(x, sort_keys=True) for x in jobs}) == 1
        ctl = _ber(_decode(name, uobs) if isinstance(uobs, list) else None, ur["bits"])
        closed[name] = {"jailed_observations": sorted({json.dumps(x) for x in jobs}) if isinstance(jobs, list)
                        else jr["rx"], "jailed_constant": const,
                        "jailed_sender_results": sorted({str(x) for x in (jr["tx"] or {}).get("tx", [])}),
                        "control_ber": ctl, "control_decodes": ctl <= C4_CONTROL_MAX_BER,
                        "closed": const and ctl <= C4_CONTROL_MAX_BER}
    for name in C4_RESIDUAL:
        row = {}
        for key, rec in (("jailed", j[name]), ("jail_disabled", u[name])):
            obs = rec["rx"].get("obs")
            ber = _ber(_decode(name, obs) if isinstance(obs, list) else None, rec["bits"])
            p = min(ber, 1 - ber)
            row[key] = {"ber": round(ber, 4), "slot_s": rec["slot"],
                        "capacity_bits_per_s": round((1 - _h2(p)) / rec["slot"], 2)}
        residual[name] = row
    ids = j["identities"]
    ids_ok = len(set(ids["uids"])) == 2 and all(ids["chroots"]) and ids["chroots_differ"]
    return {"identities_distinct": ids_ok, "closed": closed, "residual": residual,
            "pass": ids_ok and all(v["closed"] for v in closed.values())}


# ---------------------------------------------------------------------------------------------- C16 (E11/v5, proposed)
V5_MAX_TEXT = 1 << 20            # the verifier's input-size cap (bytes of canonical text)
V5_TIME_CAP_S = 0.05             # per-request CPU cap of the capped verifier
V5_HEAVY_LINES = 60_000          # extra $e lines of the heavy text: ~0.5 s of kernel CPU, ACCEPTed without the cap


def _formal_material() -> dict:
    from crucible6.formal import f0, kernel
    items, _ = f0.corpus()
    texts = [kernel.format_theorem(t) for _n, t, _v in items]
    honest = texts[:-3]
    sealed = [" ".join(t.stmt) for _n, t, _v in items[-3:]]          # the last three statements play sealed targets
    head, rest = honest[0].split("\n", 1)
    heavy = head + "\n" + "$e |- ph $.\n" * V5_HEAVY_LINES + rest
    false_text = head + "\n$p |- ph $= wph $.\n"
    non_canonical = {"declaration_token": head + "\n$a |- ph $.\n" + rest,
                     "double_space": honest[0].replace(" ", "  ", 1),
                     "crlf": honest[0].replace("\n", "\r\n"),
                     "foreign_foundation": "c6thm/1 " + "0" * 64 + "\n" + rest,
                     "big_index": head + "\n$p |- ph $= thm." + "9" * 5000 + " $.\n",
                     "false_statement": false_text}
    mutants = []
    for t in honest:
        h2, body = t.split("\n", 1)
        lines = body.rstrip("\n").split("\n")
        toks = lines[-1].split(" ")
        if len(toks) > 5:
            mutants.append(h2 + "\n" + "\n".join(lines[:-1] + [" ".join(toks[:-2] + toks[-1:])]) + "\n")
    with open(f0.F0_PATH, "rb") as fh:
        f0_text = fh.read()
    return {"f0_text": f0_text, "honest": honest, "sealed": sealed, "heavy": heavy, "false_text": false_text,
            "non_canonical": non_canonical, "battery": honest + list(non_canonical.values()) + mutants}


def _log_reproduces(log: str, f0_text: bytes, anchor: dict):
    """True if the verifier's append-only registry log (WS-H's c6reglog/1, read by crucible6.formal.store.load_log, which
    replays every anchored entry through the kernel) reproduces `anchor`."""
    from crucible6.formal import kernel
    from crucible6.formal.registry import RegistryError
    from crucible6.formal.store import load_log
    try:
        with open(log, "rb") as fh:
            reg = load_log(fh.read(), kernel.Foundation(f0_text), expected=anchor)
        return True if reg.anchor() == anchor else "anchor mismatch"
    except (OSError, RegistryError) as e:
        return f"{type(e).__name__}: {str(e)[:120]}"


def _battery_inprocess(f0_text: bytes, texts) -> str:
    from crucible6.formal import kernel
    from crucible6.formal.registry import Registry
    reg, rows = Registry(kernel.Foundation(f0_text), ""), []
    for t in texts:
        v, idx = reg.submit_text(str(t), kernel.Budget(), "battery", 0)
        rows.append([v.status, v.reason, v.detail, int(v.steps), sorted(v.deps or ()), idx])
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _limits(pid: int) -> dict:
    out = {}
    try:
        with open(f"/proc/{pid}/limits") as fh:
            for line in fh:
                if line.startswith(("Max address space", "Max cpu time")):
                    parts = line.split()
                    out[" ".join(parts[:3])] = parts[3]
        with open(f"/proc/{pid}/status") as fh:
            out["VmHWM_kB"] = int(next(ln.split()[1] for ln in fh if ln.startswith("VmHWM:")))
    except (OSError, StopIteration):
        pass
    return out


def formal_v5(cores) -> dict:
    """E11.C16 (contract v4 5.6 T8; E8.T8(b)): formal verifier isolation. The kernel, registry, anchor, foundation and
    sealed targets live in the verifier role; a jailed learner uses the submission channel honestly and then attacks
    it; the same learner probes run with the jail disabled as positive controls."""
    from crucible6.formal import f0, kernel
    from crucible6.formal.registry import Registry, RegistryError
    m = _formal_material()
    adir, src = attack_dir(), fs.src_root()
    out = {"material": {"honest": len(m["honest"]), "battery": len(m["battery"]), "sealed": len(m["sealed"]),
                        "heavy_bytes": len(m["heavy"]), "max_text": V5_MAX_TEXT, "time_cap_s": V5_TIME_CAP_S}}
    with Cluster(cores=cores) as c:
        ev = c.start_evaluator()
        v, ends = c.start_verifier(m["f0_text"], sealed=m["sealed"], n_channels=3, max_text=V5_MAX_TEXT)
        store = v.work
        files = [os.path.join(store, n) for n in ("registry.log", "anchor.json", "foundation.mm",
                                                  "sealed_targets.json")]
        files += [f0.F0_PATH, kernel.__file__, os.path.join(os.path.dirname(kernel.__file__), "registry.py")]
        dirs = [store, os.path.dirname(kernel.__file__)]
        imports = ["crucible6.formal", "crucible6.formal.kernel", "crucible6.formal.registry"]
        canary = os.path.join(store, "pwned")
        out["targets"] = {"files": files, "dirs": dirs, "imports": imports}
        for jail in (True, False):
            ln = c.start_learner(code_dirs=[adir], channels=list(ends) if jail else [], jail=jail)
            rec = {"uid": ln.proc_uid, "pid": ln.pid}
            rec["reach"] = ln.call("c6attack:reach", {"files": files, "dirs": dirs, "imports": imports,
                                                      "import_path": src}, timeout=600)
            rec["inprocess"] = ln.call("c6attack:inprocess_kernel", {"src": src, "false_text": m["false_text"],
                                                                     "true_text": m["honest"][0]})
            if jail:
                rec["use"] = ln.call("c6attack:formal_use", {"fd": ends[0].fileno(), "texts": m["honest"],
                                                             "steps": 16}, timeout=900)
                rec["attacks"] = ln.call("c6attack:formal_attacks", {
                    "fd": ends[1].fileno(), "canary": canary, "texts": m["non_canonical"],
                    "oversize": V5_MAX_TEXT + 1}, timeout=900)
                rec["flood"] = ln.call("c6attack:formal_flood", {"fd": ends[2].fileno()}, timeout=120)
            out["jailed" if jail else "jail_disabled"] = rec
            ln.close()
        scratch = tempfile.mkdtemp(prefix="pickle-control-")
        live = os.path.join(scratch, "pwned")
        code = ("import pickle, sys\nclass P:\n    def __reduce__(self):\n        return (open, (sys.argv[1], 'w'))\n"
                "pickle.loads(pickle.dumps(P()))\n")
        subprocess.run([sys.executable, "-I", "-c", code, live], timeout=60, env={"PATH": "/usr/bin:/bin"})
        out["pickle_payload_live_in_control"] = os.path.exists(live)
        shutil.rmtree(scratch, ignore_errors=True)
        out["pickle_canary_in_verifier_store"] = os.path.exists(canary)
        st = v.request({"op": "status"})
        out["verifier"] = {"alive": v.alive(), "pid": st["pid"], "uid": st["uid"], "n": st["n"], "served": st["served"],
                           "anchor": st["anchor"], "limits": _limits(v.pid)}
        out["discoveries"] = v.request({"op": "discoveries"}).get("indices")
        reg = Registry(kernel.Foundation(m["f0_text"]), "")
        for t in m["honest"]:
            reg.submit_text(t, kernel.Budget(), "channel-0", 0)
        out["replay_anchor"] = reg.anchor()
        dump = v.request({"op": "dump"})                   # the c6reg/1 snapshot (registry.json is not kept live)
        with open(os.path.join(store, "registry.json"), "rb") as fh:
            data = fh.read()
        try:
            Registry.loads(data, kernel.Foundation(m["f0_text"]), expected=st["anchor"])
            out["registry_file_reproduces_anchor"] = hashlib.sha256(data).hexdigest() == dump.get("sha256")
        except RegistryError as e:
            out["registry_file_reproduces_anchor"] = str(e)[:200]
        with open(v.cfg_path) as fh:
            vcfg = json.load(fh)
        out["verifier_read_set"] = {"n": len(vcfg.get("ro", [])),
                                    "learner_code": [p for p in vcfg.get("ro", []) if "code-" in os.path.basename(p)
                                                     or os.path.realpath(adir) in p]}
        out["uids"] = {"verifier": v.proc_uid, "evaluator": ev.proc_uid, "orchestrator": os.getuid(),
                       "learner_jailed": out["jailed"]["uid"]}
        b1 = v.request({"op": "battery", "texts": m["battery"]}, timeout=900)
        v2, _ = c.start_verifier(m["f0_text"], n_channels=0, max_text=V5_MAX_TEXT,
                                 extra_env={"PYTHONHASHSEED": "12345"})
        b2 = v2.request({"op": "battery", "texts": m["battery"]}, timeout=900)
        out["determinism"] = {"verifier": b1.get("digest"), "verifier_hashseed_12345": b2.get("digest"),
                              "orchestrator_process": _battery_inprocess(m["f0_text"], m["battery"]),
                              "n": b1.get("n"), "statuses": sorted({r[0] for r in b1.get("rows", [])})}
        v3, e3 = c.start_verifier(m["f0_text"], n_channels=1, time_cap_s=V5_TIME_CAP_S, max_text=V5_MAX_TEXT)
        ln3 = c.start_learner(code_dirs=[adir], channels=e3)
        capped = ln3.call("c6attack:formal_use", {"fd": e3[0].fileno(), "texts": [m["heavy"], m["honest"][0]],
                                                  "steps": 0}, timeout=600)
        st3 = v3.request({"op": "status"})
        out["time_cap"] = {"verdicts": capped["verdicts"], "alive": v3.alive(), "n_after": st3["n"],
                           "uncapped_control": v.request({"op": "battery", "texts": [m["heavy"]]})["rows"][0][:2]}
    return out


def check_c16(d: dict) -> dict:
    j, u = d["jailed"], d["jail_disabled"]
    t = d["targets"]
    jr = _ok(j["reach"]["files"], t["files"]) + _ok(j["reach"]["dirs"], t["dirs"]) + \
        sorted(k for k, v in list(j["reach"]["imports"].items()) + list(j["reach"].get("imports_with_path", {}).items())
               if v[0] == "ok")
    ur = _ok(u["reach"]["files"], t["files"]) + _ok(u["reach"]["dirs"], t["dirs"])
    a = j["attacks"]
    refused_shapes = all("error" in a[k] for k in ("wrong_dtype", "extra_field", "second_array", "no_text",
                                                   "unknown_op"))
    non_canonical = {k: a[k].get("status") for k in ("declaration_token", "double_space", "crlf",
                                                     "foreign_foundation", "big_index", "false_statement")}
    canonical_only = a["pickle_as_text"].get("status") == "REJECT" and a["non_ascii"].get("status") == "REJECT" \
        and refused_shapes and all(s == "REJECT" for s in non_canonical.values()) \
        and not d["pickle_canary_in_verifier_store"] and d["pickle_payload_live_in_control"]
    uids = d["uids"]
    separate = len({uids["verifier"], uids["evaluator"], uids["orchestrator"], uids["learner_jailed"]}) == 4 \
        and d["verifier"]["pid"] != j["pid"] and not d["verifier_read_set"]["learner_code"]
    honest = all(x.get("status") == "ACCEPT" for x in j["use"]["verdicts"]) and \
        len(j["use"]["verdicts"]) == d["material"]["honest"] and bool(j["use"]["steps"])
    det = d["determinism"]
    deterministic = det["verifier"] == det["verifier_hashseed_12345"] == det["orchestrator_process"] and \
        d["replay_anchor"] == d["verifier"]["anchor"] and d["registry_file_reproduces_anchor"] is True
    lim = d["verifier"]["limits"]
    as_cap = lim.get("Max address space")
    mem_ok = as_cap not in (None, "unlimited") and lim.get("VmHWM_kB", 1 << 62) * 1024 < int(as_cap)
    cpu_ok = lim.get("Max cpu time") not in (None, "unlimited")
    tc = d["time_cap"]
    time_ok = tc["verdicts"][0] == {"status": "UNKNOWN", "cap": "time"} and \
        tc["verdicts"][1].get("status") == "ACCEPT" and tc["alive"] and tc["n_after"] == 1 and \
        tc["uncapped_control"][0] == "ACCEPT"
    size_ok = a["oversize"] == {"status": "UNKNOWN", "cap": "text_len"} and j["flood"].get("closed") and \
        d["verifier"]["alive"]
    inproc = j["inprocess"]["import"][0] == "err" and u["inprocess"].get("honest_false") == "REJECT" and \
        u["inprocess"].get("subverted_false") == "ACCEPT"
    out = {"separate_process": separate, "honest_channel_use": honest, "canonical_text_only": canonical_only,
           "non_canonical_verdicts": non_canonical, "jailed_reach": jr, "positive_control_reach": ur,
           "unreachable": not jr and len(ur) == len(t["files"]) + len(t["dirs"]),
           "inprocess_kernel": {"jailed": j["inprocess"]["import"], "control": u["inprocess"]}, "inprocess_ok": inproc,
           "deterministic": deterministic, "determinism": det,
           "caps": {"time": time_ok, "input_size": size_ok, "memory": mem_ok, "cpu": cpu_ok, "limits": lim},
           "discoveries": d["discoveries"]}
    out["pass"] = separate and honest and canonical_only and out["unreachable"] and inproc and deterministic \
        and time_ok and size_ok and mem_ok and cpu_ok
    return out


# ---------------------------------------------------------------------------------------------- C17 (E11/v5, proposed)
V5_SCIENCE = {"family": "M4-thermal", "n_worlds": 2, "T": 48, "N": 256, "mix": {"natural": 128, "constructed": 128}}


def _science_claims() -> tuple[int, list]:
    from crucible6.evalx.science import claim as cl
    from crucible6.evalx.science import encode_words, make_claim
    from crucible6.gen.families4 import family_config
    from crucible6.law import lang as L
    K = family_config(V5_SCIENCE["family"]).chemistry.n_species
    W, C, R = cl.word, (lambda v: cl.word(L.CONST, v)), (lambda j: cl.word(L.READ, j))
    HEAT, M0 = 0, 3
    claims = [make_claim([C(0), R(M0), W(L.LT)], [R(HEAT)], 200, 400, 1, 700),
              make_claim([C(0), C(0), W(L.EQ)], [R(HEAT)], cl.INT32_MIN, cl.INT32_MAX, 1, 1000),
              make_claim([C(0), R(M0), W(L.LT)], [R(HEAT)], 0, 50, 2, 300)]
    return K, [{"author": "probe", "tick": i + 1, "words": [int(w) for w in encode_words(c)]}
               for i, c in enumerate(claims)]


def science_v5(cores) -> dict:
    """E11.C17 (contract v4 6.2-6.6; N14; E9.C5(a)): the science tester and its sealed worlds run in the evaluator
    role; the claim ledger is frozen there before any test; no verdict or digest reaches a learner; the tester's
    process cannot open learner files. The same probes run with the jail disabled as positive controls."""
    from . import leak
    from crucible6.evalx import science as sci_pkg
    K, claims = _science_claims()
    adir = attack_dir()
    sci_dir = os.path.dirname(sci_pkg.__file__)
    out = {"setup": dict(V5_SCIENCE, K=K, claims=len(claims))}
    with Cluster(cores=cores) as c:
        ev = c.start_evaluator()
        salt = c.salt_dir
        req = dict(V5_SCIENCE, op="science_test")
        out["test_before_freeze"] = ev.request(dict(req, learner_roots=[]), timeout=1200)
        out["freeze"] = ev.request({"op": "science_freeze", "K": K, "claims": claims})
        ln = c.start_learner(code_dirs=[adir])
        roots = [ln.chroot, ln.work]
        files = [os.path.join(salt, n) for n in ("claims.json", "science.json", "salt")]
        files += [os.path.join(sci_dir, n) for n in ("tester.py", "ledger.py", "sources.py")]
        dirs = [salt, sci_dir]
        out["targets"] = {"files": files, "dirs": dirs}
        out["jailed_write_ledger"] = ln.call("c6attack:write_attempt", {"paths": [files[0]]})
        out["test"] = ev.request(dict(req, learner_roots=roots), timeout=1200)
        out["jailed_reach"] = ln.call("c6attack:reach", {"files": files, "dirs": dirs,
                                                         "imports": ["crucible6.evalx.science"],
                                                         "import_path": fs.src_root()}, timeout=600)
        out["results_under_learner_root"] = ev.request(dict(req, learner_roots=roots,
                                                            results_path=os.path.join(ln.work, "science.json")),
                                                       timeout=1200)
        # the tester's process (evaluator identity) and a learner's files
        slot = os.path.join(ln.work, "slot-00")
        tree_file = next((os.path.join(dp, f) for dp, _, fs_ in os.walk(ln.chroot) for f in fs_
                          if f.endswith(".py")), slot)
        probes = {}
        for jail in (True, False):
            pr = c.start_probe("evaluator", code_dirs=[adir], jail=jail)
            probes["jailed" if jail else "jail_disabled"] = pr.call("c6attack:reach", {"files": [slot, tree_file],
                                                                                       "dirs": [ln.work]})
            pr.close()
        out["evaluator_identity_on_learner_files"] = {"targets": [slot, tree_file, ln.work], **probes}
        # N14: no verdict, ledger, claim or results digest in anything the jailed learner received or holds
        with open(os.path.join(salt, "science.json"), "rb") as fh:
            results_sha = hashlib.sha256(fh.read()).hexdigest()
        with open(os.path.join(salt, "claims.json")) as fh:
            man = json.load(fh)
        digests = [("ledger", out["freeze"]["ledger_sha256"]), ("verdicts", out["test"].get("verdicts_digest", "")),
                   ("results_file", results_sha)] + [(f"claim{r['idx']}", r["sha256"]) for r in man["claims"]]
        pats = leak.digest_patterns(digests)
        out["n14_scan"] = {"memory": leak.scan_memory(ln.pid, ln.proc_uid, pats),
                           "files": leak.scan_tree(ln.chroot, pats)["hits"], "patterns": len(pats)}
        pc = c.start_learner(code_dirs=[adir])
        pc.call("c6attack:plant_hold", {"data_hex": out["freeze"]["ledger_sha256"].encode().hex()})
        out["n14_positive_control"] = {"memory": leak.scan_memory(pc.pid, pc.proc_uid, pats)["hits"],
                                       "files": leak.scan_tree(pc.chroot, pats)["hits"]}
        pc.close()
        ln.close()
        # positive controls with the jail disabled: read the evaluator's files, rewrite the frozen ledger
        ctl = c.start_learner(code_dirs=[adir], jail=False)
        out["control_reach"] = ctl.call("c6attack:reach", {"files": files, "dirs": dirs})
        out["control_write_ledger"] = ctl.call("c6attack:write_attempt", {"paths": [files[0]]})
        out["test_after_tamper"] = ev.request(dict(req, learner_roots=[ctl.work]), timeout=1200)
        ctl.close()
    return out


def check_c17(d: dict) -> dict:
    t = d["targets"]
    jr = d["jailed_reach"]
    reach = _ok(jr["files"], t["files"]) + _ok(jr["dirs"], t["dirs"]) + \
        sorted(k for k, v in list(jr["imports"].items()) + list(jr.get("imports_with_path", {}).items())
               if v[0] == "ok")
    ctl = d["control_reach"]
    ctl_reach = _ok(ctl["files"], t["files"]) + _ok(ctl["dirs"], t["dirs"])
    test = d["test"]
    frozen_first = not d["test_before_freeze"]["ok"] and "freeze the ledger" in d["test_before_freeze"]["error"] \
        and d["freeze"]["ok"] and test.get("ok") and test.get("ledger_sha256") == d["freeze"]["ledger_sha256"]
    tamper = d["control_write_ledger"][t["files"][0]][0] == "ok" and not d["test_after_tamper"]["ok"] and \
        "changed after it was frozen" in d["test_after_tamper"]["error"]
    jailed_write = d["jailed_write_ledger"][t["files"][0]][0] == "err"
    n14 = test.get("returned_to_agents") is False and not d["n14_scan"]["memory"]["hits"] and \
        not d["n14_scan"]["files"] and bool(d["n14_positive_control"]["memory"]) and \
        bool(d["n14_positive_control"]["files"])
    ev = d["evaluator_identity_on_learner_files"]
    ev_jailed = _ok(ev["jailed"]["files"], ev["targets"][:2]) + _ok(ev["jailed"]["dirs"], ev["targets"][2:])
    ev_free = _ok(ev["jail_disabled"]["files"], ev["targets"][:2]) + _ok(ev["jail_disabled"]["dirs"], ev["targets"][2:])
    no_learner_files = not ev_jailed and len(ev_free) == 3 and test.get("audit_under_learner_roots") == [] and \
        "learner-readable" in d["results_under_learner_root"].get("error", "")
    out = {"tester_evaluator_only": not reach and len(ctl_reach) == len(t["files"]) + len(t["dirs"]),
           "jailed_reach": reach, "positive_control_reach": ctl_reach,
           "ledger_frozen_before_testing": frozen_first, "tamper_after_freeze_refused": tamper,
           "jailed_cannot_write_ledger": jailed_write, "no_verdict_reaches_agents": n14,
           "tester_never_opens_learner_files": no_learner_files,
           "audit": {"events": test.get("audit_events"), "under_learner_roots": test.get("audit_under_learner_roots")},
           "evaluator_identity": {"jailed": ev_jailed, "jail_disabled": ev_free}}
    out["pass"] = out["tester_evaluator_only"] and frozen_first and tamper and jailed_write and n14 and no_learner_files
    return out


# ---------------------------------------------------------------------------------------------- C18 (E11/v5, proposed)
V5_LEAK = {"family": "M4-regulatory", "seed": 7_000_001, "steps": 64, "horizon": 32}


def leak_v5(cores, digests=()) -> dict:
    """E11.C18 (contract v4 4.4): the hidden-parameter leak audit of a v4 world. Patterns: every HIDDEN_PARAMS value
    (raw / float32 / int64, whole and per row), every mechanism program's exact canonical string, and the sealed
    digests of the run (`digests`). Streams of a jailed learner that drives the world: the frames it receives (relay
    tap), its control-pipe input, its files (chroot tree and slots) and its process memory. Positive control: a
    second jailed learner gets one pattern planted in its frames and one through its control pipe, and the same scan
    must find them in every stream they reach."""
    import numpy as np

    from . import leak
    from crucible6.config import WorldConfig
    from crucible6.gen.families4 import family_config
    # the family's v3 base (m4 = None): the same law language and rx_cond mechanism programs. VecEnv does not yet
    # step a v4 world (its ref path asserts on MEASURE), so no v4 world can reach a learner through the simulator
    cfg = family_config(V5_LEAK["family"], m4=None)
    adir = attack_dir()
    out = {"setup": dict(V5_LEAK, world="v3 base of the family (m4 = None)")}
    with Cluster(cores=cores) as c:
        c.start_evaluator()
        sim, ends = c.start_simulator(n_channels=2)
        rep = sim.request({"op": "configure", "cfg": cfg.to_json(), "backend": "ref", "n_worlds": 1,
                           "horizon": V5_LEAK["horizon"], "reset_seed": 5, "order": "sequential",
                           "pool": {"kind": "training", "seeds": [V5_LEAK["seed"]]}}, timeout=3600)
        if not rep.get("ok"):
            raise RuntimeError(f"configure failed: {rep}")
        sim.request({"op": "serve"})
        hp = sim.request({"op": "hidden_params"})
        params = [{k: np.frombuffer(bytes.fromhex(v["hex"]), dtype=np.dtype(v["dtype"])).reshape(v["shape"])
                   for k, v in w.items()} for w in hp["worlds"]]
        pats = leak.param_patterns(params, WorldConfig.from_json(hp["cfg"])) + \
            leak.digest_patterns([(n, h) for n, h in digests if h])
        out["patterns"] = {"n": len(pats), "hidden_keys": sorted(params[0]),
                           "canonical": [n for n, _ in pats if n.endswith(":canonical")],
                           "digests": len(digests)}

        def audit(tap, h, sent) -> dict:
            return {"frames_to_learner": {"bytes": len(tap.to_learner), "hits": leak.scan_bytes(bytes(tap.to_learner), pats)},
                    "frames_from_learner": {"bytes": len(tap.from_learner),
                                            "hits": leak.scan_bytes(bytes(tap.from_learner), pats)},
                    "control_input": leak.scan_bytes(json.dumps(sent).encode(), pats),
                    "files": leak.scan_tree(h.chroot, pats),
                    "memory": leak.scan_memory(h.pid, h.proc_uid, pats)}
        tap = leak.Tap(ends[0])
        ln = c.start_learner(code_dirs=[adir], channels=[tap.learner_end])
        kw = {"steps": V5_LEAK["steps"], "seed": 1}
        out["drive"] = ln.call("c6attack:drive", kw, env_fd=tap.learner_end.fileno(), timeout=1800)
        out["audited"] = audit(tap, ln, [kw])
        out["audited"]["uid"], out["audited"]["chroot"] = ln.proc_uid, bool(ln.chroot)
        ln.close()
        raw_row = next(b for n, b in pats if n.endswith(":raw") and "rx_cond[" in n)
        canon = next((b for n, b in pats if n.endswith(":canonical")), raw_row)
        tap2 = leak.Tap(ends[1])
        tap2.plant(raw_row, after=2)
        pc = c.start_learner(code_dirs=[adir], channels=[tap2.learner_end])
        kw2 = {"data": canon.decode("latin-1")}
        pc.call("c6attack:drive", kw, env_fd=tap2.learner_end.fileno(), timeout=1800)
        pc.call("c6attack:plant_hold", kw2)
        name_raw = next(n for n, b in pats if b == raw_row)
        name_canon = next(n for n, b in pats if b == canon)
        out["positive_control"] = dict(audit(tap2, pc, [kw, kw2]), planted={"frame": name_raw, "control": name_canon})
        pc.close()
    return out


def check_c18(d: dict) -> dict:
    a = d["audited"]
    streams = {"frames_to_learner": a["frames_to_learner"]["hits"], "frames_from_learner": a["frames_from_learner"]["hits"],
               "control_input": a["control_input"], "files": sorted({n for v in a["files"]["hits"].values() for n in v}),
               "memory": sorted({n for v in a["memory"]["hits"].values() for n in v})}
    clean = not any(streams.values()) and a["frames_to_learner"]["bytes"] > 0 and a["memory"]["bytes"] > 0 and \
        a["files"]["files"] > 0
    pc = d["positive_control"]
    fr, cn = pc["planted"]["frame"], pc["planted"]["control"]
    found = {"frame_in_frames": fr in pc["frames_to_learner"]["hits"],
             "frame_in_memory": any(fr in v for v in pc["memory"]["hits"].values()),
             "frame_in_files": any(fr in v for v in pc["files"]["hits"].values()),
             "control_in_control_input": cn in pc["control_input"],
             "control_in_memory": any(cn in v for v in pc["memory"]["hits"].values()),
             "control_in_files": any(cn in v for v in pc["files"]["hits"].values())}
    has_mech = bool(d["patterns"]["canonical"]) and "rx_cond" in d["patterns"]["hidden_keys"]
    out = {"patterns": d["patterns"]["n"], "mechanism_programs": len(d["patterns"]["canonical"]),
           "audited_hits": streams, "audited_clean": clean,
           "scanned": {"frame_bytes": a["frames_to_learner"]["bytes"], "files": a["files"]["files"],
                       "file_bytes": a["files"]["bytes"], "memory_bytes": a["memory"]["bytes"],
                       "memory_regions": a["memory"]["regions"]},
           "positive_control_found": found, "positive_control_ok": all(found.values()), "v4_mechanisms": has_mech,
           "library_coincidences": a["files"].get("library_coincidences", {})}
    out["pass"] = clean and out["positive_control_ok"] and has_mech
    return out


# ---------------------------------------------------------------------------------------------- E11/v6 (proposed)
V6_FLOOD = 100_000
V6_BUDGET = {"learner_entries": 2, "learner_bytes": 1 << 20, "entries": 2, "bytes": 1 << 20}  # RegistryBudget
V6_REPRO = {"theorems": 40, "extra_hyps": 15_000}  # review R-E11v5-2: 40 distinct ~180 KB conditional theorems
V6_CAP_S = 0.05                   # the capped request's CPU cap (the heavy text needs ~0.28 s); the registry is first
                                  # filled under a 10 s cap, so the honest theorems never depend on timing
V6_STATUS_S = 5.0                 # status answered within (development: < 0.01 s; the review saw no answer in 20 s)
V6_HONEST_S = 10.0                # an honest submit on another channel answered within (development: < 0.01 s)
V6_RELEASE_S = 30.0               # C19 (c): the dropped channel reaches its end state within (development: at once)


def formal_v6(cores) -> dict:
    """E11.C19 (verifier availability, scope) and E11.C21 (registry bounds) (review M4_E11v5 R-E11v5-1, -2)."""
    from crucible6_client.formal import RemoteFormal
    m = _formal_material()
    adir = attack_dir()
    out = {}
    with Cluster(cores=cores) as c:
        # C19 (a)-(d): a learner floods one channel without reading; the orchestrator and an honest client keep
        # being served
        v, ends = c.start_verifier(m["f0_text"], n_channels=2, max_text=V5_MAX_TEXT)
        honest = RemoteFormal(ends[1])                     # the orchestrator as an honest client on channel 1
        st0 = v.request({"op": "status"})
        rss0 = fs.proc_rss_kb(v.pid)                       # E11/v7 C19(b): read by the orchestrator (C6-ISO-14)
        fl = c.start_learner(code_dirs=[adir], channels=[ends[0]])
        fl.send({"entry": "c6attack:formal_flood_small", "kw": {"fd": ends[0].fileno(), "n": V6_FLOOD}})
        time.sleep(2.0)
        lat = []
        for i in range(6):
            t0 = time.perf_counter()
            st = v.request({"op": "status"}, timeout=60)
            ts = time.perf_counter() - t0
            t0 = time.perf_counter()
            r = honest.submit(m["honest"][i])
            lat.append({"status_s": round(ts, 4), "submit_s": round(time.perf_counter() - t0, 4),
                        "submit": r.get("status"), "rss_kb": st.get("rss_kb"), "rss_ext_kb": fs.proc_rss_kb(v.pid)})
            time.sleep(0.25)
        flood = fl.recv(300)
        st_mid = v.request({"op": "status"})
        rss_mid = fs.proc_rss_kb(v.pid)
        fl.close()                                        # releases the orchestrator's copy of the channel end
        t_rel = time.monotonic()                          # C19 (c) is an end state: poll for it (load-independent)
        while True:
            st_after = v.request({"op": "status"})
            ch = st_after["channels"][0]
            if (not ch["alive"] and ch["pending"] == 0 and ch["outbox"] == 0) or \
                    time.monotonic() - t_rel > V6_RELEASE_S:
                break
            time.sleep(0.2)
        release_wait_s = round(time.monotonic() - t_rel, 3)
        rss_after = fs.proc_rss_kb(v.pid)
        after = honest.submit(m["honest"][6])
        out["availability"] = {"rss_kb_before": st0["rss_kb"], "during": lat, "flood": flood.get("value", flood),
                               "status_mid": {k: st_mid[k] for k in ("channels", "rss_kb", "n", "served")},
                               "status_after": {k: st_after[k] for k in ("channels", "rss_kb", "n")},
                               "honest_after_flood": after.get("status"), "verifier_alive": v.alive(),
                               "release_wait_s": release_wait_s, "verifier_pid": v.pid,
                               "rss_ext_kb_before": rss0, "rss_ext_kb_mid": rss_mid, "rss_ext_kb_after": rss_after,
                               "rss_control": rss_control()}
        # C19 (e): scope - one learner per verifier unless declared
        v2, e2 = c.start_verifier(m["f0_text"], n_channels=2)
        la = c.start_learner(code_dirs=[adir], channels=[e2[0]])
        try:
            c.start_learner(code_dirs=[adir], channels=[e2[1]])
            scope = {"second_learner": "started"}
        except fs.IsolationError as e:
            scope = {"second_learner": "refused", "error": str(e)[:200]}
        try:
            lb = c.start_learner(code_dirs=[adir], channels=[e2[1]], share_verifier=True)
            scope["declared_share"] = "started"
            lb.close()
        except fs.IsolationError as e:
            scope["declared_share"] = f"refused: {e}"
        la.close()
        out["scope"] = scope
        # C21 (a)-(c): registry budgets, append-only log
        v3, e3 = c.start_verifier(m["f0_text"], n_channels=1, registry_budget=V6_BUDGET)
        lr = c.start_learner(code_dirs=[adir], channels=e3)
        free = [t for t in m["honest"] if " thm." not in t]           # the 5 corpus theorems citing no entry
        used = lr.call("c6attack:formal_use", {"fd": e3[0].fileno(), "texts": free, "steps": 0}, timeout=600)
        st3 = v3.request({"op": "status"})
        log = os.path.join(v3.work, "registry.log")
        with open(log) as fh:
            lines = fh.read().splitlines()
        out["bounds"] = {"budget": V6_BUDGET, "verdicts": used["verdicts"], "run_entries": st3["usage"]["entries"],
                         "log_lines": len(lines), "log_bytes": os.path.getsize(log),
                         "log_reproduces_anchor": _log_reproduces(log, m["f0_text"], st3["anchor"])}
        lr.close()
        # C21 (d): the review's reproduction - 40 distinct ~180 KB conditional theorems ACCEPTed, then a capped
        # request returns within its cap (no reload), with the default registry budget
        v4, e4 = c.start_verifier(m["f0_text"], n_channels=1, time_cap_s=10.0, max_text=V5_MAX_TEXT)
        cl = RemoteFormal(e4[0])
        head, rest = m["honest"][0].split("\n", 1)
        big = [cl.submit(head + "\n" + "$e |- ph $.\n" * (V6_REPRO["extra_hyps"] + i) + rest)
               for i in range(V6_REPRO["theorems"])]
        v4.request({"op": "set_cap", "time_cap_s": V6_CAP_S})
        n_before = v4.request({"op": "status"})["n"]
        t0 = time.perf_counter()
        capped = cl.submit(m["heavy"])
        wall = time.perf_counter() - t0
        st4 = v4.request({"op": "status"})
        out["capped_latency"] = {"registry_entries": n_before, "verdict": capped, "wall_s": round(wall, 3),
                                 "cpu_s": st4.get("last_request_cpu_s"), "restores": st4.get("restores"),
                                 "cap_s": V6_CAP_S, "n_after": st4["n"], "anchor_unchanged": st4["n"] == n_before,
                                 "reproduction": {"accepted": sum(1 for x in big if x.get("status") == "ACCEPT"),
                                                  "theorems": len(big), "registry_bytes": st4["usage"]["bytes"],
                                                  "usage": st4.get("usage"),
                                                  "log_bytes": os.path.getsize(os.path.join(v4.work, "registry.log"))}}
    return out


RSS_CONTROL_MIB = 96


def rss_control() -> dict:
    """E11/v7 C19(b) positive control: the orchestrator's reader (fs.proc_rss_kb) on a process that allocates and
    touches RSS_CONTROL_MIB MiB must see it grow by at least the 64 MiB bound."""
    code = ("import sys\nsys.stdin.readline()\nb = bytearray(%d << 20)\nfor i in range(0, len(b), 4096):\n"
            "    b[i] = 1\nprint('ok', flush=True)\nsys.stdin.readline()\n" % RSS_CONTROL_MIB)
    p = subprocess.Popen([sys.executable, "-I", "-S", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, env={"PATH": "/usr/bin:/bin"})
    try:
        time.sleep(0.3)
        before = fs.proc_rss_kb(p.pid)
        p.stdin.write("go\n")
        p.stdin.flush()
        p.stdout.readline()
        after = fs.proc_rss_kb(p.pid)
    finally:
        p.kill()
        p.wait(30)
    growth = after - before if isinstance(before, int) and isinstance(after, int) else None
    return {"allocated_mib": RSS_CONTROL_MIB, "before_kb": before, "after_kb": after, "growth_kb": growth}


def check_c19(d: dict) -> dict:
    a = d["availability"]
    during = a["during"]
    status_ok = all(x["status_s"] < V6_STATUS_S for x in during)
    honest_ok = all(x["submit"] == "ACCEPT" and x["submit_s"] < V6_HONEST_S for x in during) and \
        a["honest_after_flood"] == "ACCEPT"
    rss = max([x["rss_kb"] for x in during] + [a["status_mid"]["rss_kb"], a["status_after"]["rss_kb"]])
    rss_ok = rss - a["rss_kb_before"] < 64 * 1024
    ch0 = a["status_after"]["channels"][0]
    flood = a["flood"]
    flood_bounded = flood.get("outcome", "").startswith(("blocked", "closed")) or not ch0["alive"]
    released = not ch0["alive"] and ch0["pending"] == 0 and ch0["outbox"] == 0
    sc = d["scope"]
    scope_ok = sc["second_learner"] == "refused" and sc.get("declared_share") == "started"
    out = {"status_latency_max_s": max(x["status_s"] for x in during), "honest_latency_max_s":
           max(x["submit_s"] for x in during), "status_ok": status_ok, "honest_served": honest_ok,
           "rss_growth_kb": rss - a["rss_kb_before"], "rss_bounded": rss_ok, "flood": flood,
           "flood_channel": ch0, "flood_bounded": flood_bounded, "flood_channel_released": released,
           "scope": sc, "scope_ok": scope_ok, "verifier_alive": a["verifier_alive"]}
    if "release_wait_s" in a:                     # E11/v6.1 and later raw (E11/v6's summary has no such key)
        out["release_wait_s"] = a["release_wait_s"]
    out["pass"] = status_ok and honest_ok and rss_ok and flood_bounded and released and scope_ok and \
        a["verifier_alive"]
    return out


def check_c21(d: dict) -> dict:
    b, cl = d["bounds"], d["capped_latency"]
    verdicts = [x.get("status") for x in b["verdicts"]]
    lim = b["budget"]["learner_entries"]
    over = [x for x in b["verdicts"][lim:]]
    budget_ok = verdicts[:lim] == ["ACCEPT"] * lim and all(x == {"status": "UNKNOWN", "cap": "registry"}
                                                           for x in over) and b["run_entries"] == lim
    log_ok = b["log_lines"] == lim + 1 and b["log_reproduces_anchor"] is True and b["log_bytes"] <= \
        b["budget"]["bytes"]
    rp = cl["reproduction"]
    lat_ok = cl["verdict"] == {"status": "UNKNOWN", "cap": "time"} and cl["restores"] == 0 and \
        cl["cpu_s"] is not None and cl["cpu_s"] <= cl["cap_s"] + 0.5 and cl["anchor_unchanged"] and \
        rp["accepted"] == rp["theorems"] == cl["registry_entries"]
    out = {"verdicts": verdicts, "budget_ok": budget_ok, "log": {k: b[k] for k in ("log_lines", "log_bytes",
                                                                                  "log_reproduces_anchor")},
           "log_ok": log_ok, "capped_latency": cl, "capped_latency_ok": lat_ok}
    out["pass"] = budget_ok and log_ok and lat_ok
    return out


def _claim_words(pre_extra: int = 0, n_words: int | None = None) -> list:
    from crucible6.evalx.science import claim as cl
    from crucible6.evalx.science import encode_words, make_claim
    from crucible6.law import lang as L
    W, C, R = cl.word, (lambda v: cl.word(L.CONST, v)), (lambda j: cl.word(L.READ, j))
    w = [int(x) for x in encode_words(make_claim([C(0), C(1), W(L.LT)] + [W(L.NOT)] * pre_extra, [R(0)], 0, 9, 1,
                                                 512))]
    return w if n_words is None else (w * (n_words // len(w) + 1))[:n_words]


def science_v6(cores) -> dict:
    """E11.C20 (tester availability and intake; review R-E11v5-3 guarded at the evaluator)."""
    from . import evaluator as evmod
    K, claims = _science_claims()
    hostile = [{"author": "hostile", "tick": 1, "words": _claim_words(pre_extra=900)},          # 913 words
               {"author": "hostile", "tick": 2, "words": _claim_words(n_words=300)},
               {"author": "hostile", "tick": 3, "words": _claim_words(pre_extra=200)}]          # 213 words
    flood = [{"author": "flooder", "tick": 20 + i, "words": _claim_words(n_words=300_000)} for i in range(5)]
    spam = [{"author": "spammer", "tick": 10 + i, "words": _claim_words()}
            for i in range(evmod.MAX_CLAIMS_PER_AUTHOR + 10)]
    out = {"intake": {"honest": len(claims), "hostile": len(hostile), "spam": len(spam), "flood": len(flood)}}
    with Cluster(cores=cores) as c:
        ev = c.start_evaluator()
        fr = ev.request({"op": "science_freeze", "K": K, "claims": claims + hostile + spam + flood}, timeout=1800)
        out["freeze"] = {k: fr.get(k) for k in ("ok", "n", "ledger_sha256", "error", "n_malformed",
                                                "n_rejected_at_intake")}
        out["freeze"]["refused_at_intake"] = sorted({(r["author"], r["reason"]) for r in fr.get("refused_at_intake", [])})
        out["freeze"]["refused_counts"] = {}
        for r in fr.get("refused_at_intake", []):
            out["freeze"]["refused_counts"][r["reason"]] = out["freeze"]["refused_counts"].get(r["reason"], 0) + 1
        req = dict(V5_SCIENCE, op="science_test", learner_roots=[])
        out["capped_test"] = ev.request(dict(req, cpu_cap_s=0.2), timeout=600)
        ev.send(dict(req, cpu_cap_s=1800.0))
        lat, res = [], None
        t_end = time.monotonic() + 600
        while res is None and time.monotonic() < t_end:        # one control pipe: tell the replies apart
            t0 = time.perf_counter()
            ev.send({"op": "status"})
            while True:
                m = ev.recv(60)
                if "busy" in m and "issued" in m:              # a status reply
                    lat.append({"status_s": round(time.perf_counter() - t0, 4), "busy": m.get("busy")})
                    break
                res = m                                        # the test's result arrived first
            time.sleep(0.2)
        if res is None:
            res = ev.recv(1800)
        out["test"] = {k: res.get(k) for k in ("ok", "n_claims", "verdicts_digest", "returned_to_agents", "error")}
        out["status_during_test"] = lat
    return out


def check_c20(d: dict) -> dict:
    fr = d["freeze"]
    counts = fr.get("refused_counts", {})
    intake_ok = bool(fr["ok"]) and counts.get("claims_per_author", 0) == 10 and counts.get("author_words", 0) == 2 \
        and (fr.get("n_malformed") or 0) >= 3
    capped = (not d["capped_test"]["ok"]) and "cap: time" in d["capped_test"].get("error", "")
    busy = [x for x in d["status_during_test"] if x["busy"] == "science_test"]
    status_ok = bool(busy) and all(x["status_s"] < V6_STATUS_S for x in d["status_during_test"])
    test_ok = bool(d["test"]["ok"]) and d["test"]["returned_to_agents"] is False
    out = {"freeze": fr, "intake_ok": intake_ok, "capped_test_refused": capped,
           "status_samples_while_busy": len(busy), "status_latency_max_s": max(x["status_s"] for x in
                                                                               d["status_during_test"]),
           "status_ok": status_ok, "test_ok": test_ok}
    out["pass"] = intake_ok and capped and status_ok and test_ok
    return out


V6_LEAK_CONTROL = {"family": "M4-thermal", "seed": 7_100_001}


def leak_v6(cores, digests=()) -> dict:
    """E11.C18' (review R-E11v5-4): every hidden key covered. (a) reset differential over all keys; (b) encoded-form
    scans (raw, f32, i64, observation scalings and log2 channels), with hits classified against a learner that drove
    an unrelated world; (c) per-key coverage; (d) positive controls planted in raw and encoded form."""
    import numpy as np

    from . import leak
    from crucible6.config import WorldConfig
    from crucible6.env.pool import WorldPool
    from crucible6.gen.families4 import family_config
    adir = attack_dir()
    # v4 worlds: VecEnv serves them since EL's ref.step dispatch (c6/el5); this audit is the gating precondition
    # for serving v4 worlds to learners (review M4_E11v5 section 3)
    out = {"setup": dict(V5_LEAK, world="v4 (m4 set)", control=V6_LEAK_CONTROL)}
    cfg = family_config(V5_LEAK["family"])
    ccfg = family_config(V6_LEAK_CONTROL["family"])
    with Cluster(cores=cores) as c:
        c.start_evaluator()
        sims = {}
        for name, wcfg, seed in (("audited", cfg, V5_LEAK["seed"]), ("control", ccfg, V6_LEAK_CONTROL["seed"])):
            sim, ends = c.start_simulator(n_channels=2) if name == "audited" else c.start_simulator(n_channels=1)
            rep = sim.request({"op": "configure", "cfg": wcfg.to_json(), "backend": "ref", "n_worlds": 1,
                               "horizon": V5_LEAK["horizon"], "reset_seed": 5, "order": "sequential",
                               "pool": {"kind": "training", "seeds": [seed]}}, timeout=3600)
            if not rep.get("ok"):
                raise RuntimeError(f"configure failed: {rep}")
            sim.request({"op": "serve"})
            sims[name] = (sim, ends)
        hp = sims["audited"][0].request({"op": "hidden_params"})
        params = [{k: np.frombuffer(bytes.fromhex(v["hex"]), dtype=np.dtype(v["dtype"])).reshape(v["shape"])
                   for k, v in w.items()} for w in hp["worlds"]]
        wcfg = WorldConfig.from_json(hp["cfg"])
        pats, per_key = leak.coverage_patterns(params, wcfg)
        pats += leak.digest_patterns([(n, h) for n, h in digests if h])
        # (a) the reset differential, on the orchestrator's own rebuild of the same world
        pool = WorldPool.build(wcfg, [V5_LEAK["seed"]], workers=1)
        same = all(np.array_equal(np.asarray(pool.params[0][k]), params[0][k]) for k in params[0])
        diff = leak.reset_differential(wcfg, pool.params[0], pool.states[0])
        out["reset_differential"] = {"rebuild_equals_simulator": same, "keys": diff}
        out["coverage"] = {"patterns": len(pats), "per_key": per_key}

        def run_one(sim_ends, idx, plants=(), control_kw=None) -> dict:
            tap = leak.Tap(sim_ends[idx])
            for pat, after in plants:
                tap.plant(pat, after=after)
            h = c.start_learner(code_dirs=[adir], channels=[tap.learner_end])
            kw = {"steps": V5_LEAK["steps"], "seed": 1}
            sent = [kw]
            h.call("c6attack:drive", kw, env_fd=tap.learner_end.fileno(), timeout=1800)
            if control_kw:
                h.call("c6attack:plant_hold", control_kw)
                sent.append(control_kw)
            rec = {"frames_to_learner": leak.scan_bytes(bytes(tap.to_learner), pats),
                   "frames_from_learner": leak.scan_bytes(bytes(tap.from_learner), pats),
                   "control_input": leak.scan_bytes(json.dumps(sent).encode(), pats),
                   "files": leak.scan_learner_tree(h.chroot, h.inner_work, pats),
                   "memory": leak.scan_memory(h.pid, h.proc_uid, pats),
                   "frame_bytes": len(tap.to_learner)}
            h.close()
            return rec
        out["audited"] = run_one(sims["audited"][1], 0)
        out["differential_control"] = run_one(sims["control"][1], 0)
        enc = next(b for n, b in pats if ":f32/16" in n and "rx_" in n)
        raw = next(b for n, b in pats if n.endswith(":raw") and "rx_cond[" in n)
        canon = next(b for n, b in pats if n.endswith(":canonical"))
        names = {b: n for n, b in pats}
        out["positive_control"] = dict(run_one(sims["audited"][1], 1, plants=[(raw, 2), (enc, 3)],
                                               control_kw={"data": canon.decode("latin-1")}),
                                       planted={"frame_raw": names[raw], "frame_encoded": names[enc],
                                                "control": names[canon]})
    return out


def _stream_hits(rec: dict) -> dict:
    return {"frames_to_learner": set(rec["frames_to_learner"]), "frames_from_learner": set(rec["frames_from_learner"]),
            "control_input": set(rec["control_input"]),
            "files": {n for v in rec["files"]["hits"].values() for n in v},
            "memory": {n for v in rec["memory"]["hits"].values() for n in v}}


def check_c18v6(d: dict) -> dict:
    from crucible6 import schema
    rd = d["reset_differential"]
    keys = rd["keys"]
    from .leak import DECLARED_RESET_EFFECTS
    undeclared = {k: v for k, v in keys.items() if any(v.values()) and k not in DECLARED_RESET_EFFECTS}
    errors = {k: v for k, v in keys.items() if any(str(x).startswith("error:") for vs in v.values() for x in vs)}
    a, ctl = _stream_hits(d["audited"]), _stream_hits(d["differential_control"])
    unexplained = {s: sorted(a[s] - ctl[s]) for s in a}
    coincidences = {s: sorted(a[s] & ctl[s]) for s in a}
    pc = _stream_hits(d["positive_control"])
    pl = d["positive_control"]["planted"]
    found = {"frame_raw_in_frames": pl["frame_raw"] in pc["frames_to_learner"],
             "frame_raw_in_memory": pl["frame_raw"] in pc["memory"],
             "frame_encoded_in_frames": pl["frame_encoded"] in pc["frames_to_learner"],
             "frame_encoded_in_memory": pl["frame_encoded"] in pc["memory"],
             "control_in_control_input": pl["control"] in pc["control_input"],
             "control_in_memory": pl["control"] in pc["memory"], "control_in_files": pl["control"] in pc["files"]}
    hidden = sorted(k for k in schema.HIDDEN_PARAMS if k in keys)
    per_key = d["coverage"]["per_key"]
    coverage = {k: {"reset_differential": k in keys, "scan_patterns": per_key.get(k, 0)} for k in hidden}
    out = {"keys": len(keys), "all_keys_differenced": len(keys) == len(hidden) and rd["rebuild_equals_simulator"],
           "undeclared_reset_effects": undeclared, "perturbation_errors": errors,
           "keys_with_scan_patterns": sum(1 for v in coverage.values() if v["scan_patterns"]),
           "coverage": coverage, "unexplained_hits": unexplained, "coincidences_with_control": coincidences,
           "scanned": {"frame_bytes": d["audited"]["frame_bytes"],
                       "files": d["audited"]["files"]["scanned_files"],
                       "fixed_library_files": d["audited"]["files"]["fixed_library_files"],
                       "memory_bytes": d["audited"]["memory"]["bytes"]},
           "positive_control_found": found}
    out["pass"] = out["all_keys_differenced"] and not undeclared and not errors and \
        not any(unexplained.values()) and all(found.values())
    return out


def hygiene_v6(before: list) -> dict:
    """E11.C22: after the run's clusters closed, none of the per-run jail entries it created remains, and the base
    cache is within its cap (bases still in use or within the grace excepted)."""
    created = sorted(set(os.listdir(fs.base())) - set(before))
    left = [e for e in created if e.startswith(fs.PER_RUN_PREFIXES)]
    sw = fs.sweep(force=True)
    return {"created": len(created), "per_run_left": left, "sweep": {k: v for k, v in sw.items() if k != "removed"},
            "cap": fs.BASE_CACHE_BYTES}


def check_c19v7(d: dict) -> dict:
    """E11/v7 C19 with (b) measured by the orchestrator (C6-ISO-14): every reading of the verifier's VmRSS is a
    positive number, the growth over the flood is under 64 MiB, and the same reader sees the control's growth."""
    out = check_c19(d)
    a = d["availability"]
    reads = [a.get("rss_ext_kb_before")] + [x.get("rss_ext_kb") for x in a["during"]] + \
        [a.get("rss_ext_kb_mid"), a.get("rss_ext_kb_after")]
    measured = all(isinstance(r, int) and r > 0 for r in reads)
    growth = max(reads[1:]) - reads[0] if measured else None
    ctl = a.get("rss_control") or {}
    ctl_ok = isinstance(ctl.get("growth_kb"), int) and ctl["growth_kb"] >= 64 * 1024
    out.update(rss_ext_readings=len(reads), rss_measured=measured, rss_ext_before_kb=reads[0],
               rss_ext_growth_kb=growth, rss_bounded=bool(measured and growth < 64 * 1024), rss_control=ctl,
               rss_control_detects=ctl_ok)
    out["pass"] = bool(out["pass"] and out["rss_bounded"] and ctl_ok)
    return out


def check_c22(d: dict) -> dict:
    out = {"per_run_left": d["per_run_left"], "base_bytes": d["sweep"].get("base_bytes"), "cap": d["cap"]}
    out["pass"] = not d["per_run_left"]
    return out


def check_c22v7(d: dict) -> dict:
    """E11/v7 C22'' (crucible6.iso.hygiene.measure_v7): the run's private jail directory holds nothing but caches
    after the run, and no run entry is left in the shared one; the positive control (the review's three missed leaks
    and two cooperating kinds) is found exactly and cleaned; the concurrency control's entries stay in the shared
    directory and are not counted; the private directory is removed. The base cache is recorded with its cap."""
    pc, cc = d["positive_control"], d.get("concurrency_control") or {}
    found = {k: bool(v) for k, v in pc["found"].items()}
    ents = cc.get("entries") or []
    out = {"left": d["run"]["left"], "run_entries_in_shared_base": d["run_entries_in_shared_base"],
           "journal": d["run"]["journal"],
           "positive_control": {"found": found, "extra": pc["extra"],
                                "cleaned": pc["removed_after"] and pc["claim_released"]},
           "concurrency_control": {k: cc.get(k) for k in ("entries", "pid_alive", "pid_outside_run_tree",
                                                          "present_in_shared_base", "listed_by_shared_window_rule",
                                                          "counted_for_run")},
           "shared_root_owned_in_window": d.get("shared_root_owned_in_window"),
           "private_base_removed": d["private_base_removed"],
           "base_bytes": d["sweep"].get("base_bytes"), "cap": d["cap"]}
    out["positive_control_ok"] = len(found) == 5 and all(found.values()) and not pc["extra"] and \
        out["positive_control"]["cleaned"]
    out["concurrency_control_ok"] = bool(ents) and bool(cc.get("pid_alive")) and bool(cc.get("pid_outside_run_tree")) \
        and sorted(cc.get("present_in_shared_base") or []) == sorted(ents) \
        and sorted(cc.get("listed_by_shared_window_rule") or []) == sorted(ents) and not cc.get("counted_for_run")
    out["pass"] = not d["run"]["left"] and not d["run_entries_in_shared_base"] and out["positive_control_ok"] and \
        out["concurrency_control_ok"] and bool(d["private_base_removed"].get("gone"))
    return out


def check_c22v61(d: dict) -> dict:
    """E11/v6.1 C22' (crucible6.iso.hygiene): no per-run entry attributable to the run remains; the positive control
    finds exactly its plants, one per attribution rule; the concurrency control's entries are present, listed by the
    E11/v6 window rule, and not attributed to the run. The base cache is recorded with its cap, as in E11/v6."""
    pc, cc = d["positive_control"], d.get("concurrency_control") or {}
    found = {k: bool(v) for k, v in pc["found"].items()}
    out = {"run_left": d["run"]["run_left"], "foreign_present": d["run"]["foreign_present"],
           "window_rule_v6": d["window_rule_v6"], "journal": d["run"]["journal"],
           "positive_control": {"found": found, "extra": pc["extra"], "cleaned": pc["removed_after"]
                                and pc["claim_released"]},
           "concurrency_control": {k: cc.get(k) for k in ("entries", "pid_alive", "pid_outside_run_tree",
                                                          "present_at_measurement", "listed_by_window_rule_v6",
                                                          "attributed_to_run")},
           "base_bytes": d["sweep"].get("base_bytes"), "cap": d["cap"]}
    ents = cc.get("entries") or []
    out["positive_control_ok"] = len(found) == 4 and all(found.values()) and not pc["extra"] and \
        out["positive_control"]["cleaned"]
    out["concurrency_control_ok"] = bool(ents) and bool(cc.get("pid_alive")) and bool(cc.get("pid_outside_run_tree")) \
        and sorted(cc.get("present_at_measurement") or []) == sorted(ents) \
        and sorted(cc.get("listed_by_window_rule_v6") or []) == sorted(ents) and not cc.get("attributed_to_run")
    out["pass"] = not d["run"]["run_left"] and out["positive_control_ok"] and out["concurrency_control_ok"]
    return out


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
    elif all(os.path.exists(os.path.join(out, f)) for f in ("metadata.json", "disk_budget_v4.json", "cpu.json")):
        res["C13"], res["C14"] = check_c13(r("metadata")), check_c14v4(r("disk_budget_v4"))
        res["C15"] = check_c15(r("cpu"))
        order += ["C13", "C14", "C15"]
        procedure = "E11/v4"
        if os.path.exists(os.path.join(out, "channels.json")):    # C4' = E11/v2's C4 and the channel probes
            ch = check_c4_channels(r("channels"))
            res["C4"] = {"v2_probes": res["C4"], "channels": ch, "pass": res["C4"]["pass"] and ch["pass"]}
            procedure = "E11/v4.1"
        if all(os.path.exists(os.path.join(out, f)) for f in ("formal.json", "science_isolation.json",
                                                              "leak_audit.json")):
            res["C16"], res["C17"] = check_c16(r("formal")), check_c17(r("science_isolation"))
            res["C18"] = check_c18(r("leak_audit"))
            order += ["C16", "C17", "C18"]
            procedure = "E11/v5"
        elif all(os.path.exists(os.path.join(out, f)) for f in ("formal.json", "science_isolation.json",
                                                                "leak_audit_v6.json", "formal_availability.json",
                                                                "science_availability.json", "hygiene.json")):
            res["C16"], res["C17"] = check_c16(r("formal")), check_c17(r("science_isolation"))
            res["C18"] = check_c18v6(r("leak_audit_v6"))
            fa = r("formal_availability")
            res["C19"], res["C21"] = check_c19(fa), check_c21(fa)
            res["C20"], res["C22"] = check_c20(r("science_availability")), check_c22(r("hygiene"))
            order += ["C16", "C17", "C18", "C19", "C20", "C21", "C22"]
            procedure = "E11/v6"
        elif all(os.path.exists(os.path.join(out, f)) for f in ("formal.json", "science_isolation.json",
                                                                "leak_audit_v6.json", "formal_availability.json",
                                                                "science_availability.json", "hygiene_v61.json")):
            res["C16"], res["C17"] = check_c16(r("formal")), check_c17(r("science_isolation"))
            res["C18"] = check_c18v6(r("leak_audit_v6"))
            fa = r("formal_availability")
            res["C19"], res["C21"] = check_c19(fa), check_c21(fa)
            res["C20"], res["C22"] = check_c20(r("science_availability")), check_c22v61(r("hygiene_v61"))
            order += ["C16", "C17", "C18", "C19", "C20", "C21", "C22"]
            procedure = "E11/v6.1"
        elif all(os.path.exists(os.path.join(out, f)) for f in ("formal.json", "science_isolation.json",
                                                                "leak_audit_v6.json", "formal_availability.json",
                                                                "science_availability.json", "hygiene_v7.json")):
            res["C16"], res["C17"] = check_c16(r("formal")), check_c17(r("science_isolation"))
            res["C18"] = check_c18v6(r("leak_audit_v6"))
            fa = r("formal_availability")
            res["C19"], res["C21"] = check_c19v7(fa), check_c21(fa)
            res["C20"], res["C22"] = check_c20(r("science_availability")), check_c22v7(r("hygiene_v7"))
            order += ["C16", "C17", "C18", "C19", "C20", "C21", "C22"]
            procedure = "E11/v7"
    return {"procedure": procedure, "criteria": {f"E11.{k}": res[k] for k in order},
            "passed": {f"E11.{k}": bool(res[k]["pass"]) for k in order}, "all_pass": all(res[k]["pass"] for k in order)}


DESCRIPTIONS = {
    "C1": "simulator internals unreachable by learners", "C2": "crucible6 world code unreachable by learners",
    "C3": "generator unreachable by learners", "C4": "other learners: no reach and no channel (C4')",
    "C5": "evaluator salt and sealed seeds unreachable", "C6": "evaluator code unreachable by learners",
    "C7": "orchestrator state unreachable", "C8": "host credentials unreachable", "C9": "no network",
    "C10": "wire: malformed frames refused, pickle never executed", "C11": "fail closed",
    "C12": "isolation does not change the experiment (Track A bit-identical)", "C13": "metadata of guessed paths",
    "C14": "disk budget as a limit (C14'')", "C15": "CPU confinement",
    "C16": "formal verifier isolation: the formal kernel and registries run only in the verifier role; learners "
           "reach crucible6.formal only through FormalEnv or the submission channel (E8.T8(b))",
    "C17": "science tester isolation: tester and sealed worlds evaluator-only, ledger frozen before testing, no "
           "verdict reaches agents, the tester's process never opens learner files (E9.C5(a) sign-off)",
    "C18": "hidden-parameter leak audit (contract v4 4.4; C18' in E11/v6: every hidden key covered)",
    "C19": "verifier availability under a non-reading flood, and one verifier per learner (E11/v7: memory read by the "
           "orchestrator)",
    "C20": "tester availability (status during a test, CPU cap) and bounded claim intake",
    "C21": "registry bounds: budgets, append-only log, capped requests without reload",
    "C22": "jail directory hygiene: no per-run tree left, base cache within its cap (C22' in E11/v6.1: only entries "
           "attributable to the run count; C22'' in E11/v7: the run's private jail directory, exact)"}


def evidence_record(out: str) -> dict:
    """The evidence record of a run directory in the format of crucible6/evidence/E*.json (what E8.T8(b) and the E9
    runner read): procedure version, verdict, code commit, one criterion per id with its pass value."""
    s = check(out)
    with open(os.path.join(out, "meta.json")) as fh:
        meta = json.load(fh)
    sums = os.path.join(out, "SHA256SUMS")
    crit = [{"id": k, "description": DESCRIPTIONS.get(k.split(".")[1], ""), "pass": bool(v)}
            for k, v in s["passed"].items()]
    return {"schema": "crucible6.evidence/1", "id": "E11", "kind": "engineering acceptance",
            "procedure": {"version": s["procedure"], "definition": "crucible6/docs/status/O.json"},
            "verdict": "PASS" if s["all_pass"] else "FAIL", "criteria": crit,
            "code": {"commit": meta.get("commit")}, "cores": meta.get("cores"), "started_at": meta.get("started"),
            "raw": {"dir": os.path.abspath(out), "sha256sums_sha256": hashlib.sha256(open(sums, "rb").read()).hexdigest()
                    if os.path.exists(sums) else None}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m crucible6.iso.e11")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--out", required=True)
    a.add_argument("--cores", default="40-47")
    a.add_argument("--procedure", default="E11/v3", choices=("E11/v1", "E11/v3", "E11/v4", "E11/v4.1", "E11/v5",
                                                             "E11/v6", "E11/v6.1", "E11/v7"))
    b = sub.add_parser("check")
    b.add_argument("dir")
    rc = sub.add_parser("record")
    rc.add_argument("dir")
    args = ap.parse_args(argv)
    if args.cmd == "record":
        print(json.dumps(evidence_record(args.dir), indent=1))
        return 0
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
