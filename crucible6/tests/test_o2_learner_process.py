"""The separate learner process of verification and frozen evaluation (D6-106 O2 ruling; PHASE3_PREREG_DRAFT 6.2,
build items 9a-9b; WS-P3B): the protocol schema, the learner process's restricted view, the no-privileged-path spy
over every frame that crosses the boundary, and bit equivalence with the in-process path (verdicts, every check's
statistics, every table and every rollout record) for a fused arm and the object path (CAM, small test
configuration) under DISC_D3 v3.

SOFTWARE tests on tiny development sets (A2 development block 90000+, 3 worlds, 2 episodes per world, 64 ticks).
The real-configuration equivalence (CAM-baseline 6.0 and trained fused checkpoints at the registered tick count) is
experiments/discovery/phase3/o2_equivalence.py."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys

import numpy as np
import pytest

from crucible6 import jaxb  # noqa: F401
from crucible6.benchmarks.runner import L1_PPO
from crucible6.discovery import disc_metric as DM
from crucible6.discovery import levels as LV
from crucible6.discovery import o2
from crucible6.discovery.disc_verifier import DISC_D3_V3, DiscClaim, DiscVerifier, ObjectArm
from crucible6.discovery.v5 import arm_from_v5
from crucible6.learners import arm_factory as AF
from crucible6.learners import remote_protocol as RP

TINY_CAM = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                      "ds": 8, "da": 16, "ens": 2}, "seg_len": 4, "threads": 2}
CAM_SPEC = {"arm": "cam", "cam": {"adapter_version": "6.0", "overrides": TINY_CAM}}
PPO_SPEC = {"arm": "ppo", "ppo_hp": dict(L1_PPO)}
FAST = dict(LV.VERIFIER, bootstrap_resamples=200, disc_episodes_per_world=2)
SEEDS = (50, 51)
T = 64
FORBIDDEN = (b"mtype", b"hidden_parameters", b"roles", b"distractor", b"A2-", b"intake", b"thermal", b"ignition",
             b"mixing", b"catalysis", b"privileged", b"crucible6/discovery", b"law_key", b"set_id", b"sealed",
             b"salt", b"records")


@pytest.fixture(scope="module")
def sets():
    out = {}
    for fam in ("A2-intake", "A2-thermal"):
        fresh, frec = DM.family_set(fam, 3, "val", start=90000)
        novel, nrec = DM.family_set(fam, 3, "test-novel", start=90000)
        out[fam] = (fresh, frec, novel, nrec)
    return out


def _blobs(spec, cfg, seeds=SEEDS):
    return {s: AF.make(spec, cfg, s).save_checkpoint() for s in seeds}


def _in_process_arms(spec, cfg, blobs, name):
    if AF.path_of(spec) == "object":
        def mk(s):
            return AF.make(spec, cfg, s)
        return (ObjectArm(f"{name}@100", mk, blobs, tag=f"{name}@100"),
                ObjectArm(f"{name}@init", mk, blobs, tag=f"{name}@init"))

    def loaded(s):
        L = AF.make(spec, cfg, s)
        L.load_checkpoint(blobs[s])
        return L
    return (arm_from_v5(f"{name}@100", {s: loaded(s) for s in blobs}, tag=f"{name}@100"),
            arm_from_v5(f"{name}@init", {s: loaded(s) for s in blobs}, tag=f"{name}@init"))


def _verify(V, cand, init, frec, full=True):
    return V.verify(DiscClaim(f"t-{cand.name}", "t-learner", DM.fingerprint(frec[0]), cand, init), full=full)


# ------------------------------------------------------------------------------------------------ the schema
def test_protocol_keys_are_the_learner_batch_keys():
    from crucible6.env.experience import LEARNER_BATCH_KEYS
    assert RP.LEARNER_BATCH_KEYS == LEARNER_BATCH_KEYS
    sent = RP.allowed_array_names("to_learner")
    assert sent - LEARNER_BATCH_KEYS == {RP.SAMPLING_KEY}
    assert RP.allowed_array_names("from_learner") <= LEARNER_BATCH_KEYS | {"communication_symbols"}


@pytest.mark.parametrize("hdr", [
    {"op": "act", "args": {"slot": 0, "mtype": "intake"}, "arrays": [], "blobs": []},           # undeclared argument
    {"op": "act", "args": {"slot": 0}, "arrays": [{"name": "params", "dtype": "<f4", "shape": [2], "nbytes": 8}],
     "blobs": []},                                                                                # undeclared array
    {"op": "act", "args": {"slot": 0}, "arrays": [{"name": "grid", "dtype": "|O", "shape": [1], "nbytes": 8},
                                                  {"name": "vec", "dtype": "<f4", "shape": [1], "nbytes": 4}],
     "blobs": []},                                                                                # object dtype
    {"op": "act", "args": {"slot": 0}, "arrays": [{"name": "grid", "dtype": "<U4", "shape": [1], "nbytes": 16},
                                                  {"name": "vec", "dtype": "<f4", "shape": [1], "nbytes": 4}],
     "blobs": []},                                                                                # strings
    {"op": "act", "args": {"slot": 0}, "arrays": [{"name": "grid", "dtype": "<f4", "shape": [1], "nbytes": 4}],
     "blobs": []},                                                                                # missing vec
    {"op": "verdict", "args": {}, "arrays": [], "blobs": []},                                    # undeclared op
    {"op": "act", "args": {"slot": "0"}, "arrays": [], "blobs": []},                             # wrong type
    {"op": "load", "args": {"slot": 0, "seed": 1, "kind": "fused", "sha256": "x"}, "arrays": [],
     "blobs": [{"name": "records", "nbytes": 3}]},                                               # undeclared blob
    {"op": "act", "args": {"slot": 0}, "arrays": [], "blobs": [], "path": "/tmp"},              # extra header key
])
def test_schema_refuses_every_undeclared_field(hdr):
    with pytest.raises(RP.ProtocolViolation):
        RP.validate("to_learner", hdr)


def test_send_refuses_before_writing():
    r, w = os.pipe()
    try:
        with pytest.raises(RP.ProtocolViolation):
            RP.send(w, "to_learner", "act", {"slot": 0}, {"grid": np.zeros(2, np.float32),
                                                          "vec": np.zeros(2, np.float32),
                                                          "world_params": np.zeros(2, np.float32)})
        os.set_blocking(r, False)
        with pytest.raises(BlockingIOError):
            os.read(r, 1)                       # nothing was written
    finally:
        os.close(r)
        os.close(w)


def test_learner_process_refuses_a_bad_frame_and_stops(sets):
    cfg = sets["A2-intake"][0].cfg
    proc = o2.LearnerProcess(cfg, PPO_SPEC)
    try:
        raw = json.dumps({"op": "records", "args": {}, "arrays": [], "blobs": []}).encode()
        os.write(proc.w, RP.MAGIC + len(raw).to_bytes(4, "little") + raw)
        op, args, _, _ = RP.recv(proc.r, "from_learner")
        assert op == "error" and args["type"] == "ProtocolViolation"
        assert proc.proc.wait(timeout=60) == 0                        # the host stopped serving
    finally:
        proc.close()


# ------------------------------------------------------------------------------------------------ the process
def test_learner_process_is_a_fresh_interpreter_with_a_scrubbed_environment(sets, monkeypatch):
    monkeypatch.setenv("CRUCIBLE6_TEST_EVAL_SALT", "0123")
    monkeypatch.setenv("PHASE3_EVALUATOR_DIR", "/workspace/somewhere")
    cfg = sets["A2-intake"][0].cfg
    with o2.LearnerProcess(cfg, PPO_SPEC) as proc:
        cmd = open(f"/proc/{proc.pid}/cmdline", "rb").read().split(b"\0")
        assert b"-I" in cmd and any(c.endswith(b"remote_host.py") for c in cmd)
        assert proc.pid != os.getpid() and proc.landlock_abi >= 1
        env = dict(x.split(b"=", 1) for x in open(f"/proc/{proc.pid}/environ", "rb").read().split(b"\0") if x)
        assert not [k for k in env if b"SALT" in k.upper()] and b"PHASE3_EVALUATOR_DIR" not in env
        assert set(env) <= {k.encode() for k in o2.ENV_WHITELIST} | {b"HOME", b"PATH", b"PYTHONDONTWRITEBYTECODE"}
        assert env[b"HOME"].decode() == proc.home and (os.stat(proc.home).st_mode & 0o077) == 0
    assert proc.proc.returncode == 0 and not os.path.exists(proc.home)


def _selftest(tmp_path, landlock: bool, targets: list, seccomp: bool = True) -> dict:
    home = tmp_path / ("home-ll" if landlock else "home-open") / ("sc" if seccomp else "nosc")
    home.mkdir(mode=0o700, parents=True)
    cmd = [sys.executable, "-I", "-B", str(o2.HOST), "--src", str(o2.SRC), "--home", str(home), "--selftest"]
    cmd += (["--landlock"] if landlock else []) + ([] if seccomp else ["--no-seccomp"]) + targets
    out = subprocess.run(cmd, capture_output=True, text=True, env=o2.child_env(str(home)), timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


class _SysV:
    """System V IPC objects of THIS (unrestricted) process: a message queue, a shared-memory segment and a semaphore
    set under one key, removed on close (the canaries' targets for the learner process; WS-REV2 D2)."""

    def __init__(self):
        import ctypes
        self.c = ctypes
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.key = 0x43360000 | (os.getpid() & 0xFFFF)
        flags = 0o1000 | 0o600                                                      # IPC_CREAT | 0600
        self.msg = self.libc.msgget(ctypes.c_int(self.key), ctypes.c_int(flags))
        self.shm = self.libc.shmget(ctypes.c_int(self.key), ctypes.c_size_t(4096), ctypes.c_int(flags))
        self.sem = self.libc.semget(ctypes.c_int(self.key), ctypes.c_int(1), ctypes.c_int(flags))
        assert min(self.msg, self.shm, self.sem) >= 0, ctypes.get_errno()

    def targets(self) -> list:
        out = []
        for op, n in (("msgget", self.key), ("msgsnd", self.msg), ("shmget", self.key), ("shmat", self.shm),
                      ("semget", self.key), ("semop", self.sem)):
            out += ["--sysv", f"{op}:{n}"]
        return out

    def close(self):
        c = self.c
        self.libc.msgctl(c.c_int(self.msg), c.c_int(0), None)                       # IPC_RMID
        self.libc.shmctl(c.c_int(self.shm), c.c_int(0), None)
        self.libc.semctl(c.c_int(self.sem), c.c_int(0), c.c_int(0))


def test_learner_process_cannot_read_evaluator_files_or_reach_the_evaluator(tmp_path):
    """Kernel-enforced: the evaluator's record directory, a sealed-root stand-in, a run directory, the evaluator's
    memory and environment are out of reach (Landlock), and so are TCP, UNIX pathname and abstract sockets, UDP,
    signals to another process (WS-REV's canaries; seccomp) and System V IPC: getting another process's message queue,
    shared memory or semaphores by key, or using them by id (WS-REV2 D2; seccomp, D6-111); the code it needs is
    readable. Controls: without any restriction every probe succeeds, and Landlock alone leaves the UNIX / UDP /
    signal / SysV channels open (WS-REV's and WS-REV2's findings), so the denials are the filter's."""
    import threading
    ev = tmp_path / "evaluator"
    ev.mkdir(mode=0o700)
    (ev / "records-d3-fresh-intake.json").write_text('[{"mtype": "intake", "hidden_parameters": {}}]')
    sealed = tmp_path / "sealed-standin" / "disc" / "exp"
    sealed.mkdir(parents=True, mode=0o700)
    (sealed / "salt-eval").write_text("00" * 32)
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    port = srv.getsockname()[1]
    upath = str(tmp_path / "evaluator.sock")
    usrv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    usrv.bind(upath)
    usrv.listen(8)
    abstract = f"c6-p3b-canary-{os.getpid()}"
    asrv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    asrv.bind("\0" + abstract)
    asrv.listen(8)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("127.0.0.1", 0))
    uport = udp.getsockname()[1]
    got = []

    def drain(s):
        s.settimeout(0.2)
        while not stop.is_set():
            try:
                c, _ = s.accept()
                got.append(c.recv(16))
                c.close()
            except OSError:
                pass
    stop = threading.Event()
    threads = [threading.Thread(target=drain, args=(x,), daemon=True) for x in (srv, usrv, asrv)]
    for t in threads:
        t.start()
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    sysv = _SysV()
    me = os.getpid()
    code = str(o2.SRC / "crucible6" / "learners" / "interface.py")
    targets = ["--read", str(ev / "records-d3-fresh-intake.json"), "--list", str(ev),
               "--read", str(sealed / "salt-eval"), "--list", str(tmp_path / "sealed-standin"),
               "--read", f"/proc/{me}/environ", "--read", f"/proc/{me}/mem", "--list", "/workspace/crucible6-runs",
               "--connect", str(port), "--unix", upath, "--abstract", abstract, "--udp", str(uport),
               "--kill", str(victim.pid), "--kill", str(me), "--read", code] + sysv.targets()
    channels = [f"connect:{port}", f"unix:{upath}", f"abstract:{abstract}", f"udp:{uport}", f"kill:{victim.pid}",
                f"kill:{me}"] + [f"sysv:{t}" for t in sysv.targets()[1::2]]
    try:
        locked = _selftest(tmp_path, True, targets)
        landlock_only = _selftest(tmp_path, True, targets, seccomp=False)
        opened = _selftest(tmp_path, False, targets)
    finally:
        stop.set()
        victim.kill()
        victim.wait()
        sysv.close()
        for x in (srv, usrv, asrv, udp):
            x.close()
    assert locked["landlock_abi"] >= 1
    for k, v in locked.items():
        if k == "landlock_abi":
            continue
        if k == f"read:{code}":
            assert v == "ok"
        elif k == "list:/workspace/crucible6-runs" and not os.path.isdir("/workspace/crucible6-runs"):
            continue
        else:
            assert v.startswith("denied"), (k, v)
    # positive control: unrestricted (root) the same probes succeed (reading another process's mem whole aside)
    for k in [f"read:{ev / 'records-d3-fresh-intake.json'}", f"read:{sealed / 'salt-eval'}"] + channels:
        assert opened[k] == "ok", (k, opened[k])
    # WS-REV's finding reproduced: Landlock alone denies TCP but not UNIX / UDP / signals; the filter closes them
    assert landlock_only[f"connect:{port}"].startswith("denied")
    for k in channels[1:]:
        assert landlock_only[k] == "ok", (k, landlock_only[k])
    for k in channels[6:]:                                                    # the SysV calls: EPERM from the filter
        assert locked[k] == "denied: EPERM", (k, locked[k])


# ------------------------------------------------------------------------------------------------ no privileged path
class FrameSpy:
    def __init__(self):
        self.frames = []

    def __call__(self, direction, hdr, bufs):
        self.frames.append((direction, json.loads(json.dumps(hdr)),
                            [bytes(memoryview(np.ascontiguousarray(b) if isinstance(b, np.ndarray) else b)
                                   .cast("B")) for b in bufs]))


@pytest.mark.parametrize("spec_name", ["ppo", "cam"])
def test_no_privileged_path_reaches_the_learner_process(sets, spec_name):
    """Every frame of a full D3 verification (every check, both learner arms, the intervened and knockout runs, the
    role-twin leak test) carries only LEARNER_BATCH_KEYS fields (+ the sampling key), numbers, the learner's own
    checkpoint bytes, its training configuration and its own constructor spec: no record, world parameter or
    state, detector output, set id, key label or verdict."""
    spec = PPO_SPEC if spec_name == "ppo" else CAM_SPEC
    fresh, frec, novel, nrec = sets["A2-thermal"]
    cfg = fresh.cfg
    blobs = _blobs(spec, cfg)
    spy = FrameSpy()
    V = o2.O2DiscVerifier(cfg, fresh, frec, novel, nrec, proto=FAST, dproto=DISC_D3_V3, T=T)
    with o2.LearnerProcess(cfg, spec, spy=spy) as proc:
        cand = o2.remote_arm(f"{spec_name}@100", proc, blobs, tag=f"{spec_name}@100")
        init = o2.remote_arm(f"{spec_name}@init", proc, blobs, tag=f"{spec_name}@init")
        res = _verify(V, cand, init, frec, full=True)
    assert res["transport"]["learner_processes"][0]["landlock_abi"] >= 1
    allowed = RP.LEARNER_BATCH_KEYS | {RP.SAMPLING_KEY}
    world_arrays = []
    for ws in (fresh, novel, V.twin, V.nuis, V.ko):
        pp, ps = ws.padded()
        world_arrays += [np.asarray(v) for v in list(pp.values()) + list(ps.values()) if np.asarray(v).nbytes >= 64]
    to_l = [f for f in spy.frames if f[0] == "to_learner"]
    ops = {h["op"] for _, h, _ in to_l}
    assert ops >= ({"init", "load", "fused_begin", "fused_step"} if spec_name == "ppo" else
                   {"init", "load", "act", "observe", "reset_episode_state", "knowledge_sha256", "unload"})
    blob_set = {bytes(b) for b in blobs.values()}
    for _, hdr, bufs in to_l:
        RP.validate("to_learner", hdr)
        assert {a["name"] for a in hdr["arrays"]} <= allowed
        assert all(np.dtype(a["dtype"]).kind in "biuf" for a in hdr["arrays"])
        if hdr["op"] == "init":
            assert hdr["args"]["config_json"] == cfg.to_json() and hdr["args"]["arm_spec"] == spec
        if hdr["op"] == "load" and hdr["blobs"]:
            assert bufs[-1] in blob_set                              # only the learner's own checkpoint bytes
        text = json.dumps(hdr).encode()
        assert not any(w in text for w in FORBIDDEN if w != b"intake" or hdr["op"] != "init"), hdr["op"]
        arrays = bufs[:len(hdr["arrays"])]
        for raw in arrays:
            assert not any(w in raw for w in FORBIDDEN if len(w) >= 6)
            for wa in world_arrays:                     # no world parameter / state array crosses
                assert raw != wa.tobytes()
    for ws in (fresh, novel, V.twin, V.nuis, V.ko):
        sid = ws.provenance["set_id"].encode()
        assert not any(sid in json.dumps(h).encode() or any(sid in b for b in bufs) for _, h, bufs in to_l)
    for _, hdr, _ in (f for f in spy.frames if f[0] == "from_learner"):
        RP.validate("from_learner", hdr)
        assert {a["name"] for a in hdr["arrays"]} <= {"action", "logp", "value", "communication_symbols"}


# ------------------------------------------------------------------------------------------------ bit equivalence
@pytest.mark.parametrize("spec_name,fam", [("ppo", "A2-intake"), ("frozen", "A2-thermal"), ("cam", "A2-intake"),
                                           ("cam", "A2-thermal")])
def test_separate_process_path_is_bit_equivalent_to_the_in_process_path(sets, spec_name, fam):
    """DISC_D3 v3, full verification: identical result (verdict, every check, every statistic), identical cache
    keys and identical rollout records (every table is computed from them), knowledge state unchanged."""
    spec = {"ppo": PPO_SPEC, "frozen": {"arm": "frozen", "ppo_hp": dict(L1_PPO)}, "cam": CAM_SPEC}[spec_name]
    fresh, frec, novel, nrec = sets[fam]
    cfg = fresh.cfg
    blobs = _blobs(spec, cfg)
    V1 = DiscVerifier(cfg, fresh, frec, novel, nrec, proto=FAST, dproto=DISC_D3_V3, T=T)
    c1, i1 = _in_process_arms(spec, cfg, blobs, spec_name)
    r1 = _verify(V1, c1, i1, frec)
    V2 = o2.O2DiscVerifier(cfg, fresh, frec, novel, nrec, proto=FAST, dproto=DISC_D3_V3, T=T)
    with o2.LearnerProcess(cfg, spec) as proc:
        c2 = o2.remote_arm(f"{spec_name}@100", proc, blobs, tag=f"{spec_name}@100")
        i2 = o2.remote_arm(f"{spec_name}@init", proc, blobs, tag=f"{spec_name}@init")
        r2 = _verify(V2, c2, i2, frec)
    assert o2.comparable(r1) == o2.comparable(r2)
    assert r1["checks"]["reproducibility"]["status"] != "NOT_RUN"
    assert set(V1._ep) == set(V2._ep) and len(V1._ep) >= 10
    for k in V1._ep:
        e1, e2 = V1._ep[k], V2._ep[k]
        assert e1.checks == e2.checks, k
        for f in e1.rec:
            assert e1.rec[f].dtype == e2.rec[f].dtype and np.array_equal(e1.rec[f], e2.rec[f]), (k, f)
        for f in e1.world:
            assert np.array_equal(e1.world[f], e2.world[f]), (k, f)
    tabs = [(c1, c2, fresh), (i1, i2, fresh), (c1, c2, novel)]
    for a1, a2, ws in tabs:
        assert np.array_equal(V1.table(a1, ws), V2.table(a2, ws), equal_nan=True)
    if spec_name == "cam":
        assert set(V2.knowledge[f"{spec_name}@100"]) == {1}


def test_fused_policy_outputs_are_bit_identical_including_logp_and_value(sets):
    """The learner process's policy step returns exactly what the in-process step computes on the same inputs
    (actions, log-probabilities and values; the GRU state stays in the learner process)."""
    import jax
    fresh = sets["A2-intake"][0]
    cfg = fresh.cfg
    blob = _blobs(PPO_SPEC, cfg, (52,))[52]
    L = AF.make(PPO_SPEC, cfg, 52)
    L.load_checkpoint(blob)
    core = L.fused_core()
    params = core.policy_params(L.state)
    rng = np.random.default_rng(0)
    from crucible6 import schema
    sh = schema.obs_shapes(cfg)
    N = 6
    with o2.LearnerProcess(cfg, PPO_SPEC) as proc:
        pol = o2.RemoteFusedPolicy(proc, proc.load(52, blob, "fused"), 52)
        pol.begin(N)
        h = core.initial_hidden(N)
        key = jax.random.PRNGKey(7)
        for t in range(12):
            g = rng.integers(0, 3, (N,) + tuple(sh["grid"])).astype(np.float32)
            v = rng.standard_normal((N,) + tuple(sh["vec"])).astype(np.float32)
            first = np.full(N, t == 0)
            key, k = jax.random.split(key)
            k = np.asarray(jax.device_get(k))
            h, a, lp, val = jax.device_get(core.policy_step(params, h, {"grid": g, "vec": v}, first, k))
            a2, lp2, val2 = pol.step(g, v, first, k)
            assert np.array_equal(a, a2) and np.array_equal(lp, lp2) and np.array_equal(val, val2)


def test_checkpoint_bytes_cross_once_are_dropped_on_release_and_slots_recheck_the_knowledge_state(sets):
    fresh = sets["A2-intake"][0]
    cfg = fresh.cfg
    blobs = _blobs(PPO_SPEC, cfg)
    with o2.LearnerProcess(cfg, PPO_SPEC) as proc:
        arm = o2.remote_arm("ppo@1", proc, blobs, tag="ppo@1")
        again = o2.remote_arm("ppo@2", proc, blobs, tag="ppo@2")
        loads = [s for s in proc.transport()["frame_signatures"] if s["op"] == "load"]
        assert sum(s["frames"] for s in loads if s["blobs"]) == len(SEEDS)            # bytes sent once per seed
        assert sum(s["frames"] for s in loads if not s["blobs"]) == len(SEEDS)        # then named by sha256
        ks = o2.release_arm(arm)
        assert set(ks) == set(SEEDS) and all(len(v) == 64 for v in ks.values())
        assert not proc._sent
        third = o2.remote_arm("ppo@3", proc, blobs, tag="ppo@3")                       # re-sent after the drop
        assert set(third.params) == set(SEEDS) and set(again.params) == set(SEEDS)
        with pytest.raises(RP.RemoteError):
            proc.unload(arm.params[SEEDS[0]].slot)                                     # a released slot is gone


@pytest.mark.parametrize("spec_name", ["ppo", "cam"])
def test_initial_checkpoints_are_regenerated_in_the_learner_process(sets, spec_name):
    """No learner code runs in the evaluator even to regenerate an initial checkpoint: the learner process builds it
    (bytes equal to a local regeneration), keeps it, and later loads name it by sha256 only."""
    spec = PPO_SPEC if spec_name == "ppo" else CAM_SPEC
    cfg = sets["A2-intake"][0].cfg
    with o2.LearnerProcess(cfg, spec) as proc:
        b = proc.initial_checkpoint(53)
        assert b == AF.make(spec, cfg, 53).save_checkpoint()
        o2.remote_arm("x@init", proc, {53: b}, tag="x@init")
        if spec_name == "cam":
            o2.RemoteObjectLearner(proc, 53, b).close()
        loads = [s for s in proc.transport()["frame_signatures"] if s["op"] == "load"]
        assert loads and not any(s["blobs"] for s in loads)
