"""EVALUATOR-SIDE: verification and frozen evaluation with learner code in a SEPARATE PROCESS (D6-106 O2 ruling;
PHASE3_PREREG_DRAFT sections 6.2 and 7 items 9a-9b).

    with LearnerProcess(cfg, arm_spec) as proc:                    # fresh interpreter: learners.remote_host
        cand = remote_arm("ppo@1000000", proc, blobs, tag="ppo@1000000")      # fused: per seed, a slot
        init = remote_arm("ppo@init", proc, init_blobs, tag="ppo@init")
        V = O2DiscVerifier(cfg, fresh, frec, novel, nrec, dproto=DISC_D3_V3, ...)
        res = V.verify(DiscClaim(claim_id, learner_id, fp, cand, init), full=False)

The evaluator process keeps the worlds, their states and parameters, the mechanism records, the detector, the set
ids and key labels, every rollout record and every verdict. The learner process holds only the learner built from
checkpoint bytes (FrozenView) and receives, per tick, only learner-visible data (`learners.remote_protocol`): the v5
observation (packed grid / vec), the first flag and the fused policy's action-sampling subkey; on the object path
(CAM) the v5 Transition fields (next observation, executed action, declared reward, terminated, truncated, active).

Transport only. Each engine below is the in-process engine with the policy call moved across the process boundary:
* fused arms: `run_split_episode` runs, per tick and in this order, what `rollout.episode_fn`'s scan body runs
  (observation, key split, policy step, actuator map, world tick with the detector, observation projection), each
  step jitted on its own; the policy step itself runs in the learner process on the same inputs;
* object arms (CAM): `rollout.run_object_episode` UNCHANGED, with `RemoteObjectLearner` (the act / observe /
  reset_episode_state / knowledge_state of a FrozenView, forwarded) in place of the in-process FrozenView.
`O2DiscVerifier` is `DiscVerifier` with its episode cache and key labels unchanged; only the fused rollout call
differs. Bit equivalence with the in-process path (verdicts, every check's statistics, every table and every rollout
record) is tested in tests/test_o2_learner_process.py and on real configurations by
experiments/discovery/phase3/o2_equivalence.py.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .. import schema
from ..learners import remote_protocol as RP
from . import levels as LV
from . import rollout as RO
from .disc_verifier import DiscVerifier, ObjectArm
from .verifier import Arm

HOST = Path(__file__).resolve().parents[1] / "learners" / "remote_host.py"
SRC = Path(__file__).resolve().parents[2]
# environment variables the learner process inherits (numerics: thread counts, XLA / MKL flags, allocator); nothing
# else (no salt-like variable, no path to an evaluator directory)
ENV_WHITELIST = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "MKL_DYNAMIC", "MKL_CBWR", "OPENBLAS_NUM_THREADS",
                 "XLA_FLAGS", "JAX_PLATFORMS", "JAX_ENABLE_X64", "CUDA_VISIBLE_DEVICES", "LD_PRELOAD",
                 "TF_CPP_MIN_LOG_LEVEL", "LANG", "LC_ALL", "TZ")
TRANSPORT = "separate learner process (learners.remote_host; learners.remote_protocol frames over pipes)"


class LearnerProcessError(RuntimeError):
    pass


def child_env(home: str) -> dict:
    env = {k: os.environ[k] for k in ENV_WHITELIST if k in os.environ and "SALT" not in k.upper()}
    env.update(HOME=home, PATH="/usr/bin:/bin", PYTHONDONTWRITEBYTECODE="1")
    return env


class LearnerProcess:
    """One learner process per arm (constructor spec). `landlock`: restrict its filesystem view (default True).
    `spy`: optional callable(direction, header, buffers) seeing every frame in both directions (tests)."""

    def __init__(self, cfg, arm_spec: dict, landlock: bool = True, spy=None, scratch_root: str | None = None,
                 python: str | None = None, expected_config_json: str | None = None):
        from .. import jaxb  # noqa: F401  (x64, as every evaluator process of the discovery engine)
        import jax
        from ..learners import arm_factory as AF
        if expected_config_json is not None and cfg.to_json() != expected_config_json:
            raise LearnerProcessError("the configuration for the learner process differs from the training "
                                      "configuration (it must carry nothing of the block being scored)")
        self.cfg, self.spec = cfg, AF.check_spec(arm_spec)
        self.path = AF.path_of(self.spec)
        self.spy = spy
        self.signatures = collections.Counter()       # (direction, op, arrays signature) -> frames
        self.bytes = {"to_learner": 0, "from_learner": 0}
        self.wait_s = 0.0
        self.requests = 0
        self._next_slot = 0
        self._sent = set()                              # sha256 of checkpoint bytes the learner process holds
        self._ks0 = {}                                  # slot -> knowledge-state sha256 at load
        self.home = tempfile.mkdtemp(prefix="c6-learner-", dir=scratch_root)
        os.chmod(self.home, 0o700)
        r1, w1 = os.pipe()
        r2, w2 = os.pipe()
        self._log = open(os.path.join(self.home, "host.log"), "wb")
        cmd = [python or sys.executable, "-I", "-B", str(HOST), "--src", str(SRC), "--fd-in", str(r1),
               "--fd-out", str(w2), "--home", self.home] + (["--landlock"] if landlock else [])
        self.proc = subprocess.Popen(cmd, pass_fds=(r1, w2), env=child_env(self.home), stdin=subprocess.DEVNULL,
                                     stdout=self._log, stderr=subprocess.STDOUT, close_fds=True, cwd=self.home)
        os.close(r1)
        os.close(w2)
        self.w, self.r = w1, r2
        self.closed = False
        a, _ = self.request("init", {"protocol": RP.PROTOCOL, "config_json": cfg.to_json(),
                                     "arm_spec": self.spec, "jax_x64": bool(jax.config.read("jax_enable_x64")),
                                     "landlock": bool(landlock)})
        if a.get("protocol") != RP.PROTOCOL or a.get("kind") != self.path:
            raise LearnerProcessError(f"learner process handshake: {a}")
        if landlock and not a.get("landlock_abi"):
            raise LearnerProcessError("the learner process did not apply its filesystem restriction")
        self.pid, self.landlock_abi = int(a["pid"]), int(a.get("landlock_abi") or 0)

    # ---------------------------------------------------------------- frames
    def _audit(self, direction, hdr, bufs):
        sig = tuple((a["name"], a["dtype"], len(a["shape"])) for a in hdr.get("arrays", []))
        self.signatures[(direction, hdr["op"], tuple(sorted(hdr.get("args", {}))), sig,
                         tuple(b["name"] for b in hdr.get("blobs", [])))] += 1
        self.bytes[direction] += sum(a["nbytes"] for a in hdr.get("arrays", [])) + \
            sum(b["nbytes"] for b in hdr.get("blobs", []))
        if self.spy is not None:
            self.spy(direction, hdr, bufs)

    def request(self, op: str, args=None, arrays=None, blobs=None):
        if self.closed:
            raise LearnerProcessError("learner process closed")
        t0 = time.perf_counter()
        try:
            RP.send(self.w, "to_learner", op, args, arrays, blobs, audit=self._audit)
            rop, rargs, rarrays, self._last_blobs = RP.recv(self.r, "from_learner", audit=self._audit)
        except (EOFError, BrokenPipeError, OSError) as e:
            raise LearnerProcessError(f"learner process died during {op}: {e}; log tail: {self.log_tail()}") from e
        finally:
            self.wait_s += time.perf_counter() - t0
            self.requests += 1
        if rop == "error":
            if rargs["type"] == "EvaluationViolation":
                from ..learners.interface import EvaluationViolation
                raise EvaluationViolation(rargs["message"])
            raise RP.RemoteError(rargs["type"], rargs["message"])
        return rargs, rarrays

    def log_tail(self, n: int = 4000) -> str:
        try:
            self._log.flush()
            return Path(self.home, "host.log").read_bytes()[-n:].decode(errors="replace")
        except OSError:
            return ""

    # ---------------------------------------------------------------- slots
    def load(self, seed: int, blob: bytes, kind: str | None = None) -> int:
        """A fresh learner of `seed` built from `blob` in a new slot (the bytes cross once per process)."""
        import hashlib
        slot = self._next_slot
        self._next_slot += 1
        sha = hashlib.sha256(blob).hexdigest()
        a, _ = self.request("load", {"slot": slot, "seed": int(seed), "kind": kind or self.path, "sha256": sha},
                            blobs=None if sha in self._sent else {"checkpoint": blob})
        self._sent.add(sha)
        self._ks0[slot] = a.get("knowledge_sha256")
        if a.get("sha256") != sha:
            raise LearnerProcessError("the learner process received different checkpoint bytes")
        return slot

    def unload(self, slot: int) -> str:
        """Release a slot; its learner's knowledge state must hash as it did when loaded (EvaluationViolation)."""
        after = self.request("unload", {"slot": int(slot)})[0]["knowledge_sha256"]
        before = self._ks0.pop(int(slot), None)
        if before is not None and after != before:
            from ..learners.interface import EvaluationViolation
            raise EvaluationViolation(f"slot {slot}: the learner's knowledge state changed during evaluation")
        return after

    def initial_checkpoint(self, seed: int) -> bytes:
        """The arm's initial checkpoint for `seed`, regenerated in the learner process (which keeps the bytes)."""
        import hashlib
        a, _ = self.request("make_initial", {"seed": int(seed)})
        blob = self._last_blobs["checkpoint"]
        if hashlib.sha256(blob).hexdigest() != a["sha256"]:
            raise LearnerProcessError("initial checkpoint bytes differ from their sha256")
        self._sent.add(a["sha256"])
        return blob

    def drop(self, blob: bytes) -> None:
        """The learner process forgets these checkpoint bytes (they are sent again if ever loaded later)."""
        import hashlib
        sha = hashlib.sha256(blob).hexdigest()
        if sha in self._sent:
            self.request("drop", {"sha256": sha})
            self._sent.discard(sha)

    def stats(self) -> dict:
        return self.request("stats")[0]["stats"]

    def transport(self) -> dict:
        """What crossed the boundary (field signatures and counts), for evidence and the no-privileged-path test."""
        return {"transport": TRANSPORT, "protocol": RP.PROTOCOL, "schema_sha256": RP.schema_sha256(),
                "landlock_abi": self.landlock_abi, "learner_pid": self.pid, "requests": self.requests,
                "wait_s": self.wait_s, "bytes": dict(self.bytes),
                "frame_signatures": [{"direction": d, "op": op, "args": list(ak), "arrays": [list(x) for x in sig],
                                      "blobs": list(bl), "frames": n}
                                     for (d, op, ak, sig, bl), n in sorted(self.signatures.items())]}

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.proc.poll() is None:
            try:
                RP.send(self.w, "to_learner", "close", audit=self._audit)
                RP.recv(self.r, "from_learner")
            except Exception:  # noqa: BLE001
                pass
        for fd in (self.w, self.r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self._log.close()
        shutil.rmtree(self.home, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------------------------------------------ fused arms
class RemoteFusedPolicy:
    """One fused learner (one seed) in a learner process: begin(n) then step(...) per tick."""

    def __init__(self, proc: LearnerProcess, slot: int, seed: int):
        self.proc, self.slot, self.seed = proc, int(slot), int(seed)

    def begin(self, n: int) -> None:
        self.proc.request("fused_begin", {"slot": self.slot, "n": int(n)})

    def step(self, grid, vec, first, key):
        _, arr = self.proc.request("fused_step", {"slot": self.slot},
                                   {"grid": grid, "vec": vec, "first": first, "key": key})
        return arr["action"], arr.get("logp"), arr.get("value")


@dataclasses.dataclass
class RemoteArm(Arm):
    """A fused verifier arm whose policy step runs in a learner process; params[seed] = RemoteFusedPolicy."""
    proc: object = None
    base_kind: str = "Arm"


@dataclasses.dataclass
class RemoteObjectArm(ObjectArm):
    """An object-path arm (CAM) whose learner runs in a learner process; frozen_view(seed) builds a FRESH learner
    there from the checkpoint bytes (the previous one of this arm is released first)."""
    proc: object = None
    base_kind: str = "ObjectArm"
    _live: object = None

    def frozen_view(self, seed: int):
        if self._live is not None:
            self._live.close()
        self._live = RemoteObjectLearner(self.proc, seed, self.checkpoints[seed])
        return self._live

    def release(self) -> None:
        if self._live is not None:
            self._live.close()
            self._live = None


class RemoteObjectLearner:
    """The FrozenView of a learner in a learner process (act / observe / reset_episode_state / reset_trial_state /
    knowledge_state), for rollout.run_object_episode. knowledge_state() returns its sha256 (compared, never used)."""

    def __init__(self, proc: LearnerProcess, seed: int, blob: bytes):
        from ..env.observation import ObservationLayout
        self.proc, self.seed = proc, int(seed)
        self.slot = proc.load(seed, blob, "object")
        self.layout = ObservationLayout(proc.cfg)
        self._o = self._a = None
        self.knowledge_after = None

    def _packed(self, o):
        return o if isinstance(o, dict) else self.layout.merge(o)

    def reset_episode_state(self, mask=None) -> None:
        if mask is not None:
            raise NotImplementedError("the learner-process protocol resets every actor (mask None)")
        self.proc.request("reset_episode_state", {"slot": self.slot})

    def reset_trial_state(self, mask=None) -> None:
        if mask is not None:
            raise NotImplementedError("the learner-process protocol resets every actor (mask None)")
        self.proc.request("reset_trial_state", {"slot": self.slot})

    def act(self, observation):
        from ..env.capabilities import Action
        p = self._packed(observation)
        a, arr = self.proc.request("act", {"slot": self.slot}, {"grid": p["grid"], "vec": p["vec"]})
        act = (Action(arr["action"], arr.get("communication_symbols")) if a.get("action_kind") == "Action"
               else arr["action"])
        self._o, self._a = observation, act
        return act

    def observe(self, tr) -> None:
        if tr.observation_t is not self._o:
            raise RP.ProtocolViolation("observe: o_t is not the observation of the last act")
        replaced = tr.action_t is not self._a
        p = self._packed(tr.observation_t_plus_1)
        arrays = {"grid": p["grid"], "vec": p["vec"], "reward": np.asarray(tr.declared_reward),
                  "terminated": np.asarray(tr.terminated, bool), "truncated": np.asarray(tr.truncated, bool),
                  "valid": np.asarray(tr.active, bool)}
        if replaced:
            arrays["action"] = np.asarray(getattr(tr.action_t, "physical_action_id", tr.action_t))
        self.proc.request("observe", {"slot": self.slot, "replaced": bool(replaced)}, arrays)

    def knowledge_state(self) -> str:
        return self.proc.request("knowledge_sha256", {"slot": self.slot})[0]["knowledge_sha256"]

    knowledge_state_sha256 = knowledge_state

    def fused_core(self):
        return None

    def close(self) -> None:
        if self.slot is not None:
            self.knowledge_after = self.proc.unload(self.slot)
            self.slot = None


def release_arm(arm) -> dict:
    """Free a scored arm in its learner process: unload its fused slots (knowledge state re-hashed: returned per
    seed), release an object arm's live learner, and drop its checkpoint bytes. Returns {seed: knowledge sha256}."""
    out = {}
    proc = getattr(arm, "proc", None)
    if proc is None or proc.closed:
        return out
    if isinstance(arm, RemoteObjectArm):
        arm.release()
        blobs = arm.checkpoints
    else:
        for s, pol in arm.params.items():
            out[s] = proc.unload(pol.slot)
        blobs = arm.checkpoint_bytes
    for b in blobs.values():
        proc.drop(b)
    return out


def remote_arm(name: str, proc: LearnerProcess, blobs: dict, tag: str | None = None, episodes: int | None = None):
    """A verifier arm over the checkpoint bytes `blobs` {seed: bytes}, run in `proc`: RemoteArm (fused path; one
    slot per seed, loaded now) or RemoteObjectArm (object path; a fresh learner per rollout)."""
    import hashlib
    blobs = {int(s): bytes(b) for s, b in sorted(blobs.items())}
    sha = {s: hashlib.sha256(b).hexdigest() for s, b in blobs.items()}
    if proc.path == "object":
        return RemoteObjectArm(name, None, blobs, tag=tag or name, episodes=episodes, proc=proc)
    params = {s: RemoteFusedPolicy(proc, proc.load(s, b, "fused"), s) for s, b in blobs.items()}
    return RemoteArm(name, None, params, tag=tag or name, checkpoint_sha256=sha, checkpoint_bytes=blobs, proc=proc)


# ------------------------------------------------------------------------------------------------ the fused engine
_SPLIT: dict = {}


def _split_fns(cfg, T: int, detector):
    import jax
    ck = (int(T), cfg.to_json(), id(detector))
    hit = _SPLIT.get(ck)
    if hit is None or hit[2] is not detector:
        obs_of, tick = RO._world_fns(cfg, detector)
        proj = RO._proj_fn(cfg)
        stateful = bool(getattr(detector, "stateful", False))

        def step(world_params, state, act, aux, dmem):
            obs = obs_of(world_params, state)
            if stateful:
                s1, rec, world, chk, dmem = tick(world_params, state, act, aux, dmem)
            else:
                s1, rec, world, chk = tick(world_params, state, act, aux)
            rec["obs_proj"] = proj(obs["grid"], obs["vec"])
            return s1, rec, world, chk, obs_of(world_params, s1), dmem
        hit = _SPLIT[ck] = (jax.jit(obs_of), jax.jit(step), detector, jax.jit(jax.random.split))
    return hit


def run_split_episode(cfg, policy: RemoteFusedPolicy, ws, key, T: int | None = None, padded=None, detector=None,
                      aux=None) -> RO.Episode:
    """rollout.run_episode with the fused policy step in the learner process: per tick the same operations as
    rollout.episode_fn's scan body (observation; key, k = split(key); policy step on the flat [N, ...] observation
    with `first` true at t = 0 only; executed = action_map[chosen] if an actuator intervention is set; the world tick
    with the detector; the observation projection). Returns the same Episode."""
    import jax
    import jax.numpy as jnp
    T = int(T or cfg.horizon)
    obs_fn, step_fn, _, split_fn = _split_fns(cfg, T, detector)
    pp, ps = padded if padded is not None else ws.padded()
    aux = dict(aux) if aux is not None else {}
    amap = aux.pop("action_map", None)
    amap = None if amap is None else np.asarray(amap, np.int32)
    B, A = len(ws), cfg.n_agents
    N = B * A
    shapes = schema.obs_shapes(cfg)
    state = {k: jnp.asarray(v) for k, v in ps.items()}
    obs = jax.device_get(obs_fn(pp, state))
    dmem = detector.init_mem(B) if getattr(detector, "stateful", False) else jnp.zeros((), jnp.int32)
    policy.begin(N)
    first = np.ones((N,), bool)
    recs, worlds, chks = [], [], []
    for _ in range(T):
        fo = {k: np.asarray(v).reshape((N,) + tuple(shapes[k])) for k, v in obs.items()}
        key, k = split_fn(key)
        action, _, _ = policy.step(fo["grid"], fo["vec"], first, np.asarray(jax.device_get(k)))
        act = np.asarray(action).reshape(B, A).astype(np.int32)
        if amap is not None:
            act = amap[act]
        state, rec, world, chk, obs2, dmem = step_fn(pp, state, jnp.asarray(act), aux, dmem)
        rec, world, chk = jax.device_get((rec, world, chk))
        recs.append(rec)
        worlds.append(world)
        chks.append(chk)
        obs = jax.device_get(obs2)
        first = np.zeros((N,), bool)
    rec = {k: np.stack([np.asarray(x[k]) for x in recs]) for k in recs[0]}
    world = {k: np.stack([np.asarray(x[k]) for x in worlds]) for k in worlds[0]}
    checks = {k: int(sum(int(c[k]) for c in chks)) for k in chks[0]}
    return RO.Episode(rec, world, checks, T, B, A)


def clear_cache() -> None:
    _SPLIT.clear()


# ------------------------------------------------------------------------------------------------ the verifier
class O2DiscVerifier(DiscVerifier):
    """DiscVerifier with learner code in learner processes: RemoteArm candidates / controls roll out through
    run_split_episode, RemoteObjectArm through rollout.run_object_episode with a RemoteObjectLearner. Cache keys,
    key labels, tables, statistics and verdicts are DiscVerifier's. Every result carries a `transport` block (the
    learner processes' frame signatures); `claim.candidate_kind` names the underlying kind (Arm / ObjectArm)."""

    def episode(self, arm, seed: int, ws, T: int | None = None, key_label: str | None = None,
                action_map=None, key_sid: str | None = None):
        if not isinstance(arm, RemoteArm):
            return super().episode(arm, seed, ws, T=T, key_label=key_label, action_map=action_map, key_sid=key_sid)
        sid = ws.provenance["set_id"]
        T = int(T or self.T)
        am = None if action_map is None else tuple(int(x) for x in np.asarray(action_map))
        ck = (arm.key_tag(), int(seed), sid, T, key_label, am, key_sid)
        if ck not in self._ep:
            aux, pad = self._aux_of(ws)
            if am is not None:
                aux = dict(aux, action_map=np.asarray(am, np.int32))
            t0 = time.time()
            lab = key_label or (f"{LV.VERIFIER['bootstrap_stream_prefix']}/disc/{key_sid or sid}/"
                                f"{arm.key_tag()}/{int(seed)}")
            ep = run_split_episode(self.cfg, arm.params[seed], ws, RO.policy_key(lab), T=T, padded=pad,
                                   detector=self.det, aux=aux)
            if ep.checks.get("credit_mismatch", 0) or ep.checks.get("ok_mismatch", 0):
                raise RuntimeError(f"attribution check failed for {arm.name} seed {seed}: {ep.checks}")
            self._ep[ck] = ep
            self.timing["rollouts"] += 1
            self.timing["rollout_s"] += time.time() - t0
        return self._ep[ck]

    def _finish(self, claim, checks, gating, forced, scores, sha_before, ckb, t0):
        out_dir, self.out_dir = self.out_dir, None
        try:
            res = super()._finish(claim, checks, gating, forced, scores, sha_before, ckb, t0)
        finally:
            self.out_dir = out_dir
        res["claim"]["candidate_kind"] = getattr(claim.candidate, "base_kind", res["claim"]["candidate_kind"])
        procs = []
        for a in (claim.candidate, claim.frozen, *claim.extra_controls.values()):
            p = getattr(a, "proc", None)
            if p is not None and all(p is not q for q in procs):
                procs.append(p)
        res["transport"] = {"engine": TRANSPORT, "learner_processes": [p.transport() for p in procs]}
        if isinstance(claim.candidate, RemoteObjectArm):
            claim.candidate.release()
        if self.out_dir is not None:
            from ..evalx.l2.isolation import write_private
            from .verifier import _jd
            write_private(self.out_dir / f"{claim.claim_id}.json",
                          json.dumps(res, indent=1, sort_keys=True, default=_jd).encode(), self.learner_roots)
            res["evidence_path"] = str(self.out_dir / f"{claim.claim_id}.json")
        return res

    def evict(self, tags: tuple) -> int:
        """Drop cached episodes of a scored candidate (its key tag, and its contingency-shuffled replay
        'replay/<name>/...'), keeping the frozen-control and chance-control episodes that later claim checkpoints
        reuse. Returns the count."""
        drop = [k for k in self._ep if any(str(k[0]) == t or str(k[0]).startswith(f"replay/{t}/") for t in tags)]
        for k in drop:
            del self._ep[k]
        return len(drop)


def comparable(res: dict) -> dict:
    """A verification result without its run-specific fields (wall time, evidence path, transport block), for the
    bit-equivalence comparison of the in-process and separate-process paths."""
    r = json.loads(json.dumps(res, sort_keys=True, default=_jd_any))
    for k in ("wall_s", "evidence_path", "transport"):
        r.pop(k, None)
    return r


def _jd_any(o):
    from .verifier import _jd
    return _jd(o)
