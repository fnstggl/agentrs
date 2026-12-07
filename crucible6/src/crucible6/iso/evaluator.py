"""The evaluator role: sealed salt and seed sets under its own uid (ISOLATION_DESIGN.md section 2; D6-13).

Run inside the evaluator jail by the launcher (`serve(ctl, e_fd, salt_dir)`). Its private directory - the salt
directory, mode 0700, owned by the evaluator's uid - holds `salt` (32 random bytes, created on first use),
`issued.json` (what was issued: alias -> requested seed, seed actually used, the agent-order seed handed out) and
nothing else. Neither the simulator nor a learner can read it (other uids; Landlock grants it to no other role).

E-channel request (from the simulator): ``pool`` {set, n, cfg}. The evaluator derives the sealed world seeds
(``seed_i = int(sha256(salt | set | i)[:8]) >> 2``, 62 bits), builds the admitted world pool itself
(crucible6.env.pool.WorldPool, the generator's deterministic seed walk included) and sends the simulator only the
arrays: every world's params and initial state, with aliases ("<set>-<i>") instead of seeds. The one param that is a
seed - ``seed``, which the step uses for the per-tick agent order - is replaced by an order seed derived from the
salt under a separate label, so the simulator never holds a generator seed of a sealed world. Control requests
(orchestrator): ``init`` (returns the salt commitment sha256(salt) and the uid), ``status``, ``close``.

The science tester (E11/v5 C17; contract v4 6.2-6.6; rulings N5, N6, N14) runs here, evaluator-only:
- ``science_freeze`` {K, claims: [{author, tick, words}]}: builds the claim ledger and freezes it into the salt
  directory (`claims.json`). The commitment comes before any test;
- ``science_test`` {family, n_worlds, T, mix, N, learner_roots, results_path?}: refuses an unfrozen ledger. It
  re-hashes the committed file and refuses it if it no longer equals the frozen ledger. It then builds its sealed
  worlds from salt-derived seeds (their seeds never leave this process) and runs the tester. Results go to
  `science.json` in the salt directory: never to the simulator, a world or a learner (N14). The tester refuses a
  results path under a learner root.
  Every path the process opens, lists, scans, globs or maps during the test is logged by an audit hook and reported
  to the orchestrator. The kernel-level guarantee is the evaluator's Landlock read set, which holds no learner
  directory.
The orchestrator receives only digests and the audit log. Verdicts stay in the salt directory.

Availability and intake (E11/v6):
- The control thread answers `status` itself, even while a freeze or test runs on the main thread.
- A test runs under a CPU-time cap (`cpu_cap_s`, ITIMER_PROF); beyond it, it is refused with a cap: time error.
- Learner-authored claims are bounded at intake per author: at most MAX_CLAIMS_PER_AUTHOR claims and
  MAX_WORDS_PER_AUTHOR words. Claims past either limit are refused before the ledger, so one author cannot grow it
  without bound. Every other claim enters the ledger. WS-N's decoder marks over-long or invalid programs MALFORMED
  (C6-SCI-1), and any other decoder failure is recorded as a rejected entry (per-claim isolation). One learner can no
  longer abort the freeze.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import threading

import numpy as np

from crucible6_client import frames

MAX_IN = 1 << 20
MAX_CLAIMS_PER_AUTHOR = 4096
MAX_WORDS_PER_AUTHOR = 1 << 20           # words of claim data one author may put into the ledger


def _seed(salt: bytes, label: str, i: int) -> int:
    return int.from_bytes(hashlib.sha256(salt + f"|{label}|{int(i)}".encode()).digest()[:8], "little") >> 2


class _Evaluator:
    def __init__(self, salt_dir: str, e_fd: int):
        self.dir = salt_dir
        path = os.path.join(salt_dir, "salt")
        if not os.path.exists(path):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(secrets.token_bytes(32))
        with open(path, "rb") as fh:
            self.salt = fh.read()
        self.sock = socket.socket(fileno=e_fd) if e_fd is not None and e_fd >= 0 else None
        self.issued: list = []
        self.ledger = None                      # the science claim ledger (C17), frozen before any test
        self.audit = {"on": False, "events": []}
        self.headers: list = []                 # every header sent to the simulator (E11.C5 audit)
        self.lock = threading.Lock()

    def pool(self, h: dict) -> tuple[dict, dict]:
        from crucible6.config import WorldConfig
        from crucible6.env.pool import WorldPool
        cfg = WorldConfig.from_json(h["cfg"])
        name, n = str(h["set"]), int(h["n"])
        if not (1 <= n <= 64) or not name.isidentifier():
            raise ValueError("a sealed set is an identifier and 1..64 worlds")
        seeds = [_seed(self.salt, f"world|{name}", i) for i in range(n)]
        pool = WorldPool.build(cfg, seeds, workers=1)
        arrays, aliases = {}, []
        for i, (p, s) in enumerate(zip(pool.params, pool.states)):
            p = dict(p)
            order_seed = np.uint32(_seed(self.salt, f"order|{name}", i) & 0xFFFFFFFF)
            p["seed"] = np.asarray(order_seed, dtype=p["seed"].dtype)
            arrays.update({f"p{i}/{k}": np.asarray(v) for k, v in p.items()})
            arrays.update({f"s{i}/{k}": np.asarray(v) for k, v in s.items()})
            alias = f"{name}-{i}"
            aliases.append(alias)
            self.issued.append({"alias": alias, "seed_requested": seeds[i], "seed_used": pool.summaries[i]["seed_used"],
                                "order_seed": int(order_seed)})
        with open(os.path.join(self.dir, "issued.json"), "w") as fh:
            json.dump(self.issued, fh)
        header = {"op": "pool", "ok": True, "n": n, "aliases": aliases,
                  "param_keys": list(pool.params[0].keys()), "state_keys": list(pool.states[0].keys())}
        return header, arrays

    def serve_channel(self) -> None:
        while self.sock is not None:
            try:
                h, _ = frames.recv(self.sock, MAX_IN)
            except (frames.FrameError, OSError):
                return
            try:
                if h["op"] != "pool":
                    raise ValueError(f"unknown evaluator operation {h['op'][:40]!r}")
                header, arrays = self.pool(h)
            except Exception as e:  # noqa: BLE001
                header, arrays = {"op": "error", "ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}, None
            with self.lock:
                self.headers.append(json.dumps(header, sort_keys=True))
            frames.send(self.sock, header, arrays)


    # ---------------------------------------------------------------- the science tester (E11/v5 C17)
    def _audit_hook(self, event, args):
        if self.audit["on"] and event in AUDIT_EVENTS and args:
            a = args[0]
            if isinstance(a, (str, bytes, os.PathLike)):
                p = os.fsdecode(a)
                self.audit["events"].append([event, os.path.realpath(p) if not p.startswith("<") else p])
            elif isinstance(a, int):
                self.audit["events"].append([event, f"<fd {a}>"])

    def science_freeze(self, req: dict) -> dict:
        from crucible6.evalx.science import ClaimLedger
        led = ClaimLedger(int(req["K"]))
        per_author: dict = {}
        refused, n_bad = [], 0
        for i, c in enumerate(req["claims"]):
            c = c if isinstance(c, dict) else {"author": "?", "tick": -1, "words": None, "raw": repr(c)[:200]}
            author, tick = str(c.get("author", "?"))[:64], c.get("tick", -1)
            words = c.get("words") or []
            n_words = len(words) if isinstance(words, (list, tuple)) else 0
            used = per_author.setdefault(author, [0, 0])
            # outer bounds (E11/v6 C20): refused before the ledger, so one author cannot grow it without bound
            if used[0] >= MAX_CLAIMS_PER_AUTHOR:
                refused.append({"i": i, "author": author, "reason": "claims_per_author"})
                continue
            if used[1] + n_words > MAX_WORDS_PER_AUTHOR:
                refused.append({"i": i, "author": author, "reason": "author_words"})
                continue
            used[0] += 1
            used[1] += n_words
            try:                                        # per-claim isolation (WS-N, C6-SCI-1): one bad claim is
                led.add(author, int(c["tick"]), words=[int(w) & 0xFFFFFFFF for w in words])   # recorded rejected
            except Exception as e:                      # noqa: BLE001 - learner-authored content
                n_bad += 1
                refused.append({"i": i, "author": author, "reason": f"decode:{type(e).__name__}"})
                led.add_rejected(author, tick, f"rejected at intake ({type(e).__name__})", raw=repr(c)[:4096])
        man = led.freeze(os.path.join(self.dir, "claims.json"))
        with open(os.path.join(self.dir, "claims.json"), "rb") as fh:
            self.ledger_file_sha256 = hashlib.sha256(fh.read()).hexdigest()   # the committed bytes, held in memory
        self.ledger = led
        return {"ok": True, "ledger_sha256": man["ledger_sha256"], "file_sha256": self.ledger_file_sha256,
                "n": man["n_claims"], "refused_at_intake": refused, "n_rejected_at_intake": n_bad,
                "n_malformed": sum(1 for r in man["claims"] if r["status"] == "MALFORMED")}

    def science_test(self, req: dict) -> dict:
        import sys
        from crucible6 import gen
        from crucible6.evalx.science import Tester, Thresholds, WorldBank
        from crucible6.evalx.science.sources import relayout
        from crucible6.evalx.science.tester import verdicts_digest
        from crucible6.gen.families4 import family_config
        if self.ledger is None or self.ledger.frozen_sha256 is None:
            return {"ok": False, "error": "LedgerError: freeze the ledger before testing (claims are committed by "
                                          "hash first)"}
        with open(os.path.join(self.dir, "claims.json"), "rb") as fh:
            raw = fh.read()
        man = json.loads(raw)
        body = json.dumps(man.get("claims"), sort_keys=True, separators=(",", ":"))
        if hashlib.sha256(raw).hexdigest() != self.ledger_file_sha256 or \
                hashlib.sha256(body.encode()).hexdigest() != self.ledger.frozen_sha256 or \
                man.get("ledger_sha256") != self.ledger.frozen_sha256:
            return {"ok": False, "error": "LedgerError: the committed ledger changed after it was frozen"}
        family, n, T = str(req.get("family", "M4-thermal")), int(req.get("n_worlds", 2)), int(req.get("T", 48))
        cfg = family_config(family)
        K = cfg.chemistry.n_species
        if K != self.ledger.K:
            return {"ok": False, "error": f"the claims use K = {self.ledger.K}, the family has K = {K}"}
        s31 = lambda label, i: _seed(self.salt, label, i) & 0x7FFFFFFF          # noqa: E731 (generator seeds: 31 bits)
        law = gen.generate(cfg, s31(f"science|{family}|law", 0))
        worlds = [(cfg,) + relayout(cfg, law, s31(f"science|{family}|layout", i)) for i in range(n)]
        bank = WorldBank(worlds, T=T, keep_every=8).run()
        th = Thresholds(N=int(req.get("N", 256)))
        # C6-SCI-3 (D6-55, D6-62): the endpoint's default natural-only mix is DESCRIPTIVE (no natural test exists).
        # E11's C17 / C20 send natural 128 + constructed 128: a registered e9 mix, whose pooled headline is unchanged
        # and carries the C6-SCI-3 caveat. These verdicts serve E11's isolation checks, never as scientific evidence.
        tester = Tester(K, {"natural": bank}, constructed_bank=bank, mix=req.get("mix") or {"natural": th.N},
                        mode="e9", thresholds=th, seed=s31("science|tester", 0),
                        learner_roots=list(req.get("learner_roots") or []))
        results = str(req.get("results_path") or os.path.join(self.dir, "science.json"))
        if not self.audit.get("installed"):
            sys.addaudithook(self._audit_hook)
            self.audit["installed"] = True
        self.audit["events"], self.audit["on"] = [], True
        try:
            report = tester.test(self.ledger, {}, results_path=results)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        finally:
            self.audit["on"] = False
        roots = [os.path.realpath(r) for r in (req.get("learner_roots") or [])]
        events = self.audit["events"]
        under = [e for e in events if any(e[1] == r or e[1].startswith(r.rstrip("/") + "/") for r in roots)]
        return {"ok": True, "ledger_sha256": report["ledger_sha256"], "verdicts_digest": verdicts_digest(report),
                "n_claims": len(report["claims"]), "returned_to_agents": bool(report["returned_to_agents"]),
                "results_path": results, "sealed_worlds": n, "audit_events": len(events),
                "audit_paths": sorted({e[1] for e in events})[:400], "audit_under_learner_roots": under}


AUDIT_EVENTS = ("open", "os.listdir", "os.scandir", "glob.glob", "glob.glob/2", "mmap.__new__", "os.chdir",
                "shutil.copyfile", "shutil.copytree", "os.rename", "os.remove")


class _Timeout(BaseException):
    pass


def _on_prof(signum, frame):
    raise _Timeout()


def serve(ctl, e_fd: int = -1, salt_dir: str = ".") -> None:
    import queue
    import signal
    import time
    signal.signal(signal.SIGPROF, _on_prof)
    ev = _Evaluator(salt_dir, e_fd)
    t = threading.Thread(target=ev.serve_channel, daemon=True, name="e-channel")
    t.start()
    lock = threading.Lock()
    busy = {"op": None, "since": None}
    work: queue.Queue = queue.Queue(maxsize=16)

    def reply(obj):
        with lock:
            ctl.send(obj)

    def control():
        while True:
            req = ctl.recv()
            if req is None or req.get("op") == "close":
                work.put(req)
                return
            if req.get("op") == "status":                 # answered here, even while a test runs
                with ev.lock:
                    reply({"ok": True, "issued": len(ev.issued), "headers": list(ev.headers), "busy": busy["op"],
                           "busy_s": None if busy["since"] is None else round(time.time() - busy["since"], 3)})
                continue
            try:
                work.put(req, timeout=5)
            except queue.Full:
                reply({"ok": False, "error": "busy: too many pending requests"})
    reply({"ok": True, "serving": "evaluator", "pid": os.getpid(), "uid": os.getuid(),
           "commitment": hashlib.sha256(ev.salt).hexdigest()})
    threading.Thread(target=control, daemon=True, name="control").start()
    while True:
        req = work.get()
        if req is None or req.get("op") == "close":
            if req is not None:
                reply({"ok": True})
            return
        op = req.get("op")
        if op not in ("science_freeze", "science_test"):
            reply({"ok": False, "error": f"unknown evaluator request {op!r}"})
            continue
        busy.update(op=op, since=time.time())
        cap = float(req.get("cpu_cap_s", 1800.0))
        signal.setitimer(signal.ITIMER_PROF, cap)
        try:
            out = ev.science_freeze(req) if op == "science_freeze" else ev.science_test(req)
        except _Timeout:
            ev.audit["on"] = False
            out = {"ok": False, "error": f"cap: time ({cap} s of CPU)"}
        except Exception as e:  # noqa: BLE001
            out = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
            busy.update(op=None, since=None)
        reply(out)
