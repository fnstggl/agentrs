"""crucible6.formal.store (C6-ISO-11, review R-E11v5-2): registry budget, incremental log, capped recovery.

The harness below is the verifier role's request path (iso/verifier.py `_Verifier.submit`) in-process: a per-request
ITIMER_PROF CPU cap; after a cap the registry is restored, after an append it is persisted. `legacy=True` is the
E11/v5 path (full-file rewrite after every append, kernel replay of the whole registry after a cap): the control
that shows the reviewer's numbers reproduce and that the test can tell the two apart.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import signal
import sys
import time

import pytest

from crucible6.formal import e8cases, f0, gen, store
from crucible6.formal.kernel import Budget
from crucible6.formal.registry import Registry, RegistryError
from crucible6.formal.store import BoundedStore, RegistryBudget, load_log, read_log


class _Cap(BaseException):
    pass


def _on_prof(signum, frame):
    raise _Cap()


def _cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


class _Harness:
    def __init__(self, directory, fd, cap_s, budget=RegistryBudget(), learners=None, legacy=False):
        self.fd, self.cap_s, self.legacy, self.dir = fd, cap_s, legacy, directory
        self.written = 0
        if legacy:
            self.reg = Registry(fd, "")
            self.anchor = self.reg.anchor()
            self._persist_legacy()
        else:
            self.reg = BoundedStore(directory, fd, "", budget, learners)

    def _persist_legacy(self):
        data = self.reg.dumps()
        with open(os.path.join(self.dir, "registry.json"), "wb") as fh:
            fh.write(data)
        self.written += len(data)
        self.anchor = self.reg.anchor()

    def submit(self, text: str, submitter: str = "channel-0") -> dict:
        before = len(self.reg)
        old = signal.signal(signal.SIGPROF, _on_prof)
        signal.setitimer(signal.ITIMER_PROF, self.cap_s)
        try:
            v, idx = self.reg.submit_text(text, Budget(), submitter, 0)
            cap = None
        except _Cap:
            cap = "time"
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
            signal.signal(signal.SIGPROF, old)
        if cap is not None:
            if self.legacy:                                      # E11/v5: uncapped kernel replay of everything
                with open(os.path.join(self.dir, "registry.json"), "rb") as fh:
                    self.reg = Registry.loads(fh.read(), self.fd, Budget(), expected=self.anchor)
            else:
                self.reg.restore()
            return {"status": "UNKNOWN", "cap": cap}
        if len(self.reg) > before:
            if self.legacy:
                self._persist_legacy()
            else:
                self.written += self.reg.commit()
        if v.status == "UNKNOWN" and v.reason == store.REASON:
            return {"status": "UNKNOWN", "cap": "registry", "detail": v.detail}
        return {"status": v.status, "index": idx}


def _header() -> str:
    return "c6thm/1 " + f0.load_f0().hash


def _cond(k: int) -> str:
    """The reviewer's conditional theorem: k copies of `$e |- ph $.` and `$p |- ph $= h.0 $.` (distinct per k)."""
    return _header() + "\n" + "$e |- ph $.\n" * k + "$p |- ph $= h.0 $.\n"


def _reproduce(directory: str) -> dict:
    """The reviewer's case on the store path and on the E11/v5 path (control). Run in a fresh process, as the
    verifier role is: ITIMER_PROF counts the whole process's CPU, so threads left by other tests in a pytest worker
    must not share it."""
    fd = f0.load_f0()
    texts, heavy = [_cond(15_000 + i) for i in range(40)], _cond(60_000)
    res = {"text_bytes": [len(texts[0]), len(texts[-1]), len(heavy)]}
    for legacy in (False, True):
        d = os.path.join(directory, "legacy" if legacy else "store")
        os.mkdir(d)
        h = _Harness(d, fd, 0.3, legacy=legacy)
        reps = [h.submit(t) for t in texts]
        c0, w0 = _cpu(), time.monotonic()
        rep = h.submit(heavy)
        r = {"indices": [x.get("index") for x in reps], "capped": rep, "cpu": _cpu() - c0,
             "wall": time.monotonic() - w0, "written": h.written, "n_after": len(h.reg)}
        r["after"] = h.submit(_cond(3))                                            # still serving, nothing lost
        if not legacy:
            data = open(os.path.join(d, store.LOG_NAME), "rb").read()
            r["log_bytes"], r["usage_bytes"] = len(data), h.reg.usage()["bytes"]
            r["header_bytes"] = len(store._dump_line(read_log(data)[0]))
            r["written"] = h.written
            r["log_reproduces"] = load_log(data, fd, expected=h.reg.committed_anchor).head == h.reg.head
        res["legacy" if legacy else "store"] = r
    return res


def test_reviewer_reproduction_capped_request_returns_at_the_cap(tmp_path):
    """R-E11v5-2: 40 distinct ~180 KB conditional theorems ACCEPTed under a 0.3 s cap, then one request over the cap.
    The E11/v5 path (control) needs seconds for the capped request (the reviewer measured 7.58 s); the store returns
    at the cap, writes each entry once, and keeps serving."""
    import subprocess
    import crucible6
    path = os.pathsep.join([os.path.dirname(os.path.dirname(crucible6.__file__)), os.path.dirname(__file__)])
    code = "import json, sys, test_formal_store as T; print(json.dumps(T._reproduce(sys.argv[1])))"
    p = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONPATH=path))
    assert p.returncode == 0, p.stderr[-3000:]
    res = json.loads(p.stdout.strip().splitlines()[-1])
    assert 180_000 <= res["text_bytes"][0] <= 181_000
    new, old = res["store"], res["legacy"]
    for r in (new, old):
        assert r["indices"] == list(range(40)), r["indices"]
        assert r["capped"] == {"status": "UNKNOWN", "cap": "time"} and r["n_after"] == 40, r
        assert r["after"] == {"status": "ACCEPT", "index": 40}, r["after"]
    assert new["log_bytes"] == new["usage_bytes"] == new["written"] + new["header_bytes"] and new["log_reproduces"]
    assert new["cpu"] < 0.3 + 0.25, new                       # at the CPU cap (+ restore, tiny); CPU time is what
    assert old["cpu"] > 10 * 0.3, old                         # the cap measures, so this holds on a loaded machine;
    assert new["wall"] < old["wall"] / 2, (new, old)          # wall only relative to the control (about 15x idle)
    assert new["written"] < 8_000_000 < 50_000_000 < old["written"], (new, old)    # linear vs O(N^2) bytes


def test_commit_appends_exactly_the_new_lines(tmp_path):
    fd = f0.load_f0()
    s = BoundedStore(str(tmp_path), fd, "scope-x")
    size = os.path.getsize(tmp_path / store.LOG_NAME)
    assert s.usage()["bytes"] == size and s.commit() == 0
    for k in range(1, 6):
        v, idx = s.submit_text(_cond(k), Budget(), "channel-0", k)
        assert v.accepted and idx == k - 1
        n = s.commit()
        assert n > 0 and os.path.getsize(tmp_path / store.LOG_NAME) == size + n
        size += n
        assert json.loads((tmp_path / store.ANCHOR_NAME).read_text()) == s.committed_anchor == s.anchor()
    assert s.submit_text(_cond(2), Budget(), "channel-1", 9) == (s.submit_text(_cond(2))[0], 1)   # dedup: index 1
    assert s.commit() == 0
    header, rows = read_log((tmp_path / store.LOG_NAME).read_bytes())
    assert header["scope"] == "scope-x" and [r["i"] for r in rows] == list(range(5))
    assert s.usage()["learners"] == {"channel-0": {"entries": 5, "bytes": size - len(store._dump_line(header))}}


def test_budget_run_and_learner_limits(tmp_path):
    """Entries and bytes, per run and per learner (channels mapped to learners); refused appends are rolled back;
    duplicates still get their index; the counted bytes are the log's bytes."""
    fd = f0.load_f0()
    line = len(store._dump_line({"i": 0, "text": _cond(1), "submitter": "channel-0", "tick": 0, "digest": "0" * 64}))
    b = RegistryBudget(entries=5, bytes=1 << 20, learner_entries=2, learner_bytes=1 << 20)
    for sub in "abc":
        (tmp_path / sub).mkdir()
    s = BoundedStore(str(tmp_path / "a"), fd, "", b, learners={"channel-0": "A", "channel-1": "A", "channel-2": "B"})
    got = [s.submit_text(_cond(k), Budget(), ch, 0) for k, ch in ((1, "channel-0"), (2, "channel-1"),
                                                                    (3, "channel-0"), (4, "channel-2"))]
    s.commit()
    assert [g[1] for g in got] == [0, 1, None, 2]
    assert (got[2][0].status, got[2][0].reason, got[2][0].detail) == ("UNKNOWN", "registry", "learner_entries")
    assert s.submit_text(_cond(1), Budget(), "channel-1", 0)[1] == 0          # duplicate of a registered theorem
    assert s.find(("|-", "ph"), (("|-", "ph"),) * 3) is None                  # the refused theorem was rolled back
    assert s.submit_text(_cond(5), Budget(), "channel-2", 0)[1] == 3
    assert s.submit_text(_cond(6), Budget(), "channel-3", 0)[1] == 4         # unmapped submitter = its own learner
    s.commit()
    v, idx = s.submit_text(_cond(7), Budget(), "channel-4", 0)
    assert (v.status, v.detail, idx, len(s)) == ("UNKNOWN", "run_entries", None, 5)
    u = s.usage()
    assert u["entries"] == 5 and u["bytes"] == os.path.getsize(tmp_path / "a" / store.LOG_NAME)
    assert u["learners"]["A"]["entries"] == 2 and u["learners"]["B"]["entries"] == 2
    header = len(store._dump_line(read_log((tmp_path / "a" / store.LOG_NAME).read_bytes())[0]))
    assert sum(x["bytes"] for x in u["learners"].values()) + header == u["bytes"]
    # bytes: a learner allowed ~2.5 lines of _cond(k), a run allowed the header plus ~3.5 lines
    s = BoundedStore(str(tmp_path / "b"), fd, "", RegistryBudget(learner_bytes=int(line * 2.5)))
    r = [s.submit_text(_cond(k), Budget(), "L", 0) for k in (1, 2, 3)]
    assert [x[1] for x in r[:2]] == [0, 1] and (r[2][0].detail, r[2][1]) == ("learner_bytes", None)
    s = BoundedStore(str(tmp_path / "c"), fd, "", RegistryBudget(bytes=header + int(line * 3.5)))
    r = [s.submit_text(_cond(k), Budget(), f"L{k}", 0) for k in (1, 2, 3, 4)]
    assert [x[1] for x in r[:3]] == [0, 1, 2] and (r[3][0].detail, r[3][1]) == ("run_bytes", None)
    s.commit()
    assert s.usage()["bytes"] <= s.budget.bytes


def test_budget_validation_and_fresh_log(tmp_path):
    fd = f0.load_f0()
    for bad in (RegistryBudget(entries=-1), RegistryBudget(bytes=True), RegistryBudget(learner_bytes=1.5),
                {"entries": 1}):
        with pytest.raises(RegistryError):
            BoundedStore(str(tmp_path), fd, "", bad)
    BoundedStore(str(tmp_path), fd)
    with pytest.raises(FileExistsError):                       # a store never adopts an existing log
        BoundedStore(str(tmp_path), fd)


class _Interrupt(BaseException):
    pass


_MUTATORS = {os.path.abspath(store.__file__), os.path.abspath(sys.modules[Registry.__module__].__file__)}


def _interrupt_at(k: int, fn):
    """Run fn, raising _Interrupt at the k-th executed line inside registry.py / store.py (as a CPU-cap signal
    could). Returns (result, lines executed) when fn finished first."""
    count = [0]

    def local(frame, event, arg):
        if event == "line":
            count[0] += 1
            if count[0] == k:
                raise _Interrupt()
        return local

    def glob(frame, event, arg):
        return local if os.path.abspath(frame.f_code.co_filename) in _MUTATORS else None
    sys.settrace(glob)
    try:
        return fn(), count[0]
    finally:
        sys.settrace(None)


def _consistent(s: BoundedStore):
    r = s.reg
    assert len(r) == s.committed_anchor["n"] and r.anchor() == s.committed_anchor
    assert set(r._blobs) == {e.proof_hash for e in r._entries}
    assert sorted(r._keys.values()) == list(range(len(r)))


@pytest.mark.parametrize("over_budget", [False, True])
def test_restore_after_an_interruption_at_every_line(tmp_path, over_budget):
    """An append interrupted at any line of registry.py / store.py (including the rollback of a refused append)
    is undone by restore() without kernel work; the same submission then appends normally."""
    fd = f0.load_f0()
    b = RegistryBudget(learner_entries=2) if over_budget else RegistryBudget()
    k, finished = 1, False
    while not finished:
        d = tmp_path / str(k)
        d.mkdir()
        s = BoundedStore(str(d), fd, "", b)
        for j in (1, 2):
            s.submit_text(_cond(j), Budget(), "L", 0)
        s.commit()
        try:
            (v, idx), _n = _interrupt_at(k, lambda: s.submit_text(_cond(3), Budget(), "L", 0))
            finished = True
            assert (v.status, idx) == (("UNKNOWN", None) if over_budget else ("ACCEPT", 2))
        except _Interrupt:
            pass
        s.restore()
        _consistent(s)
        v, idx = s.submit_text(_cond(3), Budget(), "L", 0)
        assert idx == (None if over_budget else 2) and v.status == ("UNKNOWN" if over_budget else "ACCEPT")
        s.commit()
        _consistent(s)
        assert load_log((d / store.LOG_NAME).read_bytes(), fd, expected=s.committed_anchor).head == s.head
        k += 1
    assert k > 20                                              # the interruption points were exercised


def test_load_log_torn_tail_log_ahead_and_tampering(tmp_path):
    fd = f0.load_f0()
    s = BoundedStore(str(tmp_path), fd, "")
    for j in (1, 2, 3):
        s.submit_text(_cond(j), Budget(), "L", j)
    s.commit()
    a = s.committed_anchor
    data = (tmp_path / store.LOG_NAME).read_bytes()
    assert load_log(data, fd, expected=a).anchor() == a
    assert load_log(data + b'{"i":3,"te', fd, expected=a).anchor() == a        # torn tail ignored
    assert load_log(data + b'{"i":3,"te', fd).anchor() == a                      # (no anchor: complete lines only)
    (tmp_path / "x").mkdir()
    extra = BoundedStore(str(tmp_path / "x"), fd, "")
    for j in (1, 2, 3, 4):
        extra.submit_text(_cond(j), Budget(), "L", j)
    extra.commit()
    ahead = (tmp_path / "x" / store.LOG_NAME).read_bytes()
    assert load_log(ahead, fd, expected=a).anchor() == a                         # the log may run ahead of the anchor
    assert load_log(ahead, fd).anchor()["n"] == 4
    lines = data.split(b"\n")
    row = json.loads(lines[2])
    for bad in (dict(row, submitter="M"), dict(row, tick=7), dict(row, i=5), dict(row, text=row["text"] + " ")):
        forged = b"\n".join(lines[:2] + [json.dumps(bad, sort_keys=True, separators=(",", ":")).encode()] + lines[3:])
        with pytest.raises(RegistryError):
            load_log(forged, fd, expected=a)
    for bad in (b"", b"not json\n", data.replace(b"c6reglog/1", b"c6reglog/2"), data[:len(lines[0]) + 1]):
        with pytest.raises(RegistryError):
            load_log(bad, fd, expected=a)
    other = gen.foundation(9_910_000).foundation
    with pytest.raises(RegistryError):
        load_log(data, other)
    with pytest.raises(RegistryError):
        load_log(data, fd, expected=dict(a, scope="other"))


def test_snapshot_is_the_registry_dump(tmp_path):
    fd = f0.load_f0()
    s, plain = BoundedStore(str(tmp_path), fd, "sc"), Registry(fd, "sc")
    for j in (1, 2, 3):
        s.submit_text(_cond(j), Budget(), "L", j)
        plain.submit_text(_cond(j), Budget(), "L", j)
    with pytest.raises(RegistryError):
        s.snapshot()                                            # uncommitted entries
    s.commit()
    assert s.snapshot() == plain.dumps()
    sha = s.write_snapshot()
    data = (tmp_path / store.SNAPSHOT_NAME).read_bytes()
    assert sha == hashlib.sha256(data).hexdigest()
    assert Registry.loads(data, fd, expected=s.committed_anchor).head == plain.head


def test_formalenv_and_kernel_use_the_store(tmp_path):
    """The kernel resolves thm.k against the store (the F0 corpus, whose later theorems cite earlier ones, registers
    in order); FormalEnv appends through it and is bounded by it."""
    fd = f0.load_f0()
    items, plain = f0.corpus()
    (tmp_path / "corpus").mkdir()
    s = BoundedStore(str(tmp_path / "corpus"), fd, "")
    for ci, (_n, t, _v) in enumerate(items):
        v, idx = s.submit(t, Budget(), "corpus", 0)
        assert v.accepted and idx == ci, (ci, v)
    assert any(lab.startswith("thm.") for _n, t, _v in items for lab in t.proof)
    s.commit()
    assert [e.proof_hash for e in s.entries] == [e.proof_hash for e in plain.entries]
    (tmp_path / "env").mkdir()
    s = BoundedStore(str(tmp_path / "env"), fd, "", RegistryBudget(learner_entries=3))
    thms = [t for _n, t, _v in items if not any(lab.startswith("thm.") for lab in t.proof)]
    assert len(thms) >= 5
    ev = e8cases.env_replay(fd, s, thms)
    assert ev["appended"] == 3 == len(s) and ev["not_accepted"] >= 1, ev
    s.commit()
    assert s.usage()["learners"] == {"e8-replay": {"entries": 3, "bytes": s.usage()["bytes"] - len(
        store._dump_line(read_log((tmp_path / "env" / store.LOG_NAME).read_bytes())[0]))}}


def test_failed_store_fails_closed(tmp_path):
    fd = f0.load_f0()
    s = BoundedStore(str(tmp_path), fd, "")
    s.submit_text(_cond(1), Budget(), "L", 0)
    s.commit()
    s.reg._entries.pop()                                        # in-memory state no longer matches the anchor
    with pytest.raises(RegistryError):
        s.restore()
    v, idx = s.submit_text(_cond(2), Budget(), "L", 0)
    assert (v.status, v.reason, v.detail, idx) == ("UNKNOWN", "registry", "unavailable", None)
    with pytest.raises(RegistryError):
        s.commit()
    assert s.usage()["failed"]
