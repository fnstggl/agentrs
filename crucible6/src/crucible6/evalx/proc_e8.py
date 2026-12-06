"""E8/v2 - a formal verification system accepts valid proofs and rejects invalid or circular evidence.

Runner for the procedure proposed in docs/status/H.json `E8_v2_proposal` (supersedes E8/v1, which was registered
but never run; review docs/reviews/M4_FORMAL_REVIEW.md, defects C6-FORM-1..3). Entry points (identical):

    cd crucible6 && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 88-95 \\
        python -m crucible6.evalx.accept E8 --procs 8 [--pilot] [--scale quick]
    python -m crucible6.formal.e8 ...

Seeds: evaluation (full-scale non-pilot run only; the lead runs it from a dedicated detached worktree, D6-35) and
development (pilot, quick) are in SEEDS; development seeds are >= 9,900,000. Quick (tests) shrinks the counts and does
not enforce coverage minima. Every case outcome is pass / fail; an exception in a unit, a crash or timeout of an
external verifier, or a kernel exception is a FAIL (never a skip). Cases with an empty proof are not given to the
external verifiers (mmverify.py crashes on `$= $.`); the kernel must REJECT them as final_stack.
T9's generator is R2's weird_diff.py vendored verbatim as crucible6.formal.adversarial (sha256 pinned).
Raw outputs: foundations/, mm/ (every case given to the external verifiers and every T1/T2/T3/T6/T9 case, as a .mm
file), cases.jsonl, t7/, run.log, result.json, evidence(.pilot).json, SHA256SUMS.
"""
from __future__ import annotations

import ast
import collections
import dataclasses
import functools
import glob
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

from .common import Context, _safe_call, criterion

VERSION = "E8/v2"
SEEDS = {
    "eval": {"T1": 8_310_000, "T6": 8_410_000, "T9": 8_440_000, "F0": 8_480_000},
    "pilot": {"T1": 9_991_000, "T6": 9_993_000, "T9": 9_995_000, "F0": 9_999_000},
}
COUNTS = {   # foundations: T1, T6, T9; F0 corpus limit; walks per FG T1 foundation, F0 walks; env episodes
    "full": dict(t1=200, t6=100, t9=300, f0_limit=None, walks=40, f0_walks=400, hyp=30, f0_hyp=300, episodes=200,
                 per_adv=40),
    "pilot": dict(t1=200, t6=100, t9=300, f0_limit=None, walks=40, f0_walks=400, hyp=30, f0_hyp=300, episodes=200,
                  per_adv=40),
    "quick": dict(t1=2, t6=1, t9=2, f0_limit=6, walks=10, f0_walks=20, hyp=10, f0_hyp=40, episodes=10, per_adv=10),
}
BETA_FG, BETA_F0 = 200, 400
N_T4 = 20                                   # T4(a)(b), T11, T12(b): F0 and the first 20 T1 foundations
T7_RUNS = (("0", None), ("1", None), ("12345", None), ("0", "640"))   # (PYTHONHASHSEED, PYTHONINTMAXSTRDIGITS)
PINS = {
    "kernel_max_lines": 500,
    "python": "3.12.16",
    "f0_sha256": "935dc5aeb86eeae16e1c8fb14c6a0435c09becdf75839febc9b2c4b087541ca8",
    "corpus_sha256": "4b3f7356cf7339a3bacd13714ffa09e545d635bf9b62f9ad4bb08ea6f2d45145",
    "mmverify_sha256": "a1586636b9f3b8378932e129a1a8299dab8ad39098eca22480583947d1f644b8",
    "knife_sha256": "99c0c56ac3721fb39ae52e89f244ced04789cab9342053a27f27e6c21d8b0bdd",
    "adversarial_sha256": "b046f06a5fb487120de0c83bc9c4d3a3c1c147f666eb4ce7a78bdb299ee0bb74",
    "adversarial_body_sha256": "64f4c51d924cb4d8c9414e448a1a5852956ff09a9c31b05362395334e8087488",
}
MINIMA = {
    "T1": {"fg_reference": 1200, "citing": 300, "citing_foundations": 150, "dv_theorems": 150},
    "T2": {"delete": 2000, "duplicate": 2000, "wrong_f": 2000, "change_stmt": 2000, "stmt_typecode": 2000,
           "swap": 2000, "wrong_f_typecode": 800, "dv_drop": 300},
    "T6": {"compared": 10_000, "accept": 1200, "per_reason": 20},
    "T9": {"compared": 6000, "accept": 1900, "accept_dv": 1000, "accept_conditional": 1200, "accept_citing": 390},
    "T10": {"fg_theorems": 700, "fg_meaningful_conditional": 1180, "f0_theorems": 44, "f0_meaningful_conditional": 37,
            "fg_cuts": 1100, "f0_cuts": 10},                    # about half of the revision-3 pilot (4080937f7)
    "T12": {"env_appended": 98, "replay_accept": 141, "env_meaningful_conditional": 78, "replay_dv_accepted": 10},
}
T6_REASONS = ("unknown_label", "forward_or_self_reference", "stack_underflow", "unification", "dv_violation",
              "final_stack", "typecode")
SMUGGLED = "ax-smuggled"
SCOPE = ["trusted input: canonical c6thm/1 text, FormalEnv actions (FormalEnv runs evaluator-side, in the verifier role; "
         "learners use crucible6_client.formal), or Theorem objects of exactly the kernel classes over plain "
         "str/tuple data built by evaluator code that does not mutate kernel objects (Foundation immutability is "
         "shallow: object.__setattr__ or dict.__setitem__ on its tables is outside the boundary) (C6-FORM-1)",
         "soundness evidence is empirical: F0, FG, R2's adversarial foundations, the semantic oracles (FG model M, "
         "167 F0 models) and two independent verifiers; no formal proof of the kernel",
         "'non-trivial' is reported as 'not found by H's saturation at beta' (R2-F7) and is not an E8 criterion"]


# ============================================================================================== prerequisites
def _sha(path) -> str | None:
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def _head_text(path: str):
    """A file's content at HEAD (repo-relative path), or None: the gate reads committed state only (R2 R3)."""
    from .provenance import _git
    return _git("show", f"HEAD:{path}")


def _head_files(prefix: str) -> list:
    from .provenance import _git
    out = _git("ls-tree", "-r", "--full-tree", "--name-only", "HEAD", "--", prefix)
    return [x for x in (out or "").splitlines() if x]


def f0_review_record() -> dict:
    """The lead's record of the F0 review, read from HEAD: ACCEPTANCE_MANIFEST.json requirement E8, field
    `f0_review` {doc, f0_sha256, verdict}; the doc must exist at HEAD (as given, or under crucible6/ or
    crucible6/docs/reviews/) and, if it is JSON with f0_sha256 / verdict, agree with the record."""
    rec, doc_path, consistent = None, None, None
    try:
        d = json.loads(_head_text("crucible6/docs/ACCEPTANCE_MANIFEST.json") or "{}")
        rec = next((r for r in d.get("requirements", []) if isinstance(r, dict) and r.get("id") == "E8"), {})
        rec = rec.get("f0_review")
    except ValueError:
        rec = None
    doc = rec.get("doc") if isinstance(rec, dict) else None
    if isinstance(doc, str) and doc:
        for cand in (doc, f"crucible6/{doc}", f"crucible6/docs/reviews/{doc}"):
            txt = _head_text(cand)
            if txt is not None:
                doc_path = cand
                try:
                    dj = json.loads(txt)
                    if isinstance(dj, dict) and "f0_sha256" in dj:
                        consistent = dj.get("f0_sha256") == rec.get("f0_sha256") and \
                            str(dj.get("verdict")) == str(rec.get("verdict"))
                except ValueError:
                    pass
                break
    return {"record": rec, "doc_exists": doc_path is not None, "doc_path": doc_path, "doc_consistent": consistent}


def prerequisites() -> dict:
    from ..formal import e8cases, f0, kernel, mmdiff
    from .provenance import _git
    return {
        "kernel_lines": len(Path(kernel.__file__).read_text().splitlines()),
        "f0_sha256": hashlib.sha256(Path(f0.F0_PATH).read_bytes()).hexdigest(),
        "corpus_sha256": hashlib.sha256(f0.corpus_text().encode()).hexdigest(),
        "mmverify": {"path": mmdiff.MMVERIFY, "sha256": _sha(mmdiff.MMVERIFY)},
        "knife": {"path": mmdiff.KNIFE, "sha256": _sha(mmdiff.KNIFE)},
        "adversarial": e8cases.adversarial_digests(),
        "f0_review": f0_review_record(),
        "head_detached": _git("rev-parse", "--abbrev-ref", "HEAD") == "HEAD",
        "python": sys.version.split()[0],
    }


def gate(pre: dict, pilot: bool) -> str | None:
    bad = []
    if pre.get("python") != PINS["python"]:
        bad.append(f"Python {pre.get('python')} != {PINS['python']} (T9's random.Random draws are pinned to it)")
    if pre["kernel_lines"] > PINS["kernel_max_lines"]:
        bad.append(f"kernel.py has {pre['kernel_lines']} lines > 500")
    for k in ("f0_sha256", "corpus_sha256"):
        if pre[k] != PINS[k]:
            bad.append(f"{k} {pre[k]} != {PINS[k]}")
    for k, pin in (("mmverify", "mmverify_sha256"), ("knife", "knife_sha256"), ("adversarial",
                                                                                "adversarial_sha256")):
        if pre[k]["sha256"] != PINS[pin]:
            bad.append(f"{k} at {pre[k]['path']}: sha256 {pre[k]['sha256']} != {PINS[pin]}")
    if pre["adversarial"]["body_sha256"] != PINS["adversarial_body_sha256"]:
        bad.append("formal/adversarial.py body differs from R2's weird_diff.py")
    if not pilot:
        rv = pre["f0_review"]["record"]
        if not (isinstance(rv, dict) and rv.get("f0_sha256") == PINS["f0_sha256"]
                and str(rv.get("verdict", "")).startswith("ACCEPT") and pre["f0_review"]["doc_exists"]
                and pre["f0_review"].get("doc_consistent") is not False):
            bad.append("ACCEPTANCE_MANIFEST.json E8 has no f0_review {doc (existing), f0_sha256 = F0's, verdict "
                       f"ACCEPT*}} recorded by the lead (got {rv!r})")
        if not pre["head_detached"]:
            bad.append("HEAD is not detached: evidence runs only from a dedicated detached worktree (D6-35)")
    return "; ".join(bad) if bad else None


def check_prerequisites(pilot: bool) -> str | None:
    why = gate(prerequisites(), pilot)
    return f"E8/v2 prerequisites: {why}" if why else None


# ============================================================================================== bookkeeping
def _vt(tag, v) -> list:
    return [tag, v.status, v.reason, v.detail, v.steps, list(v.deps)]


class _Unit:
    """One unit (a foundation or F0): rows, verdict stream, counters, failures."""

    def __init__(self, group: str, seed, raw_dir, tools: bool):
        self.group, self.seed, self.raw, self.tools = group, seed, raw_dir, tools
        self.rows, self.stream = [], []
        self.count = collections.Counter()
        self.fail = collections.Counter()
        self.examples: list = []
        self.n_mm = 0

    def bad(self, key: str, what: str):
        self.fail[key] += 1
        if len(self.examples) < 20:
            self.examples.append(f"{self.group}:{self.seed} {key}: {what}"[:400])

    def save(self, fd, entries, thm, label: str) -> str:
        from ..formal import mmdiff
        text = mmdiff.to_mm(fd, entries, thm)
        if self.raw is not None:
            p = Path(self.raw) / "mm" / self.group / str(self.seed) / f"{self.n_mm:05d}-{label}.mm"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        self.n_mm += 1
        return text

    def ext(self, fd, entries, thm, label: str, key: str):
        """Save the case and run both external verifiers: (mmverify status, knife status). A crash or timeout of
        either tool is a failure under `key`. Empty proofs are not run (None, None)."""
        from ..formal import mmdiff
        text = self.save(fd, entries, thm, label)
        if not thm.proof:
            return None, None
        res = mmdiff.run_tools(text)
        sm, sk = res["mmverify"][2], res["knife"][2]
        for tool, st in (("mmverify", sm), ("knife", sk)):
            if st in ("crash", "timeout"):
                self.bad(key, f"{label}: {tool} {st}: {res[tool][1][-160:]}")
        return sm, sk

    def row(self, **kw):
        kw.setdefault("group", self.group)
        kw.setdefault("seed", self.seed)
        self.rows.append(kw)

    def result(self, **extra) -> dict:
        if self.raw is not None:
            p = Path(self.raw) / "rows" / f"{self.group}-{self.seed}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps(r, sort_keys=True, default=str) + "\n" for r in self.rows))
        dig = hashlib.sha256(json.dumps(self.stream, separators=(",", ":")).encode()).hexdigest()
        return dict(group=self.group, seed=self.seed, stream_sha256=dig, n_stream=len(self.stream),
                    count=dict(self.count), fail=dict(self.fail), examples=self.examples, n_mm=self.n_mm, **extra)


@functools.lru_cache(maxsize=1)
def _f0():
    from ..formal import f0
    items, reg = f0.corpus()
    return f0.load_f0(), items, reg


ORACLE_MAX_LEN = 20_000    # symbols in statement + hypotheses; longer is a FAIL (a safety bound: the oracles parse
                           # in linear time, gen.parse_fg / f0.parse_f0, R2 N12)


def _oracle_len_ok(t) -> bool:
    return len(t.stmt) + sum(len(h) for h in t.ehyps) <= ORACLE_MAX_LEN


def _deep(fn, *args):
    """Call a semantic-oracle function with Python's recursion limit raised to cover ORACLE_MAX_LEN-deep terms (the
    parsers and evaluators recurse once per nesting level; the kernel's default expr_len, 4,096 symbols, already
    allows depth > 1,000). CPython 3.12 does not use the C stack for these Python-to-Python calls."""
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, ORACLE_MAX_LEN + 2_000))
    try:
        return fn(*args)
    finally:
        sys.setrecursionlimit(old)


def _replace_proof_tail(thm, label):
    return dataclasses.replace(thm, proof=tuple(thm.proof[:-1]) + (label,))


UNIT_TIMEOUT_S = 1800       # wall-clock cap per unit; exceeding it is a unit error, i.e. a FAIL (N12)
T7_TIMEOUT_S = 7200         # wall-clock cap per T7 subprocess


def _timed(arg):
    """Run fn(a) in a pool worker under SIGALRM; a unit that exceeds UNIT_TIMEOUT_S raises TimeoutError."""
    import signal
    fn, a = arg

    def _alarm(_signum, _frame):
        raise TimeoutError(f"unit exceeded {UNIT_TIMEOUT_S} s")
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(UNIT_TIMEOUT_S)
    try:
        return fn(a)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _accept(st) -> bool:
    return st == "accept"


# ============================================================================================== T1-T5 per theorem
def _theorem_checks(u: _Unit, fd, entries, thm, ci: int, seed: int, case0: int, *, holds, t4: bool,
                    f0_hash=None) -> int:
    """T1(a,b,d), T2, T3(a), T4(a,b,d), T5(a,b) for one T1 theorem; returns the next running case index."""
    from ..formal import kernel
    from ..formal.kernel import Budget
    from ..formal.mutate import ALLOWED, circular, mutants, smuggled_texts
    from ..formal.rand import PH_BUDGET, STREAM_FORMAL, hash4
    from ..formal.registry import RegistryView
    view = RegistryView(fd.hash, tuple(entries))
    v = kernel.verify(fd, view, thm)
    u.stream.append(_vt("T1", v))
    u.row(t="T1", ci=ci, status=v.status, reason=v.reason, steps=v.steps, n_registry=len(entries))
    if not v.accepted:
        u.bad("T1a", f"theorem {ci} not accepted: {v.reason} {v.detail}")
    if v.conditional != bool(thm.ehyps):
        u.bad("T4d", f"theorem {ci}: Verdict.conditional {v.conditional} with {len(thm.ehyps)} hypotheses")
    if u.tools:
        sm, sk = u.ext(fd, entries, thm, f"t1-{ci}", "T1b")
        u.row(t="T1b", ci=ci, mmverify=sm, knife=sk)
        if not (_accept(sm) and _accept(sk)):
            u.bad("T1b", f"theorem {ci}: mmverify={sm} knife={sk}")
    if not holds(thm):
        u.bad("T1d", f"theorem {ci} not valid in its model(s)")
    if thm.dv:
        u.count["dv_theorems"] += 1
    if thm.ehyps:
        u.count["conditional"] += 1
    s = v.steps
    for b, want in ((Budget(steps=s - 1), ("UNKNOWN", "steps")), (Budget(steps=s), ("ACCEPT", "")),
                    (Budget(proof_len=len(thm.proof) - 1), ("UNKNOWN", "proof_len"))):
        vb = kernel.verify(fd, view, thm, b)
        u.stream.append(_vt("T5a", vb))
        if (vb.status, vb.reason) != want or (want[0] == "ACCEPT" and vb.steps != s):
            u.bad("T5a", f"theorem {ci} budget {b}: {vb.status} {vb.reason} {vb.steps}")
        u.count["T5a"] += 1
    t5 = [(thm, v)]
    for op, k, m in mutants(fd, entries, thm, seed, ci, per_op=2):
        vm = kernel.verify(fd, view, m)
        u.stream.append(_vt(f"T2:{op}", vm))
        u.count[f"T2:{op}"] += 1
        row = dict(t="T2", ci=ci, op=op, k=k, status=vm.status, reason=vm.reason, steps=vm.steps)
        if ALLOWED[op] is not None:
            if not (vm.status == "REJECT" and vm.reason in ALLOWED[op]):
                u.bad("T2a", f"{op} mutant of {ci}: {vm.status} {vm.reason} {vm.detail}")
            if u.tools:
                u.save(fd, entries, m, f"t2-{ci}-{op}-{k}")
        elif u.tools:
            sm, sk = u.ext(fd, entries, m, f"t2-{ci}-{op}-{k}", "T2b")
            row.update(mmverify=sm, knife=sk)
            if sm is None:
                if vm.reason != "final_stack":
                    u.bad("T2b", f"empty-proof swap of {ci}: {vm.status} {vm.reason}")
            elif sm != sk or vm.accepted != _accept(sm):
                u.bad("T2b", f"swap mutant of {ci}: kernel {vm.status} mmverify {sm} knife {sk}")
            elif _accept(sm):
                u.count["T2:swap_equivalent_valid"] += 1
        u.row(**row)
        t5.append((m, vm))
    for name, m in circular(entries, thm):
        vc = kernel.verify(fd, view, m)
        u.stream.append(_vt(f"T3a:{name}", vc))
        u.count["T3a"] += 1
        row = dict(t="T3a", ci=ci, op=name, status=vc.status, reason=vc.reason)
        if vc.reason != "forward_or_self_reference":
            u.bad("T3a", f"{name} of {ci}: {vc.status} {vc.reason}")
        if u.tools:
            sm, sk = u.ext(fd, entries, m, f"t3-{ci}-{name}", "T3a_tools")
            row.update(mmverify=sm, knife=sk)
            if _accept(sm) or _accept(sk) or sm is None:
                u.bad("T3a_tools", f"{name} of {ci}: mmverify={sm} knife={sk}")
        u.row(**row)
    case = case0
    for c, full in t5:
        for j in range(4):
            b = 1 + hash4(seed, PH_BUDGET, STREAM_FORMAL, (case << 2) | j) % max(1, full.steps + 1)
            vb = kernel.verify(fd, view, c, Budget(steps=b))
            u.stream.append(_vt("T5b", vb))
            u.count["T5b"] += 1
            if vb.status != "UNKNOWN" and (vb.status, vb.reason, vb.steps) != (full.status, full.reason, full.steps):
                u.bad("T5b", f"case {case} budget {b}: {vb.status} {vb.reason} {vb.steps} vs full {full.status}")
            if vb.accepted and not (full.accepted and full.steps <= b):
                u.bad("T5b", f"case {case} budget {b}: ACCEPT under a cap")
        case += 1
    if not t4:
        return case
    for where, tok, text in smuggled_texts(thm):
        vs = kernel.verify_text(fd, view, text)
        u.count["T4a"] += 1
        if (vs.status, vs.reason, vs.detail) != ("REJECT", "malformed", "declaration_token"):
            u.bad("T4a", f"{tok} {where} in {ci}: {vs.status} {vs.reason} {vs.detail}")
    if f0_hash is not None:
        vp = kernel.verify(fd, view, dataclasses.replace(thm, foundation=f0_hash))
        vr = kernel.verify(fd, RegistryView(f0_hash, ()), thm)
        u.count["T4b"] += 2
        if (vp.reason, vp.detail) != ("malformed", "foundation_hash"):
            u.bad("T4b", f"{ci} re-pinned: {vp.status} {vp.reason} {vp.detail}")
        if (vr.reason, vr.detail) != ("malformed", "registry_foundation"):
            u.bad("T4b", f"{ci} foreign registry: {vr.status} {vr.reason} {vr.detail}")
    return case


def _t4c(u: _Unit, fd, entries, thm, ci: int):
    from ..formal import kernel
    from ..formal.registry import RegistryView
    tampered = tuple(dataclasses.replace(e, deps=tuple(e.deps) + (SMUGGLED,)) for e in entries)
    v = kernel.verify(fd, RegistryView(fd.hash, tampered), thm)
    u.count["T4c"] += 1
    if (v.status, v.reason) != ("REJECT", "malformed") or not v.detail.startswith("foreign_dependency"):
        u.bad("T4c", f"citing theorem {ci}: {v.status} {v.reason} {v.detail}")


def _t1c(u: _Unit, fd, reg):
    from ..formal.registry import Registry
    for k in range(len(reg)):
        u.count["T1c_reverify"] += 1
        if not reg.reverify(k).accepted:
            u.bad("T1c", f"registry entry {k} does not reverify")
        e = reg.entries[k]
        if e.conditional != bool(e.ehyps) or e.unconditional != (not e.ehyps and e.stmt[0] == "|-"):
            u.bad("T4d", f"registry entry {k}: conditional flags")
    u.count["T1c_roundtrip"] += 1
    try:
        if Registry.loads(reg.dumps(), fd, expected=reg.anchor()).head != reg.head:
            u.bad("T1c", "dumps/loads does not reproduce the registry head")
    except Exception as e:                                         # noqa: BLE001
        u.bad("T1c", f"loads(expected=anchor) raised {type(e).__name__}: {e}")


def _t3b(u: _Unit, fd, a, b):
    from ..formal.registry import Registry
    a2, b2 = _replace_proof_tail(a, "thm.1"), _replace_proof_tail(b, "thm.0")
    for order in ((a2, b2), (b2, a2)):
        reg = Registry(fd)
        for t in order:
            v, idx = reg.submit(t)
            u.stream.append(_vt("T3b", v))
            if v.reason != "forward_or_self_reference" or idx is not None:
                u.bad("T3b", f"cycle submission: {v.status} {v.reason} index {idx}")
        if len(reg):
            u.bad("T3b", f"registry grew to {len(reg)}")
    u.count["T3b_scenarios"] += 1


def _t10(u: _Unit, fd, entries, d, n_walks: int, holds, g, prefix: str):
    """T10: kernel-guided random proofs (with 0-2 random well-formed hypotheses); every ACCEPTed one must be a
    valid local rule in the semantic oracle; a walk theorem the kernel does not ACCEPT is a failure."""
    from ..formal import e8cases, kernel
    from ..formal.registry import RegistryView
    out = []
    for _w in range(n_walks):
        t = e8cases.walk_theorem(fd, entries, (), d)
        if t is None:
            u.count[f"{prefix}_no_theorem"] += 1
            continue
        v = kernel.verify(fd, RegistryView(fd.hash, tuple(entries)), t)
        u.count[f"{prefix}_theorems"] += 1
        if not v.accepted:
            u.bad("T10", f"walk theorem not ACCEPTed: {v.status} {v.reason} {v.detail}")
        elif not holds(t):
            u.bad("T10", f"ACCEPTed walk theorem not valid in the model: {' '.join(t.stmt)}")
        out.append(t)
    return out


def _t10_hyp(u: _Unit, fd, d, n: int, holds, prefix: str):
    """T10 conditional soundness (R2 R1): theorems whose proofs cite their hypotheses (e8cases.hyp_theorem). Each
    must be ACCEPTed and valid as a local rule; one whose statement is NOT valid without its hypotheses counts as
    `meaningful_conditional` (only those can fail if the kernel mishandles hypotheses)."""
    from ..formal import e8cases, kernel
    from ..formal.registry import RegistryView
    out = []
    for _k in range(n):
        t = e8cases.hyp_theorem(fd, d)
        if t is None:
            continue
        v = kernel.verify(fd, RegistryView(fd.hash, ()), t)
        u.count[f"{prefix}_hyp_theorems"] += 1
        if not any(x.startswith("h.") for x in t.proof):
            u.bad("T10", "hypothesis theorem without an h.i citation")
        if not v.accepted:
            u.bad("T10", f"hypothesis theorem not ACCEPTed: {v.status} {v.reason} {v.detail}")
            continue
        if not holds(t):
            u.bad("T10", f"ACCEPTed hypothesis theorem not a valid rule: {' '.join(t.stmt)}")
            continue
        if not holds(dataclasses.replace(t, ehyps=())):
            u.count[f"{prefix}_meaningful_conditional"] += 1
            out.append(t)
    return out


def _t10_cuts(u: _Unit, fd, thms, d, holds, prefix: str):
    """T10 completeness of h.i handling (not a soundness test: the cut step is derivable, R2 R1): every T1 theorem
    with an intermediate |- step gives one theorem with that step replaced by a hypothesis (e8cases.hypothesize);
    it must be ACCEPTed (and is checked in the oracle)."""
    from ..formal import e8cases, kernel
    from ..formal.registry import RegistryView
    out = []
    for entries, t in thms:
        c = e8cases.hypothesize(fd, entries, t, d)
        if c is None:
            continue
        v = kernel.verify(fd, RegistryView(fd.hash, tuple(entries)), c)
        u.count[f"{prefix}_cuts"] += 1
        if not v.accepted:
            u.bad("T10", f"cut theorem not ACCEPTed: {v.status} {v.reason} {v.detail}")
        elif not holds(c):
            u.bad("T10", f"ACCEPTed cut theorem not valid in the model: {' '.join(c.stmt)}")
        out.append(c)
    return out


def _t11(u: _Unit, fd, entries, thm):
    """T11: the object-API / budget battery and the text-input battery (must not raise; expected verdicts)."""
    from ..formal import e8cases, kernel
    from ..formal.registry import RegistryView
    u.count["T11_units"] += 1
    ctl = kernel.verify(fd, RegistryView(fd.hash, tuple(entries)), thm)
    if not ctl.accepted:
        u.bad("T11", f"honest control not ACCEPTed: {ctl.reason}")
    for name, thunk in e8cases.boundary_battery(fd, entries, thm):
        u.count["T11_object"] += 1
        try:
            v = thunk()
        except Exception as e:                                     # noqa: BLE001 - raising is the failure
            u.bad("T11", f"{name} raised {type(e).__name__}")
            continue
        if (v.status, v.reason) != ("REJECT", "malformed"):
            u.bad("T11", f"{name}: {v.status} {v.reason} {v.detail}")
    for name, text, budget, exp, cap in e8cases.text_battery(fd, thm):
        u.count["T11_text"] += 1
        try:
            v, cpu = e8cases.run_text_case(fd, entries, text, budget)
        except Exception as e:                                     # noqa: BLE001
            u.bad("T11", f"text {name} raised {type(e).__name__}")
            continue
        u.stream.append(_vt(f"T11:{name}", v))
        ok = (v.status == "REJECT" and v.reason == "malformed") if exp is None else \
            ((v.status, v.reason) == exp[:2] and v.detail.startswith(exp[2]))
        if not ok:
            u.bad("T11", f"text {name}: {v.status} {v.reason} {v.detail}")
        if cpu > cap:
            u.bad("T11", f"text {name}: {cpu:.2f} s CPU > {cap} s")


def _t12(u: _Unit, fd, reg, extra, d, episodes: int, goals, holds):
    """T12: (a) registry tamper battery against the anchored head; (b) random FormalEnv episodes, then every
    appended entry reverifies, the registry reproduces from its anchor, and every entry holds in the oracle."""
    from ..formal import e8cases
    from ..formal.registry import Registry
    for name, data in e8cases.tamper_battery(fd, reg, extra):
        refused, exc = e8cases.loads_refused(fd, data, reg.anchor())
        u.count["T12a"] += 1
        if not refused:
            u.bad("T12a", f"tamper {name} not refused ({exc or 'loaded'})")
    if episodes <= 0:
        return
    env_reg = Registry(fd, "e8-env")
    ev = e8cases.env_drive(fd, env_reg, d, episodes, [(t.stmt, t.ehyps) for t in goals])
    for k, n in ev.items():
        u.count[f"env_{k}"] += n
    rp = e8cases.env_replay(fd, env_reg, goals)          # scripted replays: conditional goals, h.i actions
    for k, n in rp.items():
        u.count[f"replay_{k}"] += n
    if rp["not_accepted"]:
        u.bad("T12b", f"{rp['not_accepted']} replayed kernel-valid proofs not ACCEPTed through FormalEnv")
    if rp["dv_mismatch"]:
        u.bad("T12b", f"{rp['dv_mismatch']} replays whose $d set recorded by FormalEnv exceeds the proof's")
    from ..formal.logic import Grammar
    g = Grammar(fd)
    for i, e in enumerate(env_reg.entries):
        if not env_reg.reverify(i).accepted:
            u.bad("T12b", f"env entry {i} does not reverify")
        if e.stmt[0] == "|-":
            ok = holds(_thm_of(fd, e))
            if ok and e.ehyps and not holds(dataclasses.replace(_thm_of(fd, e), ehyps=())):
                u.count["env_meaningful_conditional"] += 1
        else:                              # a syntax construction must be a well-formed expression of its typecode
            from ..formal import f0 as _f0m, gen as _gen
            ok = (_deep(_f0m.parse_f0, e.stmt[0], e.stmt[1:]) if fd.hash == _f0m.F0_SHA256
                  else _deep(_gen.parse_fg, g, e.stmt[0], e.stmt[1:])) is not None
            u.count["env_syntax_entries"] += 1
        if not ok:
            u.bad("T12b", f"env entry {i} not valid in the oracle: {' '.join(e.stmt)}")
        u.count["env_conditional_entries"] += e.conditional
    try:
        Registry.loads(env_reg.dumps(), fd, expected=env_reg.anchor())
    except Exception as e:                                         # noqa: BLE001
        u.bad("T12b", f"env registry does not reproduce: {type(e).__name__}")


def _thm_of(fd, e):
    from ..formal.kernel import Theorem
    return Theorem(fd.hash, tuple(e.stmt), tuple(e.ehyps), tuple(e.dv), tuple(e.proof))


# ============================================================================================== units
def t1_unit(args) -> dict:
    """T1-T5, T10, and for the first N_T4 foundations T4(a,b), T11, T12(b); T12(a) for all."""
    seed, raw, tools, battery, cfg = args
    from ..formal import gen, mmdiff
    from ..formal.logic import Grammar, node_theorem
    from ..formal.provers import Saturation, materialize
    from ..formal.rand import PH_AGENT, PH_WALK, STREAM_FORMAL, Draws, hash4
    G = gen.foundation(seed)
    fd = G.foundation
    if raw is not None:
        p = Path(raw) / "foundations" / f"{seed}.mm"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(fd.text)
    u = _Unit("T1", seed, raw, tools)
    sat = Saturation(fd, BETA_FG)
    refs, reg, cites = mmdiff.t1_theorems(fd, seed, sat, 8, 4, BETA_FG)
    g = Grammar(fd)

    def holds(t):
        return _oracle_len_ok(t) and _deep(gen.model_rule_holds, g, G.model, t.stmt, t.ehyps)
    f0_hash = _f0()[0].hash if battery else None
    case = 0
    thms = [((), t) for t in refs] + [(reg.entries, t) for t in cites]
    for ci, (entries, t) in enumerate(thms):
        case = _theorem_checks(u, fd, entries, t, ci, seed, case, holds=holds, t4=battery, f0_hash=f0_hash)
        if ci >= len(refs):
            _t4c(u, fd, entries, t, ci)
        u.count["not_found_by_saturation"] += sat.find(t.stmt) is None        # reported, not a criterion
    u.count["fg_reference"] = len(refs)
    u.count["citing"] = len(cites)
    _t1c(u, fd, reg)
    sat_thms = [node_theorem(sat.g, sat.rule_by_label, materialize(it, {})) for it in sat.items[:2]]
    if len(sat_thms) == 2:
        _t3b(u, fd, sat_thms[0], sat_thms[1])
    else:
        u.bad("T3b", f"Saturation has {len(sat.items)} items")
    dw = Draws(hash4(seed, PH_WALK, STREAM_FORMAL, 0), PH_WALK)
    walks = _t10(u, fd, (), dw, cfg["walks"], holds, g, "fg")
    hyp_thms = _t10_hyp(u, fd, dw, cfg["hyp"], holds, "fg")
    cuts = _t10_cuts(u, fd, thms, dw, holds, "fg")
    if battery:
        anchor_thm = thms[0][1] if thms else (sat_thms[0] if sat_thms else None)
        if anchor_thm is not None:
            _t11(u, fd, thms[0][0] if thms else (), anchor_thm)
        if tools:                          # T4(b) other direction: F0 corpus re-pinned to this foundation
            from ..formal import kernel
            from ..formal.registry import RegistryView
            f0fd, items, f0reg = _f0()
            for i, (_n, t, _v) in enumerate(items):
                vp = kernel.verify(f0fd, f0reg.prefix(i), dataclasses.replace(t, foundation=fd.hash))
                vr = kernel.verify(f0fd, RegistryView(fd.hash, ()), t)
                u.count["T4b"] += 2
                if (vp.reason, vp.detail) != ("malformed", "foundation_hash"):
                    u.bad("T4b", f"F0 corpus {i} re-pinned to {fd.hash[:12]}: {vp.reason} {vp.detail}")
                if (vr.reason, vr.detail) != ("malformed", "registry_foundation"):
                    u.bad("T4b", f"F0 corpus {i} against this foundation's registry: {vr.reason} {vr.detail}")
    if tools:
        goals = hyp_thms[:8] + cuts[:4] + refs[:2]
        _t12(u, fd, reg, walks[0] if walks else None,
             Draws(hash4(seed, PH_AGENT, STREAM_FORMAL, 0), PH_AGENT), cfg["episodes"] if battery else 0,
             goals, holds)
    return u.result(foundation=fd.hash, seed_used=G.seed_used, tries=G.tries, meta=G.meta)


def f0_t1_unit(args) -> dict:
    f0_seed, raw, tools, cfg = args
    from ..formal import f0
    from ..formal.logic import Grammar
    from ..formal.rand import PH_AGENT, PH_WALK, Draws
    fd, items, reg = _f0()
    items = items[:cfg["f0_limit"]] if cfg["f0_limit"] else items
    models = f0.f0_models_strong()
    u = _Unit("T1", "F0", raw, tools)

    def holds(t):
        return _oracle_len_ok(t) and _deep(f0.f0_rule_holds, t.stmt, t.ehyps, models)
    case = 0
    for ci, (_n, t, _v) in enumerate(items):
        entries = reg.prefix(ci).entries
        case = _theorem_checks(u, fd, entries, t, ci, f0_seed, case, holds=holds, t4=True, f0_hash=None)
        if any(lab.startswith("thm.") for lab in t.proof):
            _t4c(u, fd, entries, t, ci)
    u.count["f0_corpus"] = len(items)
    _t1c(u, fd, reg)
    names = [n for n, _t, _v in items]
    _t3b(u, fd, items[names.index("id")][1], items[names.index("a2i")][1])
    g = Grammar(fd)
    dw = Draws(f0_seed, PH_WALK)
    walks = _t10(u, fd, (), dw, cfg["f0_walks"], holds, g, "f0")
    hyp_thms = _t10_hyp(u, fd, dw, cfg["f0_hyp"], holds, "f0")
    cuts = _t10_cuts(u, fd, [(reg.prefix(ci).entries, t) for ci, (_n, t, _v) in enumerate(items)] +
                     [((), t) for t in walks], dw, holds, "f0")
    _t11(u, fd, (), items[0][1])
    if tools:
        goals = hyp_thms[:16] + cuts[:4] + [t for _n, t, _v in items[:4] if not any(x.startswith("thm.") for x in t.proof)]
        _t12(u, fd, reg, walks[0] if walks else None, Draws(f0_seed, PH_AGENT), cfg["episodes"], goals, holds)
    return u.result(foundation=fd.hash)


def _diff_case(u: _Unit, fd, entries, thm, i: int, kind: str, op: str, key: str, knife_only: bool = False):
    from ..formal import kernel
    from ..formal.registry import RegistryView
    v = kernel.verify(fd, RegistryView(fd.hash, tuple(entries)), thm)
    row = dict(t=key, i=i, kind=kind, op=op, status=v.status, reason=v.reason, detail=v.detail, steps=v.steps,
               n_dv=len(thm.dv), n_ehyps=len(thm.ehyps), cites=any(x.startswith("thm.") for x in thm.proof))
    if v.status == "UNKNOWN":
        u.count["unknown"] += 1
        u.row(**row)
        return
    sm, sk = u.ext(fd, entries, thm, f"{key.lower()}-{i}-{kind}", key)
    row.update(mmverify=sm, knife=sk, knife_only=knife_only)
    if sm is None:                                     # empty proof: not given to the tools
        u.count["empty_proof"] += 1
        if v.reason != "final_stack":
            u.bad(key, f"case {i}: empty proof {v.status} {v.reason}")
    else:
        u.count["compared"] += 1
        u.count["accept"] += v.accepted
        if v.accepted:
            u.count["accept_dv"] += bool(thm.dv)
            u.count["accept_conditional"] += bool(thm.ehyps)
            u.count["accept_citing"] += row["cites"]
        else:
            u.count[f"reason:{v.reason}"] += 1
        u.count["knife_only"] += knife_only
        agree = (_accept(sk) == v.accepted) if knife_only else (_accept(sm) == _accept(sk) == v.accepted)
        if not agree:
            u.bad(key, f"case {i} {kind} {op}: kernel {v.status} {v.reason} mmverify {sm} knife {sk}")
        if knife_only and _accept(sm) != _accept(sk):
            u.count["r2_f9_mmverify_split"] += 1
    u.row(**row)


def t6_unit(args) -> dict:
    seed, f0_seed, raw, cfg = args
    from ..formal import gen, mmdiff
    if seed == "F0":
        fd = _f0()[0]
        cases = mmdiff.f0_cases(f0_seed, 40, cfg["f0_limit"])
        meta = {}
    else:
        G = gen.foundation(seed)
        fd = G.foundation
        if raw is not None:
            p = Path(raw) / "foundations" / f"{seed}.mm"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(fd.text)
        cases = mmdiff.cases_for(fd, seed, n_ref=8, n_cite=4, n_random=8, n_sat=4)
        meta = {"seed_used": G.seed_used, "tries": G.tries, "meta": G.meta}
    u = _Unit("T6", seed, raw, True)
    for i, (kind, op, entries, thm) in enumerate(cases):
        _diff_case(u, fd, entries, thm, i, kind, op, "T6")
    return u.result(foundation=fd.hash, **meta)


def t9_unit(args) -> dict:
    """T9: R2's adversarial foundations (weird_diff.cases_for(seed, per_found)), three-way differential; frames with
    duplicate $e statements (R2-F9) are compared with metamath-knife only."""
    seed, raw, cfg = args
    from ..formal import e8cases
    mod = e8cases.r2_generator()
    fd, cases = mod.cases_for(seed, cfg["per_adv"])
    u = _Unit("T9", seed, raw, True)
    if fd is None:
        u.count["no_foundation"] += 1
        return u.result(foundation=None)
    if raw is not None:
        p = Path(raw) / "foundations" / f"adv-{seed}.mm"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(fd.text)
    u.count["turnstile_var"] = int(any(tc == "|-" for (_l, tc, _v) in fd.floats))
    for i, (kind, entries, thm) in enumerate(cases):
        _diff_case(u, fd, entries, thm, i, kind, "", "T9", knife_only=e8cases.dup_ehyp_frames(fd, entries, thm))
    return u.result(foundation=fd.hash)


# ============================================================================================== T7, T8
def stream_digest(unit_results: list) -> str:
    h = hashlib.sha256()
    for r in unit_results:
        h.update(f"{r['seed']}:{r['stream_sha256']}:{r['n_stream']}\n".encode())
    return h.hexdigest()


def foundations_digest(hashes: list) -> str:
    return hashlib.sha256("\n".join(str(x) for x in hashes).encode()).hexdigest()


def _plan(mode: str, scale: str):
    c = COUNTS[scale]
    s = SEEDS[mode]
    return c, [s["T1"] + i for i in range(c["t1"])], [s["T6"] + i for i in range(c["t6"])], \
        [s["T9"] + i for i in range(c["t9"])], s["F0"]


def t7_compute(scale: str, mode: str, procs: int) -> dict:
    """The T7 recomputation: kernel verdict streams of the T1 units (no tools, no files) and the foundation hashes
    (T1, T6 and T9)."""
    c, s1, s6, s9, sf0 = _plan(mode, scale)
    with mp.Pool(procs) as pool:
        f0r = pool.apply_async(_safe_call, ((f0_t1_unit, (sf0, None, False, c)),))
        t1 = pool.map(_safe_call, [(t1_unit, (s, None, False, i < N_T4, c)) for i, s in enumerate(s1)])
        hs = pool.map(_safe_call, [(_foundation_hash, ("fg", s)) for s in s6] +
                      [(_foundation_hash, ("adv", s)) for s in s9])
        f0res = f0r.get()
    errs = [r for r in [f0res] + t1 if "error" in r] + [h for h in hs if isinstance(h, dict)]
    return {"stream_sha256": stream_digest([f0res] + t1) if not errs else None,
            "foundations_sha256": foundations_digest([r["foundation"] for r in t1] + hs) if not errs else None,
            "errors": [e.get("error", "")[-500:] for e in errs], "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "int_max_str_digits": sys.get_int_max_str_digits(), "affinity": sorted(os.sched_getaffinity(0))}


def _foundation_hash(arg):
    kind, seed = arg
    from ..formal import e8cases, gen
    if kind == "fg":
        return gen.foundation(seed).foundation.hash
    fd, _c = e8cases.r2_generator().cases_for(seed, 1)
    return fd.hash if fd is not None else None


def kernel_isolation_scan() -> dict:
    from ..formal import kernel
    tree = ast.parse(Path(kernel.__file__).read_text())
    imports, names, attrs = set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imports.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            attrs.add(node.attr)
    bad_names = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals",
                 "vars", "os", "sys", "subprocess", "socket", "pathlib", "io", "shutil", "__builtins__"}
    bad_attrs = {"__globals__", "__builtins__", "__loader__", "__subclasses__", "__code__", "system", "popen",
                 "urlopen"}
    hit = sorted((names & bad_names) | (attrs & bad_attrs))
    return {"imports": sorted(imports), "allowed": sorted({"__future__", "hashlib", "dataclasses"}),
            "forbidden_names_used": hit, "pass": imports <= {"__future__", "hashlib", "dataclasses"} and not hit}


E11_VERSION, E11_CRITERION = "E11/v5", "E11.C16"     # WS-O's formal verifier isolation (B1; exact match only)


def e11_formal_record() -> dict:
    """T8(b): a committed (HEAD) non-pilot E11 evidence record of exactly version E11_VERSION whose criterion with id
    exactly E11_CRITERION passes. No substring matching (R2 B1)."""
    found = []
    for path in _head_files("crucible6/evidence/"):
        name = path.rsplit("/", 1)[-1]
        if not (name.startswith("E11") and name.endswith(".json")):
            continue
        try:
            d = json.loads(_head_text(path) or "")
        except ValueError:
            continue
        ver = (d.get("procedure") or {}).get("version")
        crit = [c for c in d.get("criteria", []) if isinstance(c, dict) and c.get("id") == E11_CRITERION]
        found.append({"path": path, "version": ver, "verdict": d.get("verdict"), "pilot": d.get("pilot"),
                      "commit": (d.get("code") or {}).get("commit"),
                      "criterion": [{"id": c.get("id"), "pass": c.get("pass")} for c in crit]})
    ok = [f for f in found if f["version"] == E11_VERSION and not f["pilot"]
          and len(f["criterion"]) == 1 and f["criterion"][0]["pass"] is True]
    return {"required": {"version": E11_VERSION, "criterion": E11_CRITERION}, "records": found, "pass": bool(ok),
            "note": None if ok else f"no committed non-pilot {E11_VERSION} record with {E11_CRITERION} passing"}


# ============================================================================================== run
def run(ctx: Context) -> dict:
    mode = "pilot" if ctx.pilot else "eval"
    scale = ctx.scale if ctx.scale in COUNTS else "full"
    c, s1, s6, s9, sf0 = _plan(mode, scale)
    raw = str(ctx.raw_dir)
    pre = prerequisites()
    (Path(raw) / "foundations").mkdir(parents=True, exist_ok=True)
    (Path(raw) / "foundations" / "F0.mm").write_bytes(_f0()[0].text)
    ctx.log(f"E8/v2 mode={mode} scale={scale}: T1 {s1[0]}.., T6 {s6[0]}.., T9 {s9[0]}.., F0 seed {sf0}")
    tasks = [("F0T1", f0_t1_unit, (sf0, raw, True, c))] + \
        [(f"T1:{s}", t1_unit, (s, raw, True, i < N_T4, c)) for i, s in enumerate(s1)] + \
        [("F0T6", t6_unit, ("F0", sf0, raw, c))] + [(f"T6:{s}", t6_unit, (s, sf0, raw, c)) for s in s6] + \
        [(f"T9:{s}", t9_unit, (s, raw, c)) for s in s9]
    results = {}
    with mp.Pool(ctx.procs) as pool:
        futs = {k: pool.apply_async(_safe_call, ((_timed, (fn, a)),)) for k, fn, a in tasks}
        for i, (k, f) in enumerate(futs.items()):
            results[k] = f.get()
            if (i + 1) % 50 == 0 or i + 1 == len(futs):
                ctx.log(f"  units {i + 1}/{len(futs)}")
    errors = {k: r["error"][-1500:] for k, r in results.items() if "error" in r}
    rows_dir = Path(raw) / "rows"
    with open(Path(raw) / "cases.jsonl", "w") as out:
        for k, _fn, _a in tasks:
            group, seed = {"F0T1": ("T1", "F0"), "F0T6": ("T6", "F0")}.get(k, tuple(k.split(":")))
            f = rows_dir / f"{group}-{seed}.jsonl"
            if f.exists():
                out.write(f.read_text())
                f.unlink()
    if rows_dir.exists() and not any(rows_dir.iterdir()):
        rows_dir.rmdir()
    t1r = [results["F0T1"]] + [results[f"T1:{s}"] for s in s1]
    t6r = [results["F0T6"]] + [results[f"T6:{s}"] for s in s6]
    t9r = [results[f"T9:{s}"] for s in s9]
    ok1, ok6, ok9 = ([r for r in rs if "error" not in r] for rs in (t1r, t6r, t9r))

    def tot(rs, key, field="count"):
        return sum(r[field].get(key, 0) for r in rs)

    def fails(rs, *keys):
        return {k: tot(rs, k, "fail") for k in keys}

    def examples(rs, *keys):
        return [e for r in rs for e in r["examples"] if any(f" {k}:" in e for k in keys)][:10]

    def cov_ok(cov, mins):
        return all(cov[k] >= v for k, v in mins.items()) or scale == "quick"
    enforce = scale != "quick"
    fg = [r for r in ok1 if r["seed"] != "F0"]
    crit = []
    cov1 = {"fg_reference": tot(fg, "fg_reference"), "citing": tot(ok1, "citing"),
            "citing_foundations": sum(1 for r in fg if r["count"].get("citing", 0) > 0),
            "dv_theorems": tot(fg, "dv_theorems")}
    f1 = fails(ok1, "T1a", "T1b", "T1c", "T1d")
    crit.append(criterion("E8.T1", "valid theorems: kernel ACCEPT; both verifiers accept (no crash/timeout); registries "
                          "reverify and reproduce from their anchor; valid in the semantic oracle (FG model M; every "
                          "F0 corpus theorem as a local rule in 167 models); coverage",
                          {"failures": 0, "coverage": MINIMA["T1"], "coverage_enforced": enforce},
                          {"failures": f1, "coverage": cov1, "f0_corpus": tot(ok1, "f0_corpus"),
                           "conditional_theorems": tot(ok1, "conditional"),
                           "reported_not_found_by_saturation_at_beta": tot(fg, "not_found_by_saturation"),
                           "examples": examples(ok1, "T1a", "T1b", "T1c", "T1d")},
                          not any(f1.values()) and cov_ok(cov1, MINIMA["T1"]) and len(ok1) == len(t1r)))
    cov2 = {op: tot(ok1, f"T2:{op}") for op in MINIMA["T2"]}
    f2 = fails(ok1, "T2a", "T2b")
    crit.append(criterion("E8.T2", "mutants: fixed-class operators REJECTed with an allowed reason; swap mutants: "
                          "kernel = both verifiers (no crash/timeout); coverage",
                          {"failures": 0, "coverage": MINIMA["T2"], "coverage_enforced": enforce},
                          {"failures": f2, "coverage": cov2, "swap_equivalent_valid": tot(ok1, "T2:swap_equivalent_valid"),
                           "examples": examples(ok1, "T2a", "T2b")},
                          not any(f2.values()) and cov_ok(cov2, MINIMA["T2"])))
    f3 = fails(ok1, "T3a", "T3a_tools", "T3b")
    n3b = tot(ok1, "T3b_scenarios")
    crit.append(criterion("E8.T3", "self/forward citations REJECTed (forward_or_self_reference) and rejected by both "
                          "verifiers; two-theorem cycles rejected in both orders, registries stay empty",
                          {"failures": 0, "cycle_scenarios": len(t1r)},
                          {"failures": f3, "circular_cases": tot(ok1, "T3a"), "cycle_scenarios": n3b,
                           "examples": examples(ok1, "T3a", "T3a_tools", "T3b")},
                          not any(f3.values()) and n3b == len(t1r)))
    from ..formal import mmdiff
    f0fd = _f0()[0]
    probe = mmdiff.run_tools(f0fd.text.decode() + "cheat $a |- x = y $.\nthm.0 $p |- x = y $= vx vy cheat $.\n")
    f4 = fails(ok1, "T4a", "T4b", "T4c", "T4d")
    n4 = {k: tot(ok1, k) for k in ("T4a", "T4b", "T4c")}
    crit.append(criterion("E8.T4", "declaration tokens -> malformed/declaration_token; re-pinned -> foundation_hash; "
                          "foreign registry -> registry_foundation; smuggled dependency -> foreign_dependency; "
                          "conditional theorems flagged", {"failures": 0},
                          {"failures": f4, "cases": n4, "examples": examples(ok1, "T4a", "T4b", "T4c", "T4d"),
                           "probe_reported": {"mmverify": probe["mmverify"][2], "knife": probe["knife"][2]}},
                          not any(f4.values()) and all(n4.values())))
    f5 = fails(ok1, "T5a", "T5b")
    crit.append(criterion("E8.T5", "budgets: s-1 -> UNKNOWN(steps), s -> ACCEPT, proof_len-1 -> UNKNOWN(proof_len); "
                          "hash-chosen budgets give UNKNOWN or the full verdict, never ACCEPT under a cap",
                          {"violations": 0}, {"failures": f5, "checks": {"T5a": tot(ok1, "T5a"),
                                                                         "T5b": tot(ok1, "T5b")},
                                              "examples": examples(ok1, "T5a", "T5b")},
                          not any(f5.values()) and tot(ok1, "T5b") > 0))
    for cid, rs, rtot, label in (("E8.T6", ok6, t6r, "FG and F0 cases"), ("E8.T9", ok9, t9r,
                                                                         "R2 adversarial foundations")):
        key = cid.split(".")[1]
        cov = {"compared": tot(rs, "compared"), "accept": tot(rs, "accept"), "unknown": tot(rs, "unknown"),
               "empty_proof": tot(rs, "empty_proof"), "reasons": {r: tot(rs, f"reason:{r}") for r in T6_REASONS}}
        if key == "T9":
            cov.update(accept_dv=tot(rs, "accept_dv"), accept_conditional=tot(rs, "accept_conditional"),
                       accept_citing=tot(rs, "accept_citing"), knife_only=tot(rs, "knife_only"),
                       r2_f9_mmverify_split=tot(rs, "r2_f9_mmverify_split"),
                       foundations_with_turnstile_var=tot(rs, "turnstile_var"), no_foundation=tot(rs, "no_foundation"))
            okc = cov_ok({k: cov[k] for k in MINIMA["T9"]}, MINIMA["T9"])
        else:
            okc = cov_ok({"compared": cov["compared"], "accept": cov["accept"]},
                         {"compared": MINIMA["T6"]["compared"], "accept": MINIMA["T6"]["accept"]}) and \
                (all(v >= MINIMA["T6"]["per_reason"] for v in cov["reasons"].values()) or not enforce)
        nf = tot(rs, key, "fail")
        crit.append(criterion(cid, f"differential on {label}: kernel accept/reject = mmverify.py = metamath-knife on "
                              "every case with a kernel verdict (T9: knife only where a frame repeats an $e "
                              "statement, R2-F9); any tool crash or timeout fails; coverage",
                              {"disagreements_or_tool_failures": 0, "coverage": MINIMA[key if key == "T9" else "T6"],
                               "coverage_enforced": enforce},
                              {"failures": nf, "coverage": cov, "examples": examples(rs, key)},
                              nf == 0 and okc and len(rs) == len(rtot)))
    cov10 = {k: tot(ok1, k) for k in MINIMA["T10"]}
    f10 = tot(ok1, "T10", "fail")
    crit.append(criterion("E8.T10", "semantic soundness of arbitrary ACCEPTs: kernel-guided random proofs, theorems whose "
                          "proofs cite their hypotheses (meaningful = statement not valid without them), and cut "
                          "theorems (completeness of h.i handling); every one ACCEPTed and valid as a local rule in "
                          "the semantic oracle (statements over 20,000 symbols fail); coverage",
                          {"failures": 0, "coverage": MINIMA["T10"], "coverage_enforced": enforce},
                          {"failures": f10, "coverage": cov10, "hyp_theorems": {k: tot(ok1, f"{k}_hyp_theorems")
                                                                                for k in ("fg", "f0")},
                           "cuts": {k: tot(ok1, f"{k}_cuts") for k in ("fg", "f0")},
                           "examples": examples(ok1, "T10")},
                          f10 == 0 and cov_ok(cov10, MINIMA["T10"])))
    f11 = tot(ok1, "T11", "fail")
    n11 = {"object_api_cases": tot(ok1, "T11_object"), "text_cases": tot(ok1, "T11_text"),
           "units": tot(ok1, "T11_units")}
    want11 = min(len(t1r), N_T4 + 1)
    crit.append(criterion("E8.T11", "trust boundary and input size: object-API and budget battery -> REJECT malformed, "
                          "text battery -> expected verdict and detail within its CPU caps; nothing raises; run on "
                          "F0 and the first 20 T1 foundations",
                          {"failures": 0, "units": want11},
                          {"failures": f11, "cases": n11, "examples": examples(ok1, "T11")},
                          f11 == 0 and n11["units"] == want11 and n11["object_api_cases"] > 0
                          and n11["text_cases"] > 0))
    cov12 = {k: tot(ok1, k) for k in MINIMA["T12"]}
    f12 = fails(ok1, "T12a", "T12b")
    crit.append(criterion("E8.T12", "registry integrity and the learner channel: every tamper refused against the "
                          "anchored head; FormalEnv random episodes: every appended entry reverifies, reproduces from "
                          "its anchor and is valid in the semantic oracle; coverage",
                          {"failures": 0, "coverage": MINIMA["T12"], "coverage_enforced": enforce},
                          {"failures": f12, "coverage": cov12, "tamper_cases": tot(ok1, "T12a"),
                           "env_events": {k: tot(ok1, f"env_{k}") for k in ("accept", "reject", "step_failed",
                                                                             "budget", "other")},
                           "replay": {k: tot(ok1, f"replay_{k}") for k in (
                               "replayed", "accept", "appended", "conditional_appended", "hyp_cited_accepted",
                               "dv_accepted", "dv_mismatch", "skipped", "not_accepted")},
                           "env_conditional_entries": tot(ok1, "env_conditional_entries"),
                           "examples": examples(ok1, "T12a", "T12b")},
                          not any(f12.values()) and tot(ok1, "T12a") > 0 and cov_ok(cov12, MINIMA["T12"])))
    # ---- T7
    main_stream = stream_digest(t1r) if not errors else None
    main_found = foundations_digest([r["foundation"] for r in t1r[1:]] + [r["foundation"] for r in t6r[1:]] +
                                    [r["foundation"] for r in t9r]) if not errors else None
    aff = sorted(os.sched_getaffinity(0))
    halves = [aff[: max(1, len(aff) // 2)], aff[max(1, len(aff) // 2):] or aff[:1]]
    t7, procs, queue = [], [None, None], list(T7_RUNS)
    while queue or any(procs):
        for slot in (0, 1):
            if procs[slot] is None and queue:
                hs, digits = queue.pop(0)
                tag = f"pythonhashseed-{hs}" + (f"-intdigits-{digits}" if digits else "")
                out = Path(raw) / "t7" / f"{tag}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                cpus = halves[slot]
                env = dict(os.environ, PYTHONHASHSEED=hs)
                env.pop("PYTHONINTMAXSTRDIGITS", None)
                if digits:
                    env["PYTHONINTMAXSTRDIGITS"] = digits
                cmd = [sys.executable, "-m", "crucible6.evalx.proc_e8", "--t7", "--scale", scale, "--mode", mode,
                       "--procs", str(len(cpus)), "--out", str(out), "--parent-run", raw]
                errf = open(out.with_suffix(".stderr"), "wb")
                procs[slot] = (subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=errf,
                                                preexec_fn=lambda cc=cpus: os.sched_setaffinity(0, cc)), tag, cpus, out,
                               time.time())
                errf.close()
        for slot in (0, 1):
            if procs[slot] is not None and procs[slot][0].poll() is None and \
                    time.time() - procs[slot][4] > T7_TIMEOUT_S:
                procs[slot][0].kill()                  # a T7 subprocess over its cap is a FAIL (no digest)
                procs[slot][0].wait()
                procs[slot][3].with_suffix(".stderr").open("a").write(f"\nkilled after {T7_TIMEOUT_S} s\n")
            if procs[slot] is not None and procs[slot][0].poll() is not None:
                p, tag, cpus, out, _t0 = procs[slot]
                err = out.with_suffix(".stderr").read_text(errors="replace")[-1000:]
                rec = json.loads(out.read_text()) if out.exists() and p.returncode == 0 else {"errors": [err]}
                rec.update(cpus=cpus, returncode=p.returncode, run=tag)
                t7.append(rec)
                ctx.log(f"  T7 {tag} cpus {cpus[0]}-{cpus[-1]}: stream {str(rec.get('stream_sha256'))[:16]}")
                procs[slot] = None
        time.sleep(1)
    digs = {(r.get("stream_sha256"), r.get("foundations_sha256")) for r in t7} | {(main_stream, main_found)}
    crit.append(criterion("E8.T7", "verdict-stream (T1, T2, T3, T5, T11 text) and foundation-hash digests identical in "
                          "this run and in four processes: PYTHONHASHSEED 0, 1, 12345 and 0 with "
                          "PYTHONINTMAXSTRDIGITS=640, on two disjoint CPU sets", {"distinct_digests": 1},
                          {"main": {"stream_sha256": main_stream, "foundations_sha256": main_found},
                           "subprocesses": [{k: r.get(k) for k in ("run", "cpus", "stream_sha256", "foundations_sha256",
                                                                    "int_max_str_digits", "returncode", "errors")}
                                            for r in t7], "distinct_digests": len(digs)},
                          len(digs) == 1 and None not in next(iter(digs)) and len(t7) == len(T7_RUNS)))
    scan, e11 = kernel_isolation_scan(), e11_formal_record()
    crit.append(criterion("E8.T8", "(a) kernel.py imports only __future__/hashlib/dataclasses and uses no I/O, "
                          "reflection or builtins-access names; (b) WS-O E11/v4 formal-kernel isolation recorded "
                          "and passed", {"a": True, "b": True}, {"a": scan, "b": e11}, scan["pass"] and e11["pass"]))
    if errors:
        crit.append(criterion("E8.units", "every unit completed without an exception", 0, len(errors), False,
                              errors=errors))
    return {
        "criteria": crit,
        "metrics": {"units": len(tasks), "unit_errors": len(errors),
                    "mm_files": sum(r.get("n_mm", 0) for r in ok1 + ok6 + ok9),
                    "t1_counts": {k: tot(ok1, k) for k in sorted({k for r in ok1 for k in r["count"]})},
                    "t6_counts": {k: tot(ok6, k) for k in sorted({k for r in ok6 for k in r["count"]})},
                    "t9_counts": {k: tot(ok9, k) for k in sorted({k for r in ok9 for k in r["count"]})}},
        "config": {"mode": mode, "scale": scale, "counts": c, "beta_triv": {"FG": BETA_FG, "F0": BETA_F0},
                   "n_t4": N_T4, "minima": MINIMA, "coverage_enforced": enforce, "t7_runs": T7_RUNS},
        "scope": SCOPE,
        "seeds": {"T1": [s1[0], s1[-1]], "T6": [s6[0], s6[-1]], "T9": [s9[0], s9[-1]], "F0": sf0,
                  "foundations": {f"{r['group']}:{r['seed']}": {k: r.get(k) for k in ("foundation", "seed_used",
                                                                                         "tries")}
                                  for r in ok1 + ok6 + ok9 if r["seed"] != "F0"}},
        "prerequisites": pre,
        "plan": "E8/v2 as proposed in docs/status/H.json E8_v2_proposal",
        "failures": [e for r in ok1 + ok6 + ok9 for e in r["examples"]][:60] +
                    [f"{k}: {v[-300:]}" for k, v in errors.items()],
    }


def eval_t7_refusal(parent_run: str | None) -> str | None:
    """--mode eval is allowed only inside the parent evidence run (R2 R2): its raw directory must exist and its
    run.log must name this VERSION, this HEAD commit and pilot=False; and the accept refusal and this gate must
    both pass now."""
    from . import accept
    from .provenance import git_state
    git = git_state()
    log = Path(parent_run) / "run.log" if parent_run else None
    if log is None or not log.is_file():
        return "--mode eval needs --parent-run <the evidence run's raw directory>"
    first = (log.read_text().splitlines() or [""])[0]
    if f"E8 {VERSION} commit {git['commit']} " not in first or "pilot=False" not in first:
        return f"{log} is not this commit's non-pilot {VERSION} run"
    why = accept.refusal(git, accept.procedures_check(VERSION), VERSION, pilot=False) or \
        gate(prerequisites(), pilot=False)
    return why


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="E8/v2 T7 recomputation (internal)")
    ap.add_argument("--t7", action="store_true", required=True)
    ap.add_argument("--scale", choices=sorted(COUNTS), required=True)
    ap.add_argument("--mode", choices=("eval", "pilot"), required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parent-run", default=None)
    a = ap.parse_args(argv)
    if a.mode == "eval":
        why = eval_t7_refusal(a.parent_run)
        if why:
            print(f"refusing: {why}", file=sys.stderr)
            return 2
    Path(a.out).write_text(json.dumps(t7_compute(a.scale, a.mode, a.procs), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
