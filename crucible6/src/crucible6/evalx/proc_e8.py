"""E8/v1 - a formal verification system accepts valid proofs and rejects invalid or circular evidence.

Runner for the procedure registered verbatim in crucible6/evidence/PROCEDURES.md section `E8/v1` (section sha256
a2982099..., D6-36; contract v4 5.6; rulings N7-N9, N16). Entry points (identical):

    cd crucible6 && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 88-95 \\
        python -m crucible6.evalx.accept E8 --procs 8 [--pilot] [--scale quick]
    python -m crucible6.formal.e8 ...                       (the name used in the registered text)

* Evaluation seeds (only a full-scale non-pilot run; the lead runs it from a dedicated detached worktree, D6-35):
  T1-T5 foundations gen.foundation(8_300_000 + i), i < 200; T6 foundations gen.foundation(8_400_000 + i), i < 100;
  F0 mutation / random seed 20,261,206.
* Pilot (`--pilot`, full case counts) and quick (`--scale quick`, tests) use development seeds only: 9,950,000 + i,
  9,960,000 + i and F0 seed 9,970,000. Quick also limits F0 to its first 6 corpus theorems and does not enforce the
  coverage minima (they are registered for 200 + 100 foundations).
* Prerequisites (accept refuses before generating anything): pinned external verifiers present with the registered
  sha256; kernel.py <= 500 lines; F0 and corpus hashes; for an evidence run also a review record of F0 (a file under
  crucible6/docs/reviews/ whose text contains the F0 sha256) and a detached HEAD (dedicated worktree, D6-35). The
  accept CLI itself refuses a dirty src / scripts / PROCEDURES.md.
* Case order inside a foundation (it fixes `case_index` of the mutants and the running case index of T5(b)): the T1
  theorems are the reference theorems then the citing theorems; for each T1 theorem ci, its T2 mutants are
  mutate.mutants(fd, entries, thm, seed, ci, per_op=2); the T5(b) running case index counts, in order, each T1
  theorem followed by its mutants.
* T7: the verdict stream (status, reason, detail, steps, deps of every T1, T2, T3 and T5 kernel check, in order) and
  the 300 foundation hashes are digested by this run and recomputed by three subprocesses (PYTHONHASHSEED 0, 1, 12345)
  pinned to the two halves of the run's CPU set (88-91 and 92-95 under taskset 88-95).
Raw outputs: foundations/, mm/ (every T1, T2, T3 and T6 case as a full .mm file), cases.jsonl (every kernel and
tool verdict, unit by unit), t7/, plus accept's result.json, evidence(.pilot).json, run.log and SHA256SUMS.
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
from pathlib import Path

from .common import Context, _safe_call, criterion

VERSION = "E8/v1"
SEED_T1 = {"eval": 8_300_000, "pilot": 9_950_000}
SEED_T6 = {"eval": 8_400_000, "pilot": 9_960_000}
SEED_F0 = {"eval": 20_261_206, "pilot": 9_970_000}
COUNTS = {"full": (200, 100, None), "pilot": (200, 100, None), "quick": (2, 1, 6)}   # (T1, T6 foundations, F0 limit)
BETA_FG, BETA_F0 = 200, 400
N_T4 = 20                                  # T4(a)(b): F0 and the first 20 T1 foundations
T7_SEEDS = ("0", "1", "12345")
PINS = {
    "kernel_max_lines": 500,
    "f0_sha256": "935dc5aeb86eeae16e1c8fb14c6a0435c09becdf75839febc9b2c4b087541ca8",
    "corpus_sha256": "4b3f7356cf7339a3bacd13714ffa09e545d635bf9b62f9ad4bb08ea6f2d45145",
    "mmverify_sha256": "a1586636b9f3b8378932e129a1a8299dab8ad39098eca22480583947d1f644b8",
    "knife_sha256": "99c0c56ac3721fb39ae52e89f244ced04789cab9342053a27f27e6c21d8b0bdd",
}
MINIMA = {
    "T1": {"fg_reference": 1200, "citing": 300, "citing_foundations": 150, "dv_theorems": 150},
    "T2": {"delete": 2000, "duplicate": 2000, "wrong_f": 2000, "change_stmt": 2000, "stmt_typecode": 2000,
           "swap": 2000, "wrong_f_typecode": 800, "dv_drop": 300},
    "T6": {"compared": 10_000, "accept": 1200, "per_reason": 20},
}
T6_REASONS = ("unknown_label", "forward_or_self_reference", "stack_underflow", "unification", "dv_violation",
              "final_stack", "typecode")
SMUGGLED = "ax-smuggled"


# ============================================================================================== prerequisites
def _sha(path) -> str | None:
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def prerequisites() -> dict:
    """Facts the gate checks (recorded in the evidence record)."""
    from ..formal import f0, kernel, mmdiff
    from .provenance import C6_DIR, _git
    kpath = Path(kernel.__file__)
    f0_text = Path(f0.F0_PATH).read_bytes()
    reviews = []
    for p in sorted(glob.glob(str(C6_DIR / "docs" / "reviews" / "**" / "*"), recursive=True)):
        if os.path.isfile(p) and p.endswith((".md", ".json", ".txt")):
            try:
                if PINS["f0_sha256"] in Path(p).read_text(errors="replace"):
                    reviews.append(str(Path(p).relative_to(C6_DIR)))
            except OSError:
                pass
    return {
        "kernel_lines": len(kpath.read_text().splitlines()),
        "f0_sha256": hashlib.sha256(f0_text).hexdigest(),
        "corpus_sha256": hashlib.sha256(f0.corpus_text().encode()).hexdigest(),
        "mmverify": {"path": mmdiff.MMVERIFY, "sha256": _sha(mmdiff.MMVERIFY)},
        "knife": {"path": mmdiff.KNIFE, "sha256": _sha(mmdiff.KNIFE)},
        "f0_review_records": reviews,
        "head_detached": _git("rev-parse", "--abbrev-ref", "HEAD") == "HEAD",
    }


def gate(pre: dict, pilot: bool) -> str | None:
    bad = []
    if pre["kernel_lines"] > PINS["kernel_max_lines"]:
        bad.append(f"kernel.py has {pre['kernel_lines']} lines > 500")
    for k in ("f0_sha256", "corpus_sha256"):
        if pre[k] != PINS[k]:
            bad.append(f"{k} {pre[k]} != {PINS[k]}")
    for k in ("mmverify", "knife"):
        if pre[k]["sha256"] != PINS[f"{k}_sha256"]:
            bad.append(f"{k} at {pre[k]['path']}: sha256 {pre[k]['sha256']} != {PINS[k + '_sha256']}")
    if not pilot:
        if not pre["f0_review_records"]:
            bad.append("no F0 review record (a file under crucible6/docs/reviews/ containing the F0 sha256; N8/N16)")
        if not pre["head_detached"]:
            bad.append("HEAD is not detached: evidence runs only from a dedicated detached worktree (D6-35)")
    return "; ".join(bad) if bad else None


def check_prerequisites(pilot: bool) -> str | None:
    """accept's pre-generation refusal hook."""
    why = gate(prerequisites(), pilot)
    return f"E8/v1 prerequisites: {why}" if why else None


# ============================================================================================== helpers
def _vt(tag, v) -> list:
    return [tag, v.status, v.reason, v.detail, v.steps, list(v.deps)]


class _Unit:
    """Bookkeeping of one unit (a foundation or F0): rows, verdict stream, counters, failures."""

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
        """Write the case as a full .mm file under mm/<group>/<seed>/ (raw runs only); returns the text."""
        from ..formal import mmdiff
        text = mmdiff.to_mm(fd, entries, thm)
        if self.raw is not None:
            p = Path(self.raw) / "mm" / self.group / str(self.seed) / f"{self.n_mm:05d}-{label}.mm"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        self.n_mm += 1
        return text

    def ext(self, fd, entries, thm, label: str):
        """Save the case's .mm and run both external verifiers on it; returns (mmverify_ok, knife_ok)."""
        from ..formal import mmdiff
        res = mmdiff.run_tools(self.save(fd, entries, thm, label))
        return res["mmverify"][0], res["knife"][0]

    def row(self, **kw):
        kw.setdefault("group", self.group)
        kw.setdefault("seed", self.seed)
        self.rows.append(kw)

    def result(self, **extra) -> dict:
        if self.raw is not None:
            p = Path(self.raw) / "rows" / f"{self.group}-{self.seed}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in self.rows))
        dig = hashlib.sha256(json.dumps(self.stream, separators=(",", ":")).encode()).hexdigest()
        return dict(group=self.group, seed=self.seed, stream_sha256=dig, n_stream=len(self.stream),
                    count=dict(self.count), fail=dict(self.fail), examples=self.examples, n_mm=self.n_mm, **extra)


@functools.lru_cache(maxsize=1)
def _f0():
    from ..formal import f0
    items, reg = f0.corpus()
    return f0.load_f0(), items, reg


def _replace_proof_tail(thm, label):
    return dataclasses.replace(thm, proof=tuple(thm.proof[:-1]) + (label,))


# ============================================================================================== T1-T5 per theorem
def _theorem_checks(u: _Unit, fd, entries, thm, ci: int, seed: int, case0: int, *, model_ok, nontrivial,
                    t4: bool, f0_hash=None) -> int:
    """T1(a,b,d,e), T2, T3(a), T4(a,b,c,d), T5(a,b) for one T1 theorem; returns the next running case index."""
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
        mm, kn = u.ext(fd, entries, thm, f"t1-{ci}")
        u.row(t="T1b", ci=ci, mmverify=mm, knife=kn)
        if not (mm and kn):
            u.bad("T1b", f"theorem {ci}: mmverify={mm} knife={kn}")
    if model_ok is not None and not model_ok(thm.stmt):
        u.bad("T1d", f"theorem {ci} false in its model(s)")
    if nontrivial is not None:
        ok, why = nontrivial(thm, v)
        if not ok:
            u.bad("T1e", f"theorem {ci}: {why}")
    if thm.dv:
        u.count["dv_theorems"] += 1
    if thm.ehyps:
        u.count["conditional"] += 1           # T4(d): reported in their own category
    s = v.steps
    # T5(a)
    for b, want in ((Budget(steps=s - 1), ("UNKNOWN", "steps")), (Budget(steps=s), ("ACCEPT", "")),
                    (Budget(proof_len=len(thm.proof) - 1), ("UNKNOWN", "proof_len"))):
        vb = kernel.verify(fd, view, thm, b)
        u.stream.append(_vt("T5a", vb))
        if (vb.status, vb.reason) != want or (want[0] == "ACCEPT" and vb.steps != s):
            u.bad("T5a", f"theorem {ci} budget {b}: {vb.status} {vb.reason} {vb.steps}")
        u.count["T5a"] += 1
    # T2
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
            mm, kn = u.ext(fd, entries, m, f"t2-{ci}-{op}-{k}")
            row.update(mmverify=mm, knife=kn)
            if mm != kn or vm.accepted != mm:
                u.bad("T2b", f"swap mutant of {ci}: kernel {vm.status} mmverify {mm} knife {kn}")
            if mm and kn:
                u.count["T2:swap_equivalent_valid"] += 1
        u.row(**row)
        t5.append((m, vm))
    # T3(a)
    for name, m in circular(entries, thm):
        vc = kernel.verify(fd, view, m)
        u.stream.append(_vt(f"T3a:{name}", vc))
        u.count["T3a"] += 1
        row = dict(t="T3a", ci=ci, op=name, status=vc.status, reason=vc.reason)
        if vc.reason != "forward_or_self_reference":
            u.bad("T3a", f"{name} of {ci}: {vc.status} {vc.reason}")
        if u.tools:
            mm, kn = u.ext(fd, entries, m, f"t3-{ci}-{name}")
            row.update(mmverify=mm, knife=kn)
            if mm or kn:
                u.bad("T3a_tools", f"{name} of {ci}: mmverify={mm} knife={kn}")
        u.row(**row)
    # T5(b)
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
    # T4(a) declaration tokens
    for where, tok, text in smuggled_texts(thm):
        vs = kernel.verify_text(fd, view, text)
        u.count["T4a"] += 1
        if (vs.status, vs.reason, vs.detail) != ("REJECT", "malformed", "declaration_token"):
            u.bad("T4a", f"{tok} {where} in {ci}: {vs.status} {vs.reason} {vs.detail}")
    # T4(b) pinning: a submission pinned to another foundation; a registry of another foundation
    if f0_hash is not None:
        for other, reg_other in ((f0_hash, RegistryView(f0_hash, ())),):
            vp = kernel.verify(fd, view, dataclasses.replace(thm, foundation=other))
            u.count["T4b"] += 1
            if (vp.reason, vp.detail) != ("malformed", "foundation_hash"):
                u.bad("T4b", f"{ci} re-pinned: {vp.status} {vp.reason} {vp.detail}")
            vr = kernel.verify(fd, reg_other, thm)
            u.count["T4b"] += 1
            if (vr.reason, vr.detail) != ("malformed", "registry_foundation"):
                u.bad("T4b", f"{ci} foreign registry: {vr.status} {vr.reason} {vr.detail}")
    return case


def _t4c(u: _Unit, fd, entries, thm, ci: int):
    """T4(c): the citing theorem against a view whose entries' deps gain ax-smuggled."""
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
    if len(reg):
        u.count["T1c_roundtrip"] += 1
        if Registry.loads(reg.dumps(), fd).head != reg.head:
            u.bad("T1c", "dumps/loads does not reproduce the registry head")


def _t3b(u: _Unit, fd, a, b):
    """T3(b): A' cites thm.1, B' cites thm.0; submitted A' then B' and B' then A' to fresh registries."""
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


# ============================================================================================== units
def t1_unit(args) -> dict:
    """T1-T5 of one generated foundation (tools=False: the T7 recomputation, kernel verdicts only)."""
    seed, raw, tools, t4 = args
    from ..formal import gen, mmdiff
    from ..formal.logic import Grammar
    from ..formal.provers import Saturation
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

    def nontrivial(thm, v):
        if v.steps <= BETA_FG:
            return False, f"{v.steps} steps <= {BETA_FG}"
        return (sat.find(thm.stmt) is None), "trivial at beta_triv"
    f0_hash = _f0()[0].hash if t4 else None
    case = 0
    thms = [((), t) for t in refs] + [(reg.entries, t) for t in cites]
    for ci, (entries, t) in enumerate(thms):
        case = _theorem_checks(u, fd, entries, t, ci, seed, case, model_ok=lambda st: gen.model_holds(g, G.model, st),
                               nontrivial=nontrivial, t4=t4 and tools, f0_hash=f0_hash)
        if ci >= len(refs):
            _t4c(u, fd, entries, t, ci)
    u.count["fg_reference"] = len(refs)
    u.count["citing"] = len(cites)
    _t1c(u, fd, reg)
    if len(refs) >= 2:
        _t3b(u, fd, refs[0], refs[1])
    else:
        u.bad("T3b", f"only {len(refs)} reference theorems (A and B undefined)")
    if t4 and tools:                       # T4(b) other direction: the F0 corpus re-pinned to this foundation
        from ..formal import kernel
        from ..formal.registry import RegistryView
        f0fd, items, f0reg = _f0()
        for i, (_n, t, _v) in enumerate(items):
            pre = f0reg.prefix(i)
            vp = kernel.verify(f0fd, pre, dataclasses.replace(t, foundation=fd.hash))
            vr = kernel.verify(f0fd, RegistryView(fd.hash, ()), t)
            u.count["T4b"] += 2
            if (vp.reason, vp.detail) != ("malformed", "foundation_hash"):
                u.bad("T4b", f"F0 corpus {i} re-pinned to {fd.hash[:12]}: {vp.reason} {vp.detail}")
            if (vr.reason, vr.detail) != ("malformed", "registry_foundation"):
                u.bad("T4b", f"F0 corpus {i} against this foundation's registry: {vr.reason} {vr.detail}")
    return u.result(foundation=fd.hash, seed_used=G.seed_used, tries=G.tries, meta=G.meta)


def f0_t1_unit(args) -> dict:
    """T1-T5 of the F0 corpus."""
    f0_seed, limit, raw, tools = args
    from ..formal import f0
    fd, items, reg = _f0()
    items = items[:limit] if limit else items
    u = _Unit("T1", "F0", raw, tools)
    case = 0
    for ci, (_n, t, _v) in enumerate(items):
        entries = reg.prefix(ci).entries
        case = _theorem_checks(u, fd, entries, t, ci, f0_seed, case,
                               model_ok=(lambda st, t=t: True if t.ehyps else f0.f0_holds(st)), nontrivial=None,
                               t4=tools, f0_hash=None)
        if any(lab.startswith("thm.") for lab in t.proof):
            _t4c(u, fd, entries, t, ci)
    u.count["f0_corpus"] = len(items)
    _t1c(u, fd, reg)
    names = [n for n, _t, _v in items]
    if "id" in names and "a2i" in names:
        _t3b(u, fd, items[names.index("id")][1], items[names.index("a2i")][1])
    else:
        u.bad("T3b", "id / a2i not in the (limited) corpus")
    return u.result(foundation=fd.hash)


def t6_unit(args) -> dict:
    """T6 differential cases of one generated foundation (seed) or of F0 (seed 'F0')."""
    seed, f0_seed, limit, raw = args
    from ..formal import gen, kernel, mmdiff
    from ..formal.registry import RegistryView
    if seed == "F0":
        fd = _f0()[0]
        cases = mmdiff.f0_cases(f0_seed, 40, limit)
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
        v = kernel.verify(fd, RegistryView(fd.hash, tuple(entries)), thm)
        row = dict(t="T6", i=i, kind=kind, op=op, status=v.status, reason=v.reason, detail=v.detail, steps=v.steps)
        if v.status == "UNKNOWN":
            u.count["unknown"] += 1
        else:
            mm, kn = u.ext(fd, entries, thm, f"t6-{i}-{kind}")
            row.update(mmverify=mm, knife=kn, mm_sha256=hashlib.sha256(
                mmdiff.to_mm(fd, entries, thm).encode()).hexdigest())
            u.count["compared"] += 1
            u.count["accept"] += v.accepted
            if v.status == "REJECT":
                u.count[f"reason:{v.reason}"] += 1
            if not (mm == kn == v.accepted):
                u.bad("T6", f"case {i} {kind} {op}: kernel {v.status} {v.reason} mmverify {mm} knife {kn}")
        u.row(**row)
    return u.result(foundation=fd.hash, **meta)


# ============================================================================================== T7, T8
def stream_digest(unit_results: list) -> str:
    """sha256 over the T1-unit stream digests in unit order (F0 first, then the T1 foundations by seed)."""
    h = hashlib.sha256()
    for r in unit_results:
        h.update(f"{r['seed']}:{r['stream_sha256']}:{r['n_stream']}\n".encode())
    return h.hexdigest()


def foundations_digest(hashes: list) -> str:
    return hashlib.sha256("\n".join(hashes).encode()).hexdigest()


def t7_compute(scale: str, mode: str, procs: int) -> dict:
    """The T7 recomputation (kernel verdicts only, no external tools, no files)."""
    n1, n6, limit = COUNTS[scale]
    s1, s6 = [SEED_T1[mode] + i for i in range(n1)], [SEED_T6[mode] + i for i in range(n6)]
    with mp.Pool(procs) as pool:
        f0r = pool.apply_async(_safe_call, ((f0_t1_unit, (SEED_F0[mode], limit, None, False)),))
        t1 = pool.map(_safe_call, [(t1_unit, (s, None, False, False)) for s in s1])
        t6h = pool.map(_safe_call, [(_foundation_hash, s) for s in s6])
        f0res = f0r.get()
    errs = [r for r in [f0res] + t1 if "error" in r] + [h for h in t6h if isinstance(h, dict)]
    return {"stream_sha256": stream_digest([f0res] + t1) if not errs else None,
            "foundations_sha256": foundations_digest([r["foundation"] for r in t1] + t6h) if not errs else None,
            "errors": [e.get("error", "")[-500:] for e in errs], "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "affinity": sorted(os.sched_getaffinity(0))}


def _foundation_hash(seed: int) -> str:
    from ..formal import gen
    return gen.foundation(seed).foundation.hash


def kernel_isolation_scan() -> dict:
    """T8(a): imports and forbidden names in kernel.py."""
    from ..formal import kernel
    tree = ast.parse(Path(kernel.__file__).read_text())
    imports, names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imports.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    forbidden = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "os", "sys", "subprocess",
                 "socket", "system", "popen", "urlopen", "pathlib", "io", "shutil"}
    return {"imports": sorted(imports), "allowed": sorted({"__future__", "hashlib", "dataclasses"}),
            "forbidden_names_used": sorted(names & forbidden),
            "pass": imports <= {"__future__", "hashlib", "dataclasses"} and not (names & forbidden)}


def e11_formal_record() -> dict:
    """T8(b): an E11/v4 evidence record with a passing criterion on formal-kernel isolation."""
    from .provenance import EVIDENCE_DIR
    found = []
    for p in sorted(glob.glob(str(EVIDENCE_DIR / "E11*.json"))):
        try:
            d = json.loads(Path(p).read_text())
        except (OSError, ValueError):
            continue
        ver = str((d.get("procedure") or {}).get("version", ""))
        crit = [c for c in d.get("criteria", []) if "formal" in (str(c.get("id")) + str(c.get("description"))).lower()]
        found.append({"path": p, "version": ver, "verdict": d.get("verdict"),
                      "commit": (d.get("code") or {}).get("commit"),
                      "formal_criteria": [{"id": c.get("id"), "pass": c.get("pass")} for c in crit]})
    ok = [f for f in found if f["version"].startswith("E11/v4") and f["verdict"] == "PASS"
          and f["formal_criteria"] and all(c["pass"] for c in f["formal_criteria"])]
    return {"records": found, "pass": bool(ok),
            "note": None if ok else "no E11/v4 evidence record with a passing formal-kernel isolation criterion "
                                    "(E11/v4.1 as registered has none; WS-O must add and run it)"}


# ============================================================================================== run
def run(ctx: Context) -> dict:
    mode = "pilot" if ctx.pilot else "eval"
    scale = ctx.scale if ctx.scale in COUNTS else "full"
    n1, n6, limit = COUNTS[scale]
    s1, s6, sf0 = [SEED_T1[mode] + i for i in range(n1)], [SEED_T6[mode] + i for i in range(n6)], SEED_F0[mode]
    raw = str(ctx.raw_dir)
    pre = prerequisites()
    (Path(raw) / "foundations").mkdir(parents=True, exist_ok=True)
    (Path(raw) / "foundations" / "F0.mm").write_bytes(_f0()[0].text)
    ctx.log(f"E8/v1 mode={mode} scale={scale}: T1 seeds {s1[0]}..{s1[-1]}, T6 seeds {s6[0]}..{s6[-1]}, F0 seed {sf0}")
    tasks = [("F0T1", (sf0, limit, raw, True))] + [(f"T1:{s}", (s, raw, True, i < N_T4)) for i, s in enumerate(s1)] \
        + [("F0T6", ("F0", sf0, limit, raw))] + [(f"T6:{s}", (s, sf0, limit, raw)) for s in s6]
    fns = {"F0T1": f0_t1_unit, "T1": t1_unit, "F0T6": t6_unit, "T6": t6_unit}
    results = {}
    with mp.Pool(ctx.procs) as pool:
        futs = {k: pool.apply_async(_safe_call, ((fns[k.split(":")[0]], a),)) for k, a in tasks}
        for i, (k, f) in enumerate(futs.items()):
            results[k] = f.get()
            if (i + 1) % 25 == 0 or i + 1 == len(futs):
                ctx.log(f"  units {i + 1}/{len(futs)}")
    errors = {k: r["error"][-1500:] for k, r in results.items() if "error" in r}
    rows_dir = Path(raw) / "rows"                    # one cases.jsonl in unit order (F0 T1, T1 seeds, F0 T6, T6)
    with open(Path(raw) / "cases.jsonl", "w") as out:
        for k, _a in tasks:
            group, seed = ("T1", "F0") if k == "F0T1" else ("T6", "F0") if k == "F0T6" else k.split(":")
            f = rows_dir / f"{group}-{seed}.jsonl"
            if f.exists():
                out.write(f.read_text())
                f.unlink()
    if rows_dir.exists() and not any(rows_dir.iterdir()):
        rows_dir.rmdir()
    t1r = [results["F0T1"]] + [results[f"T1:{s}"] for s in s1]
    t6r = [results["F0T6"]] + [results[f"T6:{s}"] for s in s6]
    ok1 = [r for r in t1r if "error" not in r]
    ok6 = [r for r in t6r if "error" not in r]

    def tot(rs, key, field="count"):
        return sum(r[field].get(key, 0) for r in rs)

    def fails(rs, *keys):
        return {k: tot(rs, k, "fail") for k in keys}

    def examples(rs, *keys):
        return [e for r in rs for e in r["examples"] if any(f" {k}:" in e for k in keys)][:10]
    enforce = scale != "quick"
    # ---- T1
    fg = [r for r in ok1 if r["seed"] != "F0"]
    cov1 = {"fg_reference": tot(fg, "fg_reference"), "citing": tot(ok1, "citing"),
            "citing_foundations": sum(1 for r in fg if r["count"].get("citing", 0) > 0),
            "dv_theorems": tot(fg, "dv_theorems")}
    f1 = fails(ok1, "T1a", "T1b", "T1c", "T1d", "T1e")
    cov1_ok = all(cov1[k] >= v for k, v in MINIMA["T1"].items()) or not enforce
    c1 = criterion("E8.T1", "valid T1 theorems: kernel ACCEPT, both external verifiers accept, registries reverify and "
                   "round-trip, true in their model(s), reference theorems non-trivial; coverage minima",
                   {"failures": 0, "coverage": MINIMA["T1"], "coverage_enforced": enforce},
                   {"failures": f1, "coverage": cov1, "f0_corpus": tot(ok1, "f0_corpus"),
                    "reverified_entries": tot(ok1, "T1c_reverify"), "conditional_theorems": tot(ok1, "conditional"),
                    "examples": examples(ok1, "T1a", "T1b", "T1c",
                                                                                         "T1d", "T1e")},
                   not any(f1.values()) and cov1_ok and len(ok1) == len(t1r))
    # ---- T2
    cov2 = {op: tot(ok1, f"T2:{op}") for op in MINIMA["T2"]}
    f2 = fails(ok1, "T2a", "T2b")
    cov2_ok = all(cov2[k] >= v for k, v in MINIMA["T2"].items()) or not enforce
    c2 = criterion("E8.T2", "mutants: fixed-class operators REJECTed with an allowed reason; swap mutants: kernel = "
                   "unanimous external verdict", {"failures": 0, "coverage": MINIMA["T2"], "coverage_enforced": enforce},
                   {"failures": f2, "coverage": cov2, "swap_equivalent_valid": tot(ok1, "T2:swap_equivalent_valid"),
                    "examples": examples(ok1, "T2a", "T2b")}, not any(f2.values()) and cov2_ok)
    # ---- T3
    f3 = fails(ok1, "T3a", "T3a_tools", "T3b")
    n3b = tot(ok1, "T3b_scenarios")
    c3 = criterion("E8.T3", "self / forward citations REJECTed (kernel: forward_or_self_reference; both tools reject); "
                   "two-theorem cycles rejected in both orders, registries stay empty",
                   {"failures": 0, "cycle_scenarios": len(t1r)},
                   {"failures": f3, "circular_cases": tot(ok1, "T3a"), "cycle_scenarios": n3b,
                    "examples": examples(ok1, "T3a", "T3a_tools", "T3b")},
                   not any(f3.values()) and n3b == len(t1r))
    # ---- T4
    from ..formal import mmdiff
    f0fd = _f0()[0]
    probe = mmdiff.run_tools(f0fd.text.decode() + "cheat $a |- x = y $.\nthm.0 $p |- x = y $= vx vy cheat $.\n")
    f4 = fails(ok1, "T4a", "T4b", "T4c", "T4d")
    n4 = {k: tot(ok1, k) for k in ("T4a", "T4b", "T4c")}
    c4 = criterion("E8.T4", "declaration tokens -> malformed/declaration_token; re-pinned submissions -> "
                   "foundation_hash; foreign registry -> registry_foundation; smuggled dependency -> "
                   "foreign_dependency; conditional theorems flagged", {"failures": 0},
                   {"failures": f4, "cases": n4, "examples": examples(ok1, "T4a", "T4b", "T4c", "T4d"),
                    "probe_e_reported": {"mmverify_accepts_smuggled": probe["mmverify"][0],
                                         "knife_accepts_smuggled": probe["knife"][0]}},
                   not any(f4.values()) and all(n4.values()))
    # ---- T5
    f5 = fails(ok1, "T5a", "T5b")
    c5 = criterion("E8.T5", "budgets: s-1 -> UNKNOWN(steps), s -> ACCEPT, proof_len-1 -> UNKNOWN(proof_len); hash-chosen "
                   "budgets give UNKNOWN or the full verdict, never ACCEPT under a cap", {"violations": 0},
                   {"failures": f5, "checks": {"T5a": tot(ok1, "T5a"), "T5b": tot(ok1, "T5b")},
                    "examples": examples(ok1, "T5a", "T5b")}, not any(f5.values()) and tot(ok1, "T5b") > 0)
    # ---- T6
    cov6 = {"compared": tot(ok6, "compared"), "accept": tot(ok6, "accept"), "unknown": tot(ok6, "unknown"),
            "reasons": {r: tot(ok6, f"reason:{r}") for r in T6_REASONS}}
    f6 = tot(ok6, "T6", "fail")
    cov6_ok = (cov6["compared"] >= MINIMA["T6"]["compared"] and cov6["accept"] >= MINIMA["T6"]["accept"]
               and all(v >= MINIMA["T6"]["per_reason"] for v in cov6["reasons"].values())) or not enforce
    c6 = criterion("E8.T6", "kernel accept/reject = mmverify.py = metamath-knife on every case with a kernel verdict "
                   "(UNKNOWN excluded); coverage", {"disagreements": 0, "coverage": MINIMA["T6"],
                                                    "coverage_enforced": enforce},
                   {"disagreements": f6, "coverage": cov6, "examples": examples(ok6, "T6")},
                   f6 == 0 and cov6_ok and len(ok6) == len(t6r))
    # ---- T7
    main_stream = stream_digest(t1r) if not errors else None
    main_found = foundations_digest([r["foundation"] for r in t1r[1:]] + [r["foundation"] for r in t6r[1:]]) \
        if not errors else None
    aff = sorted(os.sched_getaffinity(0))
    halves = [aff[: max(1, len(aff) // 2)], aff[max(1, len(aff) // 2):] or aff[:1]]
    t7 = []
    procs = [None, None]
    queue = list(enumerate(T7_SEEDS))
    import time as _t
    while queue or any(procs):
        for slot in (0, 1):
            if procs[slot] is None and queue:
                i, hs = queue.pop(0)
                out = Path(raw) / "t7" / f"pythonhashseed-{hs}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                cpus = halves[slot]
                env = dict(os.environ, PYTHONHASHSEED=hs)
                cmd = [sys.executable, "-m", "crucible6.evalx.proc_e8", "--t7", "--scale", scale, "--mode", mode,
                       "--procs", str(len(cpus)), "--out", str(out)]
                errf = open(out.with_suffix(".stderr"), "wb")
                procs[slot] = (subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=errf,
                                                preexec_fn=lambda c=cpus: os.sched_setaffinity(0, c)), hs, cpus, out)
                errf.close()
        for slot in (0, 1):
            if procs[slot] is not None and procs[slot][0].poll() is not None:
                p, hs, cpus, out = procs[slot]
                err = out.with_suffix(".stderr").read_text(errors="replace")[-1000:]
                rec = json.loads(out.read_text()) if out.exists() else {"errors": [err]}
                rec.update(cpus=cpus, returncode=p.returncode)
                t7.append(rec)
                ctx.log(f"  T7 PYTHONHASHSEED={hs} cpus {cpus[0]}-{cpus[-1]}: stream {str(rec.get('stream_sha256'))[:16]}")
                procs[slot] = None
        _t.sleep(1)
    digs = {(r.get("stream_sha256"), r.get("foundations_sha256")) for r in t7} | {(main_stream, main_found)}
    c7 = criterion("E8.T7", "verdict-stream and foundation-hash digests identical in this run and in three processes "
                   "with PYTHONHASHSEED 0, 1, 12345 on two disjoint CPU sets", {"distinct_digests": 1},
                   {"main": {"stream_sha256": main_stream, "foundations_sha256": main_found},
                    "subprocesses": [{k: r.get(k) for k in ("pythonhashseed", "cpus", "stream_sha256",
                                                             "foundations_sha256", "returncode", "errors")} for r in t7],
                    "distinct_digests": len(digs)},
                   len(digs) == 1 and None not in next(iter(digs)) and len(t7) == 3)
    # ---- T8
    scan, e11 = kernel_isolation_scan(), e11_formal_record()
    c8 = criterion("E8.T8", "(a) kernel.py imports only __future__/hashlib/dataclasses, no file/process/network "
                   "access; (b) WS-O E11/v4 audit of formal-kernel isolation recorded and passed",
                   {"a": True, "b": True}, {"a": scan, "b": e11}, scan["pass"] and e11["pass"])
    criteria = [c1, c2, c3, c4, c5, c6, c7, c8]
    if errors:
        criteria.append(criterion("E8.units", "every unit completed without an exception", 0, len(errors), False,
                                  errors=errors))
    return {
        "criteria": criteria,
        "metrics": {"units": len(tasks), "unit_errors": len(errors), "mm_files": sum(r.get("n_mm", 0) for r in ok1 + ok6),
                    "t1_counts": {k: tot(ok1, k) for k in sorted({k for r in ok1 for k in r["count"]})},
                    "t6_counts": {k: tot(ok6, k) for k in sorted({k for r in ok6 for k in r["count"]})}},
        "config": {"mode": mode, "scale": scale, "beta_triv": {"FG": BETA_FG, "F0": BETA_F0}, "n_t4": N_T4,
                   "f0_limit": limit, "minima": MINIMA, "coverage_enforced": enforce,
                   "case_order": "T1 = reference then citing theorems; mutants(fd, entries, thm, seed, ci, per_op=2); "
                                 "T5(b) running case index over each T1 theorem followed by its mutants"},
        "seeds": {"T1": [s1[0], s1[-1]], "T6": [s6[0], s6[-1]], "F0": sf0,
                  "foundations": {str(r["seed"]): {k: r.get(k) for k in ("foundation", "seed_used", "tries")}
                                  for r in ok1 + ok6 if r["seed"] != "F0"}},
        "prerequisites": pre,
        "plan": "E8/v1 as registered (PROCEDURES.md section sha256 a2982099...)",
        "failures": [e for r in ok1 + ok6 for e in r["examples"]][:50] + [f"{k}: {v[-300:]}" for k, v in errors.items()],
    }


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="E8/v1 T7 recomputation (internal)")
    ap.add_argument("--t7", action="store_true", required=True)
    ap.add_argument("--scale", choices=sorted(COUNTS), required=True)
    ap.add_argument("--mode", choices=("eval", "pilot"), required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = t7_compute(a.scale, a.mode, a.procs)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
