"""Differential testing of the kernel against mmverify.py and metamath-knife (contract v4 5.6 T2, T4, T6).

`to_mm(fd, entries, thm)` translates one case into a full Metamath database: the foundation text, then each
registry entry k as `${ $d.. thm.k.h.i $e.. thm.k $p .. $}`, then the submission as `thm.n` (n = len(entries)).
Proof labels `h.i` become `thm.n.h.i`; every other label is kept, so unknown, inactive (`mp.1`), forward and self
citations stay what they are. The external tools are run as separate processes on the file
(`python3 -I mmverify.py FILE`, `metamath-knife --verify FILE`); a tool ACCEPTs iff it exits 0.

Tool locations (pinned, see docs/env/formal-tools.json): $C6_FORMAL_TOOLS or /workspace/crucible6-work/formal-tools.
`cases_for(...)` builds the development / E8-style case set of one foundation: reference proofs (with and without
registry citations), the F0 corpus where applicable, every mutation operator, and random label sequences.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

from . import kernel
from .kernel import HYP, Theorem, _index
from .rand import PH_CASES, STREAM_FORMAL, Draws, hash4

TOOLS = os.environ.get("C6_FORMAL_TOOLS", "/workspace/crucible6-work/formal-tools")
MMVERIFY = os.path.join(TOOLS, "src", "mmverify.py", "mmverify.py")
KNIFE = os.path.join(TOOLS, "bin", "metamath-knife")


def tools_available() -> dict:
    return {"mmverify": os.path.isfile(MMVERIFY), "knife": os.path.isfile(KNIFE) and os.access(KNIFE, os.X_OK)}


def _block(label: str, stmt, ehyps, dv, proof) -> list:
    out = ["${"] + [f"$d {a} {b} $." for (a, b) in dv]
    out += [f"{label}.h.{i} $e {' '.join(h)} $." for i, h in enumerate(ehyps)]
    pl = [f"{label}.{lab}" if _index(lab, HYP) is not None else lab for lab in proof]
    out += [f"{label} $p {' '.join(stmt)} $= {' '.join(pl)} $.", "$}"]
    return out


def to_mm(fd, entries, thm: Theorem) -> str:
    out = [fd.text.decode("ascii").rstrip("\n")]
    for e in entries:
        out += _block(f"thm.{e.index}", e.stmt, e.ehyps, e.dv, e.proof)
    out += _block(f"thm.{len(entries)}", thm.stmt, thm.ehyps, thm.dv, thm.proof)
    return "\n".join(out) + "\n"


def _classify(tool: str, rc, out: str) -> str:
    """accept / reject (a clean verdict) / crash (anything else)."""
    if tool == "mmverify":
        if rc == 0:
            return "accept"
        last = [ln for ln in out.strip().splitlines() if ln.strip()][-1:] or [""]
        return "reject" if last[0].startswith(("MMError", "__main__.MMError", "MMKeyError", "__main__.MMKeyError")) \
            else "crash"
    m = re.search(r"(?:^|\s)(\d+) diagnostics issued", out)       # parse the count (R2 N6)
    if rc == 0 and m is not None and int(m.group(1)) == 0:
        return "accept"
    return "reject" if rc == 1 and m is not None and int(m.group(1)) > 0 else "crash"


def run_tools(mm_text: str, workdir: str = None, timeout: float = 120.0) -> dict:
    """{'mmverify': (ok, tail, status), 'knife': (ok, tail, status)} with status accept / reject / crash /
    timeout (ok = status == 'accept'); a tool that is missing is omitted. Never raises on tool failure."""
    av = tools_available()
    res = {}
    with tempfile.TemporaryDirectory(dir=workdir) as td:
        path = os.path.join(td, "case.mm")
        with open(path, "w", encoding="ascii") as fh:
            fh.write(mm_text)
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
        for tool, cmd, ok in (("mmverify", [sys.executable, "-I", MMVERIFY, path], av["mmverify"]),
                              ("knife", [KNIFE, "--verify", path], av["knife"])):
            if not ok:
                continue
            try:
                r = subprocess.run(cmd, cwd=td, capture_output=True, text=True, timeout=timeout, env=env)
                out = r.stdout + r.stderr
                st = _classify(tool, r.returncode, out)
            except subprocess.TimeoutExpired:
                out, st = "timeout", "timeout"
            res[tool] = (st == "accept", out[-300:], st)
    return res


def random_proof(fd, entries, thm: Theorem, d: Draws, max_len: int = 40) -> Theorem:
    """A random label sequence over the labels the submission may cite (plus occasional invalid ones)."""
    labels = [lab for (lab, _tc, _v) in fd.floats] + [ax.label for ax in fd.axioms]
    labels += [f"h.{i}" for i in range(len(thm.ehyps))] + [f"thm.{e.index}" for e in entries]
    extra = [f"thm.{len(entries)}", f"thm.{len(entries) + 1}", "h.9", "nolabel"] + \
        [lab for ax in fd.axioms for (lab, _e) in ax.ehyps][:2]
    n = 1 + d.below(max_len)
    p = [extra[d.below(len(extra))] if d.below(16) == 0 else labels[d.below(len(labels))] for _ in range(n)]
    return Theorem(thm.foundation, thm.stmt, thm.ehyps, thm.dv, tuple(p))


def t1_theorems(fd, seed: int, sat, n_ref: int = 8, n_cite: int = 4, beta_triv: int = 200):
    """E8 T1 theorems of one generated foundation: (reference theorems, registry R_s of the first 3 of them,
    citing theorems). Reference: `reference_theorems(fd, seed, n_ref, beta_triv)`; citing: the first n_cite of
    `reference_theorems(fd, seed + 1, 3 * n_cite, beta_triv, registry=R_s)` whose proof cites some thm.k."""
    from .provers import reference_theorems
    from .registry import Registry
    refs = [t for t, _s in reference_theorems(fd, seed, n_ref, beta_triv, sat=sat)]
    reg = Registry(fd)
    for t in refs[:3]:
        reg.submit(t)
    cites = []
    if len(reg):
        for t, _s in reference_theorems(fd, seed + 1, 3 * n_cite, beta_triv, sat=sat, registry=reg):
            if any(lab.startswith(kernel.THM) for lab in t.proof):
                cites.append(t)
            if len(cites) >= n_cite:
                break
    return refs, reg, cites


def cases_for(fd, seed: int, n_ref: int = 8, n_cite: int = 4, n_random: int = 6, beta_triv: int = 200,
              extra=(), n_sat: int = 4):
    """Cases of one foundation: [(kind, op, entries, Theorem)]. kind in valid (reference prover) / valid_cite
    (reference prover citing registry entries) / valid_sat (trivial-prover items, cheap proofs) / mutant /
    random / circular (E8 T3 self and forward citations of every 4th valid case). extra: [(entries, Theorem)]
    valid cases supplied by the caller (e.g. the F0 corpus)."""
    from .mutate import circular, mutants
    from .provers import Saturation
    sat = Saturation(fd, beta_triv)
    refs, reg, cites = t1_theorems(fd, seed, sat, n_ref, n_cite, beta_triv)
    out = [("valid", "", (), t) for t in refs] + [("valid_cite", "", reg.entries, t) for t in cites]
    if n_sat and sat.items:
        from .logic import node_theorem
        from .provers import materialize
        stride = max(1, len(sat.items) // n_sat)
        for it in sat.items[stride - 1::stride][:n_sat]:
            out.append(("valid_sat", "", (), node_theorem(sat.g, sat.rule_by_label, materialize(it, {}))))
    out += [("valid", "", e, t) for e, t in extra]
    valid = list(out)
    for ci, (_k, _o, e, t) in enumerate(valid):
        out += [("mutant", op, e, m) for op, _k2, m in mutants(fd, e, t, seed, ci)]
        if ci % 4 == 0:
            out += [("circular", name, e, m) for name, m in circular(e, t)]
    d = Draws(hash4(seed, PH_CASES, STREAM_FORMAL, 0), PH_CASES)
    for _r in range(n_random):
        _k, _o, e, t = valid[d.below(len(valid))] if valid else ("", "", (), None)
        if t is not None:
            out.append(("random", "", e, random_proof(fd, e, t, d)))
    return out


def f0_cases(seed: int, n_random: int = 40, limit: int = None):
    """E8 T6 cases of F0: the corpus in registry order (valid / valid_cite), each theorem's per_op = 2 mutants
    (mutants(..., seed, corpus index)) and circular variants, then n_random random label sequences drawn with
    Draws(seed, PH_CASES). limit: only the first `limit` corpus theorems (quick scale)."""
    from . import f0
    from .mutate import circular, mutants
    fd = f0.load_f0()
    items, reg = f0.corpus()
    items = items[:limit] if limit else items
    cases = []
    for i, (_n, t, _v) in enumerate(items):
        e = reg.prefix(i).entries
        cases.append(("valid" if not e else "valid_cite", "", e, t))
        cases += [("mutant", op, e, m) for op, _k, m in mutants(fd, e, t, seed, i, per_op=2)]
        cases += [("circular", name, e, m) for name, m in circular(e, t)]
    d = Draws(seed, PH_CASES)
    for _r in range(n_random):
        i = d.below(len(items))
        e = reg.prefix(i).entries
        cases.append(("random", "", e, random_proof(fd, e, items[i][1], d)))
    return cases
