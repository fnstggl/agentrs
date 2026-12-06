"""Metamath-subset proof kernel (contract v4 5.2-5.3, ruling N7). This file is the trusted base of crucible6.formal.

A **foundation** is a frozen canonical Metamath database: `$c`, `$v`, one global `$f` per variable (in `$v`
order), and axioms (`$a`, optionally inside a `${ $}` block with `$d` pairs and `$e` hypotheses). No `$p`, no
comments, no includes. Its identity is `sha256(canonical bytes)`; `Foundation(text)` refuses any non-canonical
byte string (the parse is re-serialised and must be equal).

A **submission** is `Theorem(foundation, stmt, ehyps, dv, proof)`. It declares nothing: no constant, variable,
`$f` or `$a`. Its proof is an uncompressed label sequence over: foundation `$f`/`$a` labels; `h.<i>` (its own
i-th essential hypothesis); `thm.<k>` (registry theorem k, which must satisfy k < len(registry)).

`verify(foundation, registry, thm, budget) -> Verdict` runs Metamath's RPN semantics with exact integer budgets:
a label costs 1 + len(the expression it pushes). Verdicts: ACCEPT(steps, deps, conditional), REJECT(reason) with
reason in REASONS, UNKNOWN(cap) when a cap in Budget is exceeded (never ACCEPT then). Pure, deterministic, no I/O.

Check order (it fixes which reason is reported): structure -> foundation/registry hash -> proof_len cap -> symbols,
dv and label syntax -> typecodes -> expr_len cap on stmt/ehyps -> label resolution in proof order -> the stack
machine (per step: underflow, $f typecodes, $e unification, $d, expr_len, steps, stack_depth) -> final stack.

Stricter than Metamath by design (documented in docs/status/H.json): the first symbol of a submitted statement or
hypothesis must be a typecode of the foundation (Metamath accepts any constant); statements have >= 2 symbols;
labels and math symbols are disjoint; foundation labels may not start with "thm." or "h.".
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

PROVABLE = "|-"
REASONS = ("malformed", "unknown_label", "forward_or_self_reference", "stack_underflow", "unification",
           "dv_violation", "final_stack", "typecode")
CAPS = ("steps", "proof_len", "stack_depth", "expr_len")
THM, HYP = "thm.", "h."
THEOREM_MAGIC = "c6thm/1"
DECL_TOKENS = frozenset(("$a", "$c", "$v", "$f", "${", "$}", "$(", "$)", "$[", "$]"))
_LABEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
_HEX = frozenset("0123456789abcdef")


class FormalError(ValueError):
    """Invalid or non-canonical foundation / submission text. args[0] is a stable detail code."""


def is_symbol(s) -> bool:
    return isinstance(s, str) and len(s) > 0 and "$" not in s and all(33 <= ord(c) <= 126 for c in s)


def is_label(s) -> bool:
    return isinstance(s, str) and len(s) > 0 and all(c in _LABEL_CHARS for c in s)


def _index(s: str, prefix: str):
    """k for a canonical "<prefix><k>" (decimal, no leading zero), else None."""
    if not s.startswith(prefix):
        return None
    d = s[len(prefix):]
    if not d.isdigit() or not d.isascii() or (len(d) > 1 and d[0] == "0"):
        return None
    return int(d)


@dataclass(frozen=True)
class Budget:
    """Integer caps; exceeding any gives UNKNOWN(cap)."""
    steps: int = 1 << 22          # total cost: sum over labels of 1 + len(pushed expression)
    proof_len: int = 1 << 16      # labels in the proof
    stack_depth: int = 1 << 12    # proof stack entries
    expr_len: int = 1 << 12       # symbols in any pushed expression (and in stmt / ehyps)


@dataclass(frozen=True)
class Verdict:
    status: str                   # "ACCEPT" | "REJECT" | "UNKNOWN"
    reason: str = ""              # REJECT: one of REASONS; UNKNOWN: one of CAPS
    detail: str = ""              # stable sub-code plus position, for audit only
    steps: int = 0                # kernel steps spent (exact)
    deps: tuple = ()              # ACCEPT: every foundation $a used, transitively through registry citations
    conditional: bool = False     # ACCEPT: the theorem has essential hypotheses (never an unconditional result)

    @property
    def accepted(self) -> bool:
        return self.status == "ACCEPT"


@dataclass(frozen=True)
class Frame:
    """An assertion as the stack machine uses it (Metamath's mandatory frame)."""
    label: str
    floats: tuple                 # ((typecode, var), ...) for the mandatory variables, in $f order
    ehyps: tuple                  # (stmt, ...)
    dv: tuple                     # ((a, b), ...) among mandatory variables
    stmt: tuple


@dataclass(frozen=True)
class Axiom:
    label: str
    ehyps: tuple                  # ((label, stmt), ...)
    dv: tuple                     # ((a, b), ...) canonical: a before b in $v order, sorted
    stmt: tuple


@dataclass(frozen=True)
class Theorem:
    """A declaration-free submission."""
    foundation: str               # sha256 hex of the foundation the statement is made in
    stmt: tuple
    ehyps: tuple = ()
    dv: tuple = ()                # ((a, b), ...) canonical as Axiom.dv
    proof: tuple = ()


def _frame(var_index, floats, label, ehyps, dv, stmt) -> Frame:
    mand = {s for e in ehyps + (stmt,) for s in e if s in var_index}
    fl = tuple((tc, v) for (_l, tc, v) in floats if v in mand)
    return Frame(label, fl, tuple(ehyps), tuple(p for p in dv if p[0] in mand and p[1] in mand), tuple(stmt))


def format_foundation(consts, vars_, floats, axioms) -> bytes:
    """Canonical bytes of a foundation (one statement per line, single spaces, '\\n' endings)."""
    out = ["$c " + " ".join(consts) + " $.", "$v " + " ".join(vars_) + " $."]
    out += [f"{lab} $f {tc} {v} $." for (lab, tc, v) in floats]
    for ax in axioms:
        body = f"{ax.label} $a {' '.join(ax.stmt)} $."
        if not ax.ehyps and not ax.dv:
            out.append(body)
            continue
        out.append("${")
        out += [f"$d {a} {b} $." for (a, b) in ax.dv]
        out += [f"{lab} $e {' '.join(e)} $." for (lab, e) in ax.ehyps]
        out += [body, "$}"]
    return ("\n".join(out) + "\n").encode("ascii")


class Foundation:
    """A parsed, validated, canonical foundation. `Foundation(text_bytes)`; identity `.hash`."""

    def __init__(self, text: bytes):
        if not isinstance(text, (bytes, bytearray)):
            raise FormalError("not_bytes")
        try:
            s = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            raise FormalError("not_ascii") from None
        if not s.endswith("\n"):
            raise FormalError("no_final_newline")
        rows = [r.split(" ") for r in s[:-1].split("\n")]
        if len(rows) < 2 or any("" in r for r in rows):
            raise FormalError("whitespace")
        consts, vars_ = self._decl(rows[0], "$c"), self._decl(rows[1], "$v")
        if len(set(consts)) != len(consts) or len(set(vars_)) != len(vars_) or set(consts) & set(vars_):
            raise FormalError("duplicate_symbol")
        if PROVABLE not in consts or not vars_:
            raise FormalError("missing_provable_or_vars")
        self.consts, self.vars, self.text = tuple(consts), tuple(vars_), bytes(text)
        self.symbols = frozenset(consts) | frozenset(vars_)
        self.var_index = {v: i for i, v in enumerate(vars_)}
        floats, i = [], 2
        for v in vars_:
            r = rows[i] if i < len(rows) else []
            if len(r) != 5 or r[1] != "$f" or r[4] != "$." or r[3] != v or r[2] not in consts:
                raise FormalError("float")
            floats.append((r[0], r[2], v))
            i += 1
        axioms = []
        while i < len(rows):
            ehyps, dv = [], []
            if rows[i] == ["${"]:
                i += 1
                while i < len(rows) and rows[i][0] == "$d":
                    r = rows[i]
                    if len(r) != 4 or r[3] != "$.":
                        raise FormalError("dv")
                    dv.append((r[1], r[2]))
                    i += 1
                while i < len(rows) and len(rows[i]) > 1 and rows[i][1] == "$e":
                    ehyps.append((rows[i][0], self._stmt(rows[i][2:])))
                    i += 1
                if i + 1 >= len(rows) or rows[i + 1] != ["$}"]:
                    raise FormalError("block")
            r = rows[i]
            if len(r) < 2 or r[1] != "$a":
                raise FormalError("statement")
            axioms.append(Axiom(r[0], tuple(ehyps), tuple(dv), self._stmt(r[2:])))
            i += 2 if (ehyps or dv) else 1
        self.floats, self.axioms = tuple(floats), tuple(axioms)
        self._validate()
        if format_foundation(self.consts, self.vars, self.floats, self.axioms) != self.text:
            raise FormalError("not_canonical")
        self.hash = hashlib.sha256(self.text).hexdigest()

    @staticmethod
    def _decl(row, kw):
        if len(row) < 3 or row[0] != kw or row[-1] != "$." or not all(is_symbol(t) for t in row[1:-1]):
            raise FormalError("declaration")
        return row[1:-1]

    def _stmt(self, toks):
        if len(toks) < 3 or toks[-1] != "$." or not all(t in self.symbols for t in toks[:-1]):
            raise FormalError("statement_symbols")
        if toks[0] not in self.consts:
            raise FormalError("statement_typecode")
        return tuple(toks[:-1])

    def _validate(self):
        labels = [f[0] for f in self.floats]
        for ax in self.axioms:
            labels += [lab for (lab, _e) in ax.ehyps] + [ax.label]
        if len(set(labels)) != len(labels):
            raise FormalError("duplicate_label")
        if any(not is_label(x) or x in self.symbols or x.startswith((THM, HYP)) for x in labels):
            raise FormalError("label")
        self.typecodes = frozenset([f[1] for f in self.floats] + [ax.stmt[0] for ax in self.axioms])
        self.sort = {v: tc for (_l, tc, v) in self.floats}
        self.labels = {lab: ("f", (tc, v)) for (lab, tc, v) in self.floats}
        for ax in self.axioms:
            if any(e[0] not in self.typecodes for (_l, e) in ax.ehyps):
                raise FormalError("hypothesis_typecode")
            mand = {s for e in [e for (_l, e) in ax.ehyps] + [ax.stmt] for s in e if s in self.var_index}
            for (a, b) in ax.dv:
                if a not in mand or b not in mand or self.var_index[a] >= self.var_index[b]:
                    raise FormalError("dv")
            if list(ax.dv) != sorted(set(ax.dv), key=lambda p: (self.var_index[p[0]], self.var_index[p[1]])):
                raise FormalError("dv_order")
            self.labels[ax.label] = ("a", _frame(self.var_index, self.floats, ax.label,
                                                 tuple(e for (_l, e) in ax.ehyps), ax.dv, ax.stmt))
        self.axiom_labels = frozenset(ax.label for ax in self.axioms)
        self.axiom_order = {ax.label: i for i, ax in enumerate(self.axioms)}


def format_theorem(thm: Theorem) -> str:
    """Canonical c6thm/1 text of a submission."""
    out = [f"{THEOREM_MAGIC} {thm.foundation}"]
    out += [f"$d {a} {b} $." for (a, b) in thm.dv]
    out += [f"$e {' '.join(e)} $." for e in thm.ehyps]
    out.append(f"$p {' '.join(thm.stmt)} $= {' '.join(thm.proof)} $." if thm.proof else
               f"$p {' '.join(thm.stmt)} $= $.")
    return "\n".join(out) + "\n"


def parse_theorem(text: str) -> Theorem:
    """Strict parse of c6thm/1 text. Any declaration token anywhere -> FormalError('declaration_token')."""
    if not isinstance(text, str) or not text.isascii() or not text.endswith("\n"):
        raise FormalError("text")
    rows = [r.split(" ") for r in text[:-1].split("\n")]
    if any(t in DECL_TOKENS for r in rows for t in r):
        raise FormalError("declaration_token")
    if any("" in r for r in rows) or len(rows) < 2 or len(rows[0]) != 2 or rows[0][0] != THEOREM_MAGIC:
        raise FormalError("syntax")
    dv, ehyps, i = [], [], 1
    while i < len(rows) - 1 and rows[i][0] == "$d":
        if len(rows[i]) != 4 or rows[i][3] != "$.":
            raise FormalError("syntax")
        dv.append((rows[i][1], rows[i][2]))
        i += 1
    while i < len(rows) - 1 and rows[i][0] == "$e":
        if rows[i][-1] != "$.":
            raise FormalError("syntax")
        ehyps.append(tuple(rows[i][1:-1]))
        i += 1
    r = rows[i] if i == len(rows) - 1 else []
    if len(r) < 4 or r[0] != "$p" or r[-1] != "$." or "$=" not in r:
        raise FormalError("syntax")
    k = r.index("$=")
    thm = Theorem(rows[0][1], tuple(r[1:k]), tuple(ehyps), tuple(dv), tuple(r[k + 1:-1]))
    if any(t.startswith("$") for t in thm.stmt + thm.proof + sum(thm.ehyps, ()) + sum(thm.dv, ())):
        raise FormalError("syntax")
    if format_theorem(thm) != text:
        raise FormalError("not_canonical")
    return thm


def _reject(reason, detail, steps=0):
    return Verdict("REJECT", reason, detail, steps)


def _unknown(cap, detail, steps=0):
    return Verdict("UNKNOWN", cap, detail, steps)


def _check_input(fd: Foundation, registry, thm: Theorem, budget: Budget):
    """Static checks before the stack machine; returns a Verdict or None."""
    def tup(x, n=None):
        return isinstance(x, tuple) and (n is None or len(x) == n)
    if not (tup(thm.stmt) and tup(thm.ehyps) and all(tup(e) for e in thm.ehyps) and tup(thm.dv)
            and all(tup(p, 2) for p in thm.dv) and tup(thm.proof)):
        return _reject("malformed", "structure")
    if not (isinstance(thm.foundation, str) and len(thm.foundation) == 64 and set(thm.foundation) <= _HEX):
        return _reject("malformed", "foundation_hash_format")
    if thm.foundation != fd.hash:
        return _reject("malformed", "foundation_hash")
    if getattr(registry, "foundation", None) != fd.hash:
        return _reject("malformed", "registry_foundation")
    if len(thm.proof) > budget.proof_len:
        return _unknown("proof_len", f"proof_len={len(thm.proof)}")
    for e in (thm.stmt,) + thm.ehyps:
        if not all(is_symbol(s) for s in e):
            return _reject("malformed", "symbol")
        if not all(s in fd.symbols for s in e):
            return _reject("malformed", "undeclared_symbol")
        if len(e) < 2:
            return _reject("malformed", "short_statement")
    vi = fd.var_index
    if any(not isinstance(a, str) or not isinstance(b, str) for (a, b) in thm.dv) or \
            any(a not in vi or b not in vi or vi[a] >= vi[b] for (a, b) in thm.dv) or \
            list(thm.dv) != sorted(set(thm.dv), key=lambda p: (vi[p[0]], vi[p[1]])):
        return _reject("malformed", "dv_format")
    if not all(is_label(x) for x in thm.proof):
        return _reject("malformed", "label_format")
    for e in (thm.stmt,) + thm.ehyps:
        if e[0] not in fd.typecodes:
            return _reject("typecode", f"statement_typecode {e[0]}")
    if max(len(e) for e in (thm.stmt,) + thm.ehyps) > budget.expr_len:
        return _unknown("expr_len", "statement")
    return None


def resolve(fd: Foundation, registry, thm: Theorem):
    """Map each proof label to ('h', expr) or ('a', Frame, deps); first failure in proof order -> Verdict."""
    entries, cache, out = registry.entries, {}, []
    n = len(entries)
    for pos, lab in enumerate(thm.proof):
        got = fd.labels.get(lab)
        if got is not None:
            out.append(("h", got[1]) if got[0] == "f" else ("a", got[1], (lab,)))
            continue
        i = _index(lab, HYP)
        if i is not None and i < len(thm.ehyps):
            out.append(("h", thm.ehyps[i]))
            continue
        k = _index(lab, THM)
        if k is None:
            return _reject("unknown_label", f"{lab}@{pos}")
        if k >= n:
            return _reject("forward_or_self_reference", f"{lab}@{pos} registry_len={n}")
        if k not in cache:
            e = entries[k]
            if not set(e.deps) <= fd.axiom_labels:
                return _reject("malformed", f"foreign_dependency {lab}@{pos}")
            cache[k] = ("a", _frame(fd.var_index, fd.floats, lab, tuple(e.ehyps), tuple(e.dv), tuple(e.stmt)),
                        tuple(e.deps))
        out.append(cache[k])
    return out


def verify(fd: Foundation, registry, thm: Theorem, budget: Budget = Budget()) -> Verdict:
    """Check a declaration-free submission against a pinned foundation and an append-only registry.

    `registry` needs `.foundation` (hash) and `.entries` (sequence; entry k has stmt, ehyps, dv, deps). Entries
    are trusted to be kernel-accepted (crucible6.formal.registry only appends ACCEPTed theorems and re-verifies on
    load); only entries with index < len(entries) can be cited."""
    if not isinstance(thm, Theorem) or not isinstance(fd, Foundation) or not isinstance(budget, Budget):
        return _reject("malformed", "types")
    bad = _check_input(fd, registry, thm, budget)
    if bad is not None:
        return bad
    steps_ = resolve(fd, registry, thm)
    if isinstance(steps_, Verdict):
        return steps_
    dvset, stack, steps, deps = frozenset(thm.dv), [], 0, set()
    for pos, st in enumerate(steps_):
        r = step(fd, st, stack, dvset, budget, steps, pos)
        if isinstance(r, Verdict):
            return r
        steps = r
        if st[0] == "a":
            deps.update(st[2])
    if len(stack) != 1 or stack[0] != thm.stmt:
        return _reject("final_stack", f"entries={len(stack)}", steps)
    return Verdict("ACCEPT", "", "", steps, tuple(sorted(deps, key=fd.axiom_order.__getitem__)), bool(thm.ehyps))


def step(fd: Foundation, st, stack: list, dvset, budget: Budget, steps: int, pos: int = 0):
    """Apply one resolved label (from resolve) to `stack` in place; returns the new step count or a Verdict.
    Order: underflow, $f typecodes, $e unification, $d, expr_len, steps, stack_depth."""
    vi = fd.var_index
    if st[0] == "h":
        expr = st[1]
        cost = 1 + len(expr)
        if steps + cost > budget.steps:
            return _unknown("steps", f"@{pos}", steps)
        stack.append(expr)
    else:
        fr = st[1]
        nf = len(fr.floats)
        base = len(stack) - nf - len(fr.ehyps)
        if base < 0:
            return _reject("stack_underflow", f"{fr.label}@{pos}", steps)
        sub = {}
        for j, (tc, v) in enumerate(fr.floats):
            entry = stack[base + j]
            if entry[0] != tc:
                return _reject("typecode", f"{fr.label}@{pos} float {v}", steps)
            sub[v] = entry[1:]
        for j, h in enumerate(fr.ehyps):
            entry = stack[base + nf + j]
            if sum(len(sub[s]) if s in sub else 1 for s in h) != len(entry) or _subst(h, sub) != entry:
                return _reject("unification", f"{fr.label}@{pos} ehyp {j}", steps)
        for (x, y) in fr.dv:
            xs = sorted({s for s in sub[x] if s in vi}, key=vi.__getitem__)
            ys = sorted({s for s in sub[y] if s in vi}, key=vi.__getitem__)
            for a in xs:
                for b in ys:
                    if a == b or ((a, b) if vi[a] < vi[b] else (b, a)) not in dvset:
                        return _reject("dv_violation", f"{fr.label}@{pos} {a},{b}", steps)
        n_out = sum(len(sub[s]) if s in sub else 1 for s in fr.stmt)
        if n_out > budget.expr_len:
            return _unknown("expr_len", f"@{pos}", steps)
        cost = 1 + n_out
        if steps + cost > budget.steps:
            return _unknown("steps", f"@{pos}", steps)
        del stack[base:]
        stack.append(_subst(fr.stmt, sub))
    if len(stack) > budget.stack_depth:
        return _unknown("stack_depth", f"@{pos}", steps + cost)
    return steps + cost


def _subst(expr, sub) -> tuple:
    out = []
    for s in expr:
        if s in sub:
            out.extend(sub[s])
        else:
            out.append(s)
    return tuple(out)


def verify_text(fd: Foundation, registry, text: str, budget: Budget = Budget()) -> Verdict:
    """verify() of c6thm/1 text; any text error (including a declaration token) is REJECT(malformed)."""
    try:
        thm = parse_theorem(text)
    except FormalError as e:
        return _reject("malformed", str(e.args[0]))
    return verify(fd, registry, thm, budget)


def reverify(fd: Foundation, registry_prefix, entry, budget: Budget = Budget()) -> Verdict:
    """Re-check a registry entry from scratch against the registry prefix before it (len == entry.index).
    ACCEPT only if the proof hash, the proof and the recorded deps all agree."""
    if len(registry_prefix.entries) != entry.index:
        return _reject("malformed", "prefix_length")
    thm = Theorem(fd.hash, tuple(entry.stmt), tuple(entry.ehyps), tuple(entry.dv), tuple(entry.proof))
    if hashlib.sha256(format_theorem(thm).encode("ascii")).hexdigest() != entry.proof_hash:
        return _reject("malformed", "proof_hash")
    v = verify(fd, registry_prefix, thm, budget)
    if v.accepted and tuple(v.deps) != tuple(entry.deps):
        return _reject("malformed", "deps_mismatch", v.steps)
    return v
