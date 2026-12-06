"""Metamath-subset proof kernel (contract v4 5.2-5.3, rulings N7, N16): the trusted base of crucible6.formal.

Foundation: frozen canonical database ($c, $v, one global $f per variable in $v order, $a optionally in ${ $} with
sorted $d pairs and $e), identity sha256(bytes). Theorem: a declaration-free submission citing foundation $f/$a
labels, h.<i> (own hypotheses), thm.<k> (registry, k < len). verify(): Metamath RPN semantics; a label costs 1 +
len(pushed expression); ACCEPT(steps, deps, conditional) | REJECT(REASONS) | UNKNOWN(CAPS; never ACCEPT then).
Order: types, budget, foundation integrity -> hashes -> proof_len, hyps -> symbols, dv, labels -> typecodes ->
expr_len -> labels in proof order -> per step underflow, $f typecode, $e unification, $d, expr_len, steps, depth.
Trust boundary (C6-FORM-1): verify / verify_text never raise; inputs must be exactly the kernel classes over plain
str/tuple/int data; a Foundation is immutable (shallowly: code that mutates kernel objects is out of scope) and
re-hashed per call; registries are read once. Pure, deterministic, no I/O. Stricter than Metamath (H.json):
typecodes of statements must be foundation typecodes; >= 2 symbols; labels and symbols disjoint; no foundation
label starts with "thm." or "h."; indices have <= 18 digits.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

PROVABLE = "|-"
REASONS = ("malformed", "unknown_label", "forward_or_self_reference", "stack_underflow", "unification",
           "dv_violation", "final_stack", "typecode")
CAPS = ("steps", "proof_len", "stack_depth", "expr_len", "hyps", "text_len")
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
    """k for a canonical "<prefix><k>" (ASCII decimal, no leading zero, <= 18 digits); -1 if longer; else None."""
    if not s.startswith(prefix):
        return None
    d = s[len(prefix):]
    if not d.isascii() or not d.isdigit() or (len(d) > 1 and d[0] == "0"):
        return None
    return int(d) if len(d) <= 18 else -1


@dataclass(frozen=True)
class Budget:
    """Integer caps; exceeding any gives UNKNOWN(cap)."""
    steps: int = 1 << 22          # total cost: sum over labels of 1 + len(pushed expression)
    proof_len: int = 1 << 16      # labels in the proof
    stack_depth: int = 1 << 12    # proof stack entries
    expr_len: int = 1 << 12       # symbols in any pushed expression (and in stmt / ehyps)
    hyps: int = 1 << 16           # $e hypotheses + $d pairs of the submission
    text_len: int = 1 << 24       # characters of a c6thm/1 text (verify_text)

    def ok(self) -> bool:
        return type(self) is Budget and all(type(getattr(self, f)) is int and getattr(self, f) >= 0 for f in CAPS)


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


class _RO(dict):                       # a read-only dict (Foundation tables)
    def _no(self, *a, **k):
        raise TypeError("read-only")
    __setitem__ = __delitem__ = update = pop = popitem = clear = setdefault = __ior__ = _no


class Foundation:
    """A parsed, validated, canonical foundation. `Foundation(text_bytes)`; identity `.hash`. Immutable."""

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
        for k in ("var_index", "sort", "labels", "axiom_order"):
            setattr(self, k, _RO(getattr(self, k)))
        self._frozen = True

    def __setattr__(self, k, v):
        if getattr(self, "_frozen", False):
            raise AttributeError("Foundation is immutable")
        object.__setattr__(self, k, v)
    __delattr__ = __setattr__                      # deleting raises too (missing argument)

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
    out.append(f"$p {' '.join(thm.stmt)} $= " + "".join(x + " " for x in thm.proof) + "$.")
    return "\n".join(out) + "\n"


def parse_theorem(text: str) -> Theorem:
    """Strict parse of c6thm/1 text. Any declaration token anywhere -> FormalError('declaration_token')."""
    if type(text) is not str or not text.isascii() or not text.endswith("\n"):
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
    if any(t.startswith("$") for part in (thm.stmt, thm.proof) + thm.ehyps + thm.dv for t in part):
        raise FormalError("syntax")
    if format_theorem(thm) != text:
        raise FormalError("not_canonical")
    return thm


def _reject(reason, detail, steps=0):
    return Verdict("REJECT", reason, detail, steps)


def _unknown(cap, detail, steps=0):
    return Verdict("UNKNOWN", cap, detail, steps)


def _strs(x) -> bool:          # exactly a tuple of exactly str (no subclasses with custom equality)
    return type(x) is tuple and all(type(s) is str for s in x)


def _registry(registry):
    """(foundation hash, entries tuple) read once from a registry object, or a Verdict; never raises."""
    try:
        f, ents = registry.foundation, registry.entries
        if type(f) is str and type(ents) in (tuple, list):
            return f, tuple(ents)
    except (Exception, SystemExit):                     # noqa: BLE001 - any registry object gets a verdict
        pass
    return _reject("malformed", "registry_entries")


def _check_input(fd: Foundation, rf: str, thm: Theorem, budget: Budget):
    """Static checks before the stack machine; returns a Verdict or None."""
    if not (_strs(thm.stmt) and _strs(thm.proof) and type(thm.ehyps) is tuple and all(_strs(e) for e in thm.ehyps)
            and type(thm.dv) is tuple and all(_strs(p) and len(p) == 2 for p in thm.dv)):
        return _reject("malformed", "structure")
    if not (type(thm.foundation) is str and len(thm.foundation) == 64 and set(thm.foundation) <= _HEX):
        return _reject("malformed", "foundation_hash_format")
    if thm.foundation != fd.hash:
        return _reject("malformed", "foundation_hash")
    if rf != fd.hash:
        return _reject("malformed", "registry_foundation")
    if len(thm.proof) > budget.proof_len:
        return _unknown("proof_len", f"proof_len={len(thm.proof)}")
    if len(thm.ehyps) + len(thm.dv) > budget.hyps:
        return _unknown("hyps", f"hyps={len(thm.ehyps) + len(thm.dv)}")
    for e in (thm.stmt,) + thm.ehyps:
        if not all(is_symbol(s) for s in e):
            return _reject("malformed", "symbol")
        if not all(s in fd.symbols for s in e):
            return _reject("malformed", "undeclared_symbol")
        if len(e) < 2:
            return _reject("malformed", "short_statement")
    vi = fd.var_index
    if any(a not in vi or b not in vi or vi[a] >= vi[b] for (a, b) in thm.dv) or \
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


def _entry(fd: Foundation, e, lab: str):
    """('a', Frame, deps) for a registry entry holding plain data, else a detail string."""
    try:
        stmt, ehyps, dv, deps = e.stmt, e.ehyps, e.dv, e.deps
    except Exception:                                   # noqa: BLE001
        return "registry_entry"
    if not (_strs(stmt) and _strs(deps) and type(ehyps) is tuple and all(_strs(h) for h in ehyps)
            and type(dv) is tuple and all(_strs(p) and len(p) == 2 for p in dv)):
        return "registry_entry"
    if not set(deps) <= fd.axiom_labels:
        return "foreign_dependency"
    return "a", _frame(fd.var_index, fd.floats, lab, ehyps, dv, stmt), deps


def resolve(fd: Foundation, registry, thm: Theorem, snap=None):
    """Map each proof label to ('h', expr) or ('a', Frame, deps); first failure in proof order -> Verdict."""
    reg = snap or _registry(registry)
    if isinstance(reg, Verdict):
        return reg
    entries, cache, out = reg[1], {}, []
    n = len(entries)
    for pos, lab in enumerate(thm.proof):
        got = fd.labels.get(lab)
        if got is not None:
            out.append(("h", got[1]) if got[0] == "f" else ("a", got[1], (lab,)))
            continue
        i, k = _index(lab, HYP), _index(lab, THM)
        if i == -1 or k == -1:
            return _reject("malformed", f"index_length @{pos}")
        if i is not None and i < len(thm.ehyps):
            out.append(("h", thm.ehyps[i]))
            continue
        if k is None:
            return _reject("unknown_label", f"{lab}@{pos}")
        if k >= n:
            return _reject("forward_or_self_reference", f"{lab}@{pos} registry_len={n}")
        if k not in cache:
            cache[k] = _entry(fd, entries[k], lab)
            if type(cache[k]) is str:
                return _reject("malformed", f"{cache[k]} {lab}@{pos}")
        out.append(cache[k])
    return out


def verify(fd: Foundation, registry, thm: Theorem, budget: Budget = Budget()) -> Verdict:
    """`registry`: .foundation (hash) and .entries (entry k: stmt, ehyps, dv, deps; trusted to be kernel-accepted:
    crucible6.formal.registry appends only ACCEPTs and replays on load). Never raises: an internal error (e.g. an
    uninitialised object) is REJECT malformed, never ACCEPT."""
    try:
        return _verify(fd, registry, thm, budget)
    except Exception as e:                              # noqa: BLE001
        return _reject("malformed", f"internal {type(e).__name__}")


def _verify(fd, registry, thm, budget) -> Verdict:
    if type(thm) is not Theorem or type(fd) is not Foundation or type(budget) is not Budget:
        return _reject("malformed", "types")
    if not budget.ok():
        return _reject("malformed", "budget")
    if type(fd.text) is not bytes or hashlib.sha256(fd.text).hexdigest() != fd.hash:
        return _reject("malformed", "foundation_integrity")
    reg = _registry(registry)
    if isinstance(reg, Verdict):
        return reg
    bad = _check_input(fd, reg[0], thm, budget)
    if bad is not None:
        return bad
    steps_ = resolve(fd, registry, thm, reg)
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
    """Apply one resolved label (from resolve) to `stack` in place; returns the new step count or a Verdict."""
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
    return tuple(t for s in expr for t in (sub[s] if s in sub else (s,)))


def verify_text(fd: Foundation, registry, text: str, budget: Budget = Budget()) -> Verdict:
    """verify() of c6thm/1 text (text errors -> REJECT malformed; > budget.text_len -> UNKNOWN; linear parse)."""
    if type(budget) is not Budget or not budget.ok():
        return _reject("malformed", "budget")
    if type(text) is not str:
        return _reject("malformed", "text")
    if len(text) > budget.text_len:
        return _unknown("text_len", f"len={len(text)}")
    try:
        thm = parse_theorem(text)
    except Exception as e:                              # noqa: BLE001 - FormalError, or internal (never ACCEPT)
        return _reject("malformed", str(e.args[0]) if isinstance(e, FormalError) else "internal")
    return verify(fd, registry, thm, budget)


def reverify(fd: Foundation, registry_prefix, entry, budget: Budget = Budget()) -> Verdict:
    """Re-check an entry against the registry prefix before it; ACCEPT only if proof hash, proof and deps agree."""
    if len(registry_prefix.entries) != entry.index:
        return _reject("malformed", "prefix_length")
    thm = Theorem(fd.hash, tuple(entry.stmt), tuple(entry.ehyps), tuple(entry.dv), tuple(entry.proof))
    if hashlib.sha256(format_theorem(thm).encode("ascii")).hexdigest() != entry.proof_hash:
        return _reject("malformed", "proof_hash")
    v = verify(fd, registry_prefix, thm, budget)
    if v.accepted and tuple(v.deps) != tuple(entry.deps):
        return _reject("malformed", "deps_mismatch", v.steps)
    return v
