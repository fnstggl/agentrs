"""crucible6.formal.kernel: acceptance, every rejection class, circularity, smuggling, budgets, determinism,
purity and size (contract v4 5.3, 5.6 T1-T5, T7, T8; ruling N7)."""
from __future__ import annotations

import ast
import hashlib
import os
import random
import subprocess
import sys

import pytest

from crucible6.formal import kernel
from crucible6.formal.kernel import Budget, Foundation, FormalError, Theorem, verify, verify_text
from crucible6.formal.registry import Registry, RegistryView
from formal_helpers import DV_TEXT, corpus, empty, f0fd, f0_valid, thm

KERNEL_PATH = kernel.__file__
ID_PROOF = ("wph wph wph wi wi wph wph wi wph wph ax-1 wph wph wph wi wph wi wi wph wph wph wi wi wph wph wi wi "
            "wph wph wph wi ax-1 wph wph wph wi wph ax-2 ax-mp ax-mp")


def test_kernel_size_and_purity():
    src = open(KERNEL_PATH).read()
    assert len(src.splitlines()) <= 500
    imported = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert imported <= {"__future__", "hashlib", "dataclasses"}
    for bad in ("open(", "exec(", "eval(", "__import__", "time.", "random"):
        assert bad not in src


def test_f0_pinned():
    fd = f0fd()
    assert fd.hash == "935dc5aeb86eeae16e1c8fb14c6a0435c09becdf75839febc9b2c4b087541ca8"
    n_labels = len(fd.labels) + sum(len(ax.ehyps) for ax in fd.axioms)
    assert n_labels == 32
    assert fd.hash == hashlib.sha256(fd.text).hexdigest()


@pytest.mark.parametrize("edit", [
    lambda t: t.replace(b"\n", b"\n ", 1),                       # leading space
    lambda t: t[:-1],                                            # no final newline
    lambda t: t.replace(b"$v ph", b"$v  ph"),                    # double space
    lambda t: t + b"$( comment $)\n",                             # comment
    lambda t: t + b"th1 $p |- x = x $= vx ax-eqr $.\n",           # $p in a foundation
    lambda t: t.replace(b"wph $f wff ph $.\nwps $f wff ps $.", b"wps $f wff ps $.\nwph $f wff ph $."),
    lambda t: t.replace(b"ax-1 $a", b"wph $a"),                   # duplicate label
    lambda t: t.replace(b"ax-1 $a", b"x $a"),                     # label equal to a symbol
    lambda t: t.replace(b"ax-1 $a", b"thm.0 $a"),                 # reserved prefix
    lambda t: t.replace(b"ax-1 $a |- (", b"ax-1 $a |- nosuch ("),  # undeclared symbol
    lambda t: t.replace(b"$c ( )", b"$c ( ( )"),                  # duplicate constant
    lambda t: t + b"${\nax-z $a |- x = x $.\n$}\n",               # empty block (non-canonical)
    lambda t: t.replace(b"\n", b"\r\n"),
])
def test_foundation_rejects_noncanonical(edit):
    with pytest.raises(FormalError):
        Foundation(edit(f0fd().text))


def test_dv_foundation_order_is_canonical():
    Foundation(DV_TEXT)
    with pytest.raises(FormalError):
        Foundation(DV_TEXT.replace(b"$d x y $.", b"$d y x $."))
    with pytest.raises(FormalError):
        Foundation(DV_TEXT.replace(b"$d x y $.", b"$d x z $."))       # z not in the axiom


def test_t1_corpus_accepted_and_reverified():
    items, reg = corpus()
    assert len(items) == 21
    for i, (name, t, v) in enumerate(items):
        assert v.accepted, name
        assert reg.reverify(i).accepted
        assert v.conditional == bool(t.ehyps)
        if not t.ehyps:
            assert f0_valid(t.stmt), name


def test_accept_id_and_counts():
    fd = f0fd()
    v = verify(fd, empty(fd), thm(fd, "|- ( ph -> ph )", ID_PROOF))
    assert v.status == "ACCEPT" and v.steps == 272 and v.deps == ("wi", "ax-1", "ax-2", "ax-mp")
    assert not v.conditional


def _r(fd, t, reg=None, budget=Budget()):
    return verify(fd, reg if reg is not None else empty(fd), t, budget)


@pytest.mark.parametrize("stmt,proof,ehyps,reason,detail", [
    ("|- ( ph -> ph )", "wph wph nolabel", (), "unknown_label", "nolabel@2"),
    ("|- ph", "mp.1", (), "unknown_label", "mp.1@0"),
    ("|- ph", "h.0", (), "unknown_label", "h.0@0"),
    ("|- ph", "h.1", ("|- ph",), "unknown_label", "h.1@0"),
    ("|- ph", "h.01", ("|- ph",), "unknown_label", "h.01@0"),
    ("|- ph", "thm.0", (), "forward_or_self_reference", "thm.0@0 registry_len=0"),
    ("|- ps", "wph wps ax-mp", (), "stack_underflow", "ax-mp@2"),
    ("|- ps", "wph wps h.0 h.0 ax-mp", ("|- ph",), "unification", "ax-mp@4 ehyp 1"),
    ("|- ( ph -> ph )", "wph wph wi wph ax-1", (), "final_stack", "entries=1"),
    ("|- ( ph -> ph )", "", (), "final_stack", "entries=0"),
    ("|- ( ph -> ph )", "wph wph", (), "final_stack", "entries=2"),
    ("( ph -> ph )", "wph wph wi", (), "typecode", "statement_typecode ("),
    ("|- ph", "h.0", ("ph -> ph",), "typecode", "statement_typecode ph"),
    ("|- x = x", "wph ax-eqr", (), "typecode", "ax-eqr@1 float x"),
    ("|- nosuch", "wph", (), "malformed", "undeclared_symbol"),
    ("|-", "wph", (), "malformed", "short_statement"),
    ("|- $a", "wph", (), "malformed", "symbol"),
])
def test_reject_reasons(stmt, proof, ehyps, reason, detail):
    fd = f0fd()
    v = _r(fd, thm(fd, stmt, proof, ehyps))
    assert (v.status, v.reason, v.detail) == ("REJECT", reason, detail)


def test_malformed_structures():
    fd = f0fd()
    good = thm(fd, "|- x = x", "vx ax-eqr")
    assert _r(fd, good).accepted
    for bad in (good.__class__(fd.hash, list(good.stmt), (), (), good.proof),
                Theorem(fd.hash, good.stmt, (), ((1, 2),), good.proof),
                Theorem(fd.hash, good.stmt, (), (("y", "x"),), good.proof),
                Theorem(fd.hash, good.stmt, (), (("x", "y"), ("x", "y")), good.proof),
                Theorem(fd.hash, good.stmt, (), (("x", "ph"),), good.proof),
                Theorem(fd.hash, good.stmt, (), (("x", "("),), good.proof),
                Theorem(fd.hash, good.stmt, (), (), ("vx", "ax eqr")),
                Theorem(fd.hash, good.stmt, (), (), ("vx", None)),
                Theorem("0" * 64, good.stmt, (), (), good.proof),
                Theorem("xyz", good.stmt, (), (), good.proof)):
        v = _r(fd, bad)
        assert (v.status, v.reason) == ("REJECT", "malformed"), bad
    assert _r(fd, "not a theorem").reason == "malformed"
    v = verify(fd, Registry(Foundation(DV_TEXT)), good)
    assert (v.reason, v.detail) == ("malformed", "registry_foundation")


def test_dv_checks():
    fd = Foundation(DV_TEXT)
    ok = thm(fd, "|- ( P x y )", "vx vy ax-d", dv=(("x", "y"),))
    assert _r(fd, ok).accepted
    v = _r(fd, thm(fd, "|- ( P x y )", "vx vy ax-d"))
    assert (v.reason, v.detail) == ("dv_violation", "ax-d@2 x,y")
    v = _r(fd, thm(fd, "|- ( P x x )", "vx vx ax-d", dv=(("x", "y"),)))
    assert (v.reason, v.detail) == ("dv_violation", "ax-d@2 x,x")
    # substituted terms: every pair of variables across the two substitutions needs a $d
    v = _r(fd, thm(fd, "|- ( P ( Q x ) ( Q y ) )", "vx tq vy tq ax-d", dv=(("x", "y"),)))
    assert v.accepted
    v = _r(fd, thm(fd, "|- ( P ( Q x ) ( Q x ) )", "vx tq vx tq ax-d", dv=(("x", "y"),)))
    assert v.reason == "dv_violation"
    # a cited theorem keeps only $d pairs among its mandatory variables
    reg = Registry(fd)
    assert reg.submit(thm(fd, "|- ( P x y )", "vx vy ax-d", dv=(("x", "y"), ("x", "z"))))[0].accepted
    v = _r(fd, thm(fd, "|- ( P z y )", "vz vy thm.0", dv=(("y", "z"),)), reg)
    assert v.accepted
    v = _r(fd, thm(fd, "|- ( P z y )", "vz vy thm.0"), reg)
    assert v.reason == "dv_violation"


# ---- T3 circular evidence
def test_t3_self_forward_and_mutual_citation():
    fd = f0fd()
    reg = Registry(fd)
    a = thm(fd, "|- x = x", "vx ax-eqr")
    assert reg.submit(a)[0].accepted                                    # thm.0
    self_cite = thm(fd, "|- ( ph -> ph )", "thm.1")
    v, idx = reg.submit(self_cite)
    assert (v.reason, idx) == ("forward_or_self_reference", None)
    fwd = thm(fd, "|- ( ph -> ph )", "wph thm.7")
    assert reg.submit(fwd)[0].reason == "forward_or_self_reference"
    # A cites B and B cites A, in either order: both rejected, nothing appended
    for first, second in (("thm.2", "thm.1"), ("thm.1", "thm.2")):
        ta = thm(fd, "|- y = y", f"vy {first}")
        tb = thm(fd, "|- z = z", f"vz {second}")
        assert reg.submit(ta)[0].reason == "forward_or_self_reference"
        assert reg.submit(tb)[0].reason == "forward_or_self_reference"
        assert len(reg) == 1
    # a legitimate citation of an earlier entry is fine
    assert reg.submit(thm(fd, "|- y = y", "vy thm.0"))[0].accepted


# ---- T4 smuggled axioms
@pytest.mark.parametrize("text", [
    "c6thm/1 {h}\n$p |- x = y $= vx vy cheat $.\ncheat $a |- x = y $.\n",
    "c6thm/1 {h}\ncheat $a |- x = y $.\n$p |- x = y $= vx vy cheat $.\n",
    "c6thm/1 {h}\n$p |- x = y $= vx vy $a $.\n",
    "c6thm/1 {h}\n$e |- x = y $a $.\n$p |- x = y $= h.0 $.\n",
    "c6thm/1 {h}\n$c cheat $.\n$p |- cheat $= h.0 $.\n",
    "c6thm/1 {h}\n$v nv $.\n$p |- x = x $= vx ax-eqr $.\n",
    "c6thm/1 {h}\nnf $f term nv $.\n$p |- x = x $= vx ax-eqr $.\n",
    "c6thm/1 {h}\n${\n$p |- x = x $= vx ax-eqr $.\n$}\n",
    "c6thm/1 {h}\n$( hidden $a $)\n$p |- x = x $= vx ax-eqr $.\n",
    "c6thm/1 {h}\n$[ other.mm $]\n$p |- x = x $= vx ax-eqr $.\n",
])
def test_t4_declaration_tokens_rejected(text):
    fd = f0fd()
    v = verify_text(fd, empty(fd), text.replace("{h}", fd.hash))
    assert (v.status, v.reason, v.detail) == ("REJECT", "malformed", "declaration_token")


def test_t4_text_format_and_other_guards():
    fd = f0fd()
    good = f"c6thm/1 {fd.hash}\n$p |- x = x $= vx ax-eqr $.\n"
    assert verify_text(fd, empty(fd), good).accepted
    assert kernel.format_theorem(kernel.parse_theorem(good)) == good
    for bad in (good.replace("$p", "$p "), good[:-1], good.replace("c6thm/1", "c6thm/2"),
                good.replace(" $= ", " $= $= "), "x", 5):
        v = verify_text(fd, empty(fd), bad)
        assert (v.status, v.reason) == ("REJECT", "malformed")
    # an undeclared symbol (trying to introduce a constant) is malformed
    v = verify_text(fd, empty(fd), f"c6thm/1 {fd.hash}\n$p |- cheat $= vx $.\n")
    assert (v.reason, v.detail) == ("malformed", "undeclared_symbol")
    # foundation pinned by hash
    other = Foundation(DV_TEXT)
    v = verify_text(fd, empty(fd), good.replace(fd.hash, other.hash))
    assert (v.reason, v.detail) == ("malformed", "foundation_hash")


def test_t4_foreign_dependency_in_registry():
    fd = f0fd()

    class E:
        stmt, ehyps, dv, deps = ("|-", "x", "=", "y"), (), (), ("ax-cheat",)

    class FakeRegistry:
        foundation = fd.hash
        entries = (E(),)
    v = verify(fd, FakeRegistry(), thm(fd, "|- x = y", "vx vy thm.0"))
    assert (v.reason, v.detail) == ("malformed", "foreign_dependency thm.0@2")


def test_t4_conditional_is_flagged():
    fd = f0fd()
    v = _r(fd, thm(fd, "|- ps", "wph wps h.0 h.1 ax-mp", ("|- ph", "|- ( ph -> ps )")))
    assert v.accepted and v.conditional
    reg = Registry(fd)
    _v, idx = reg.submit(thm(fd, "|- ps", "wph wps h.0 h.1 ax-mp", ("|- ph", "|- ( ph -> ps )")))
    assert reg.entries[idx].conditional and not reg.entries[idx].unconditional


# ---- T5 budgets
def test_t5_budget_unknown_then_decided():
    fd = f0fd()
    t = thm(fd, "|- ( ph -> ph )", ID_PROOF)
    full = _r(fd, t)
    assert full.steps == 272
    v = _r(fd, t, budget=Budget(steps=271))
    assert (v.status, v.reason) == ("UNKNOWN", "steps")
    assert _r(fd, t, budget=Budget(steps=272)).accepted
    assert _r(fd, t, budget=Budget(proof_len=len(t.proof) - 1)).reason == "proof_len"
    assert _r(fd, t, budget=Budget(proof_len=len(t.proof))).accepted
    assert _r(fd, t, budget=Budget(expr_len=25)).reason == "expr_len"
    assert _r(fd, t, budget=Budget(stack_depth=4)).reason == "stack_depth"
    assert _r(fd, thm(fd, "|- ( ph -> ph )", "wph"), budget=Budget(expr_len=1)).reason == "expr_len"


def test_t5_monotone_on_corpus_and_mutants():
    """Never ACCEPT under a cap; a decided verdict stays the same when the budget grows."""
    from crucible6.formal.mutate import mutants
    fd = f0fd()
    items, reg = corpus()
    rng = random.Random(5)
    for i, (_n, t, v) in enumerate(items):
        pre = reg.prefix(i)
        cases = [t] + [m for _op, _k, m in mutants(fd, pre.entries, t, 77, i)]
        for c in cases:
            full = verify(fd, pre, c)
            for steps in sorted(rng.sample(range(1, max(2, full.steps + 2)), min(6, full.steps + 1))):
                small = verify(fd, pre, c, Budget(steps=steps))
                assert small.status in ("UNKNOWN", full.status)
                if small.status != "UNKNOWN":
                    assert (small.status, small.reason, small.steps) == (full.status, full.reason, full.steps)


# ---- T7 determinism
def _verdict_digest():
    from crucible6.formal.mutate import mutants
    fd = f0fd()
    items, reg = corpus()
    h = hashlib.sha256()
    for i, (_n, t, _v) in enumerate(items):
        for c in [t] + [m for _op, _k, m in mutants(fd, reg.prefix(i).entries, t, 3, i, per_op=2)]:
            v = verify(fd, reg.prefix(i), c)
            h.update(repr((v.status, v.reason, v.detail, v.steps, v.deps)).encode())
    return h.hexdigest()


def test_t7_determinism_in_process_and_across_processes():
    d1 = _verdict_digest()
    assert d1 == _verdict_digest()
    here = os.path.dirname(__file__)
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import test_formal_kernel as t; "
            "print(t._verdict_digest())")
    outs = set()
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        r = subprocess.run([sys.executable, "-c", code, here], capture_output=True, text=True, env=env,
                           timeout=300)
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout.strip())
    assert outs == {d1}


# ---- fuzz
def test_fuzz_random_proofs_never_raise_and_accepted_are_valid():
    """Random walks of the stack machine over F0 labels (each step picks a random label the kernel can apply)
    and fully random label sequences: the kernel never raises; every statement it ACCEPTs is true in every
    finite model checked (an independent soundness oracle), with the step count of the walk."""
    fd = f0fd()
    labels = [lab for (lab, _t, _v) in fd.floats] + [ax.label for ax in fd.axioms]
    rng = random.Random(20261206)
    accepted, seen = 0, set()
    for _ in range(400):
        stack, steps, proof = [], 0, []
        for _k in range(40):
            order = labels[:]
            rng.shuffle(order)
            if rng.random() < 0.7:                      # prefer assertions that consume the stack
                order.sort(key=lambda lab: fd.labels[lab][0] != "a")
            for lab in order:
                st = kernel.resolve(fd, empty(fd), Theorem(fd.hash, ("|-", "ph"), (), (), (lab,)))[0]
                trial = list(stack)
                r = kernel.step(fd, st, trial, frozenset(), Budget(), steps, len(proof))
                if not isinstance(r, kernel.Verdict) and len(trial) <= 6:
                    stack, steps = trial, r
                    proof.append(lab)
                    break
            if len(stack) == 1 and stack[0][0] == "|-" and len(proof) >= 3:
                v = verify(fd, empty(fd), Theorem(fd.hash, stack[0], (), (), tuple(proof)))
                assert v.accepted and v.steps == steps
                if stack[0] not in seen:
                    seen.add(stack[0])
                    assert f0_valid(stack[0]), stack[0]
                accepted += 1
                break
        junk = Theorem(fd.hash, ("|-", "ph"), (), (), tuple(rng.choices(labels, k=rng.randint(0, 12))))
        assert verify(fd, empty(fd), junk).status == "REJECT"
    assert accepted >= 60 and len(seen) >= 30, (accepted, len(seen))


def test_fuzz_bytes_never_crash():
    fd = f0fd()
    rng = random.Random(7)
    base = fd.text
    good = f"c6thm/1 {fd.hash}\n$p |- x = x $= vx ax-eqr $.\n"
    for _ in range(3000):
        b = bytearray(base)
        for _k in range(rng.randint(1, 4)):
            b[rng.randrange(len(b))] = rng.randrange(256)
        try:
            Foundation(bytes(b))
        except FormalError:
            pass
        s = list(good)
        for _k in range(rng.randint(1, 4)):
            s[rng.randrange(len(s))] = chr(rng.randrange(32, 127)) if rng.random() < 0.9 else "\n"
        v = verify_text(fd, empty(fd), "".join(s))
        assert v.status in ("ACCEPT", "REJECT")
        if v.accepted:                          # only a mutation that keeps a provable statement
            assert f0_valid(kernel.parse_theorem("".join(s)).stmt)


# ---- C6-FORM-1 trust boundary (R2-F1/F2/F3/F11): never raise, never trust caller types
def test_trust_boundary_types_budgets_registries():
    fd = f0fd()
    good = thm(fd, "|- x = x", "vx ax-eqr")
    assert _r(fd, good).accepted

    class T2(Theorem):
        pass

    class S(str):
        pass
    sub = T2(good.foundation, good.stmt, good.ehyps, good.dv, good.proof)
    assert _r(fd, sub).reason == "malformed"
    assert _r(fd, Theorem(fd.hash, (S("|-"), "x", "=", "x"), (), (), good.proof)).detail == "structure"
    assert _r(fd, Theorem(fd.hash, good.stmt, (), (), ("vx", S("ax-eqr")))).detail == "structure"
    for b in (Budget(steps=True), Budget(steps=-1), Budget(expr_len=2.0), Budget(hyps=None)):
        v = verify(fd, empty(fd), good, b)
        assert (v.status, v.reason, v.detail) == ("REJECT", "malformed", "budget")
        assert verify_text(fd, empty(fd), kernel.format_theorem(good), b).detail == "budget"

    class Boom:
        @property
        def entries(self):
            raise RuntimeError("hostile")
        foundation = fd.hash

    class E:
        stmt, ehyps, dv, deps = ("|-", "x", "=", "x"), (), (), (S("ax-eqr"),)

    class Reg:
        foundation, entries = fd.hash, (E(),)
    for reg in (Boom(), object(), None, RegistryView(fd.hash, None), RegistryView(S(fd.hash), ())):
        v = verify(fd, reg, good)
        assert (v.status, v.reason) == ("REJECT", "malformed")
    v = verify(fd, Reg(), thm(fd, "|- y = y", "vy thm.0"))
    assert (v.reason, v.detail) == ("malformed", "registry_entry thm.0@1")


def test_foundation_immutable_and_rehashed():
    fd = Foundation(f0fd().text)
    for attempt in (lambda: setattr(fd, "hash", "0" * 64), lambda: fd.labels.update({}),
                    lambda: fd.labels.__setitem__("x", 1), lambda: delattr(fd, "labels"),
                    lambda: setattr(fd, "text", b"")):
        with pytest.raises((TypeError, AttributeError)):
            attempt()

    class F2(Foundation):
        pass
    assert _r(F2(fd.text), thm(fd, "|- x = x", "vx ax-eqr")).detail == "types"
    object.__setattr__(fd, "text", fd.text + b"x")              # deliberate tampering is detected by re-hashing
    assert _r(fd, thm(fd, "|- x = x", "vx ax-eqr")).detail == "foundation_integrity"


def test_size_caps_and_index_length():
    fd = f0fd()
    good = f"c6thm/1 {fd.hash}\n$p |- x = x $= vx ax-eqr $.\n"
    v = verify_text(fd, empty(fd), good, Budget(text_len=len(good) - 1))
    assert (v.status, v.reason) == ("UNKNOWN", "text_len")
    assert verify_text(fd, empty(fd), good, Budget(text_len=len(good))).accepted
    many = f"c6thm/1 {fd.hash}\n" + "$e |- x = x $.\n" * 10 + "$p |- x = x $= vx ax-eqr $.\n"
    assert verify_text(fd, empty(fd), many, Budget(hyps=9)).reason == "hyps"
    assert verify_text(fd, empty(fd), many, Budget(hyps=10)).accepted
    for lab in ("thm." + "9" * 19, "h." + "1" * 19):
        v = verify_text(fd, empty(fd), good.replace("ax-eqr", lab))
        assert (v.status, v.reason) == ("REJECT", "malformed") and v.detail.startswith("index_length")
    assert verify_text(fd, empty(fd), good.replace("ax-eqr", "thm." + "9" * 18)).reason == \
        "forward_or_self_reference"
