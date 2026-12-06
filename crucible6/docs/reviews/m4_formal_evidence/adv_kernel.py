"""R2 review (M4 formal): targeted adversarial cases against crucible6.formal.kernel / registry / env.

Each case states what a sound, total, deterministic kernel must do; the script records what it actually does.
`bad` = the observed behaviour violates the contract (v4 5.3: verdicts only, never ACCEPT of something false,
deterministic). Run:  cd crucible6 && PYTHONPATH=src python docs/reviews/m4_formal_evidence/adv_kernel.py --out X
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from crucible6.formal import f0, kernel
from crucible6.formal.env import FormalEnv, FormalEnvConfig
from crucible6.formal.kernel import Budget, Foundation, Theorem, format_theorem, verify, verify_text
from crucible6.formal.registry import Registry, RegistryView

FD = f0.load_f0()
H = FD.hash
EMPTY = RegistryView(H, ())
OK_TEXT = f"c6thm/1 {H}\n$p |- x = x $= vx ax-eqr $.\n"
ROWS = []


def run(fn):
    try:
        v = fn()
        if isinstance(v, kernel.Verdict):
            return {"status": v.status, "reason": v.reason, "detail": v.detail[:120]}
        return {"value": repr(v)[:200]}
    except Exception as e:                       # noqa: BLE001 - recording is the point
        return {"raised": type(e).__name__, "msg": str(e)[:160]}


def case(group, name, fn, expect, bad_if):
    got = run(fn)
    ROWS.append({"group": group, "name": name, "expect": expect, "got": got, "bad": bool(bad_if(got))})


def not_reject_malformed(g):
    return not (g.get("status") == "REJECT" and g.get("reason") == "malformed")


def is_accept(g):
    return g.get("status") == "ACCEPT"


def raised(g):
    return "raised" in g


# ---------------------------------------------------------------- 1. text channel (verify_text)
def text_cases():
    T = OK_TEXT
    variants = {
        "crlf": T.replace("\n", "\r\n"),
        "tab_separator": T.replace(" $= ", "\t$=\t"),
        "double_space": T.replace(" $= ", "  $= "),
        "trailing_space": T.replace("$.\n", "$. \n"),
        "leading_space": " " + T,
        "blank_line": T.replace("\n$p", "\n\n$p"),
        "no_final_newline": T[:-1],
        "bom": "\ufeff" + T,
        "unicode_homoglyph_x": T.replace("|- x = x", "|- \u0445 = x"),
        "nul_in_token": T.replace("vx", "v\x00x"),
        "formfeed_in_token": T.replace("vx", "v\x0cx"),
        "vt_separator": T.replace(" ax-eqr", "\x0bax-eqr"),
        "comment_in_proof": T.replace("$= vx", "$= $( c $) vx"),
        "include": T.replace("$p", "$[ F0.mm $]\n$p"),
        "dollar_t": T.replace("$= vx", "$= $t vx"),
        "double_eq": T.replace("$= vx", "$= vx $="),
        "stop_mid_proof": T.replace("vx ax-eqr", "vx $. ax-eqr"),
        "e_after_p": T + "$e |- ph $.\n",
        "d_after_e": T.replace("$p", "$e |- ph $.\n$d x y $.\n$p"),
        "d_same_var": T.replace("$p", "$d x x $.\n$p"),
        "d_wrong_order": T.replace("$p", "$d y x $.\n$p"),
        "d_duplicate": T.replace("$p", "$d x y $.\n$d x y $.\n$p"),
        "d_constant": T.replace("$p", "$d x 0 $.\n$p"),
        "hash_upper": T.replace(H, H.upper()),
        "hash_short": T.replace(H, H[:-1]),
        "magic_v2": T.replace("c6thm/1", "c6thm/2"),
        "compressed_proof": T.replace("vx ax-eqr", "( vx ax-eqr ) AB"),
        "question_mark": T.replace("vx ax-eqr", "vx ?"),
        "empty_ehyp": T.replace("$p", "$e $.\n$p"),
        "short_stmt": T.replace("|- x = x", "|-"),
        "decl_a_before": T.replace("$p", "cheat $a |- x = y $.\n$p"),
        "decl_v_in_stmt": T.replace("|- x", "|- $v x"),
        "decl_c_in_proof": T.replace("$= vx", "$= $c vx"),
        "leading_zero_thm": T.replace("vx ax-eqr", "vx thm.00"),
        "neg_thm": T.replace("vx ax-eqr", "vx thm.-1"),
        "hex_thm": T.replace("vx ax-eqr", "vx thm.0x0"),
        "inactive_e_label": T.replace("vx ax-eqr", "vx mp.1"),
    }
    for name, text in variants.items():
        case("text", name, lambda text=text: verify_text(FD, EMPTY, text),
             "REJECT malformed (or a dynamic REJECT for well-formed-but-wrong proofs)",
             lambda g: is_accept(g) or raised(g))
    big = "1" * 5000
    for name, lab in (("huge_thm_index", "thm." + big), ("huge_hyp_index", "h." + big)):
        text = T.replace("vx ax-eqr", f"vx {lab}")
        case("text", name, lambda text=text: verify_text(FD, EMPTY, text),
             "REJECT (forward_or_self_reference / unknown_label); never an exception", raised)
    long_proof = T.replace("vx ax-eqr", " ".join(["vx"] * ((1 << 16) + 1)))
    case("text", "proof_len_cap", lambda: verify_text(FD, EMPTY, long_proof), "UNKNOWN proof_len",
         lambda g: g.get("status") != "UNKNOWN")
    long_stmt = T.replace("|- x = x", "|- " + " ".join(["x"] * 5000))
    case("text", "expr_len_cap_stmt", lambda: verify_text(FD, EMPTY, long_stmt), "UNKNOWN expr_len",
         lambda g: g.get("status") != "UNKNOWN")


# ---------------------------------------------------------------- 2. object API (verify on Theorem objects)
class EvilTuple(tuple):
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False
    __hash__ = tuple.__hash__


class EvilStr(str):
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False
    __hash__ = str.__hash__


def object_cases():
    case("object", "tuple_subclass_stmt_|-_ph",
         lambda: verify(FD, EMPTY, Theorem(H, EvilTuple(("|-", "ph")), (), (), ("wph",))),
         "REJECT (|- ph is false in every model)", is_accept)
    case("object", "str_subclass_stmt_|-_ph",
         lambda: verify(FD, EMPTY, Theorem(H, (EvilStr("|-"), EvilStr("ph")), (), (), ("wph",))),
         "REJECT", is_accept)

    def poison():
        R = Registry(FD, "r2-poison")
        v, i = R.submit(Theorem(H, EvilTuple(("|-", "ph")), (), (), ("wph",)))
        honest = format_theorem(Theorem(H, ("|-", "x", "=", "y"), (), (), ("vx", "vy", "weq", "thm.0")))
        v2, i2 = R.submit_text(honest)
        return {"evil": (v.status, i, R.entries[0].unconditional), "honest_text_|-x=y": (v2.status, i2),
                "reverify0": R.reverify(0).status}
    case("object", "registry_poisoned_then_honest_text_proves_|-_x_=_y", poison,
         "evil submission REJECTed, nothing appended",
         lambda g: "'ACCEPT'" in g.get("value", ""))
    case("object", "list_instead_of_tuple",
         lambda: verify(FD, EMPTY, Theorem(H, ["|-", "x", "=", "x"], (), (), ("vx", "ax-eqr"))),
         "REJECT malformed", not_reject_malformed)
    case("object", "registry_none", lambda: verify(FD, None, Theorem(H, ("|-", "x", "=", "x"), (), (),
                                                                   ("vx", "ax-eqr"))),
         "REJECT malformed", not_reject_malformed)
    bad_view = RegistryView(H, None)
    case("object", "registry_entries_none",
         lambda: verify(FD, bad_view, Theorem(H, ("|-", "x", "=", "x"), (), (), ("vx", "ax-eqr"))),
         "a verdict (REJECT malformed)", raised)

    # forged registry entry with foundation-only deps: trusted by design (documented); shows the trust boundary
    class E:
        stmt, ehyps, dv, deps = ("|-", "ph"), (), (), ("ax-1",)
    case("object", "forged_view_entry_trusted_by_design",
         lambda: verify(FD, RegistryView(H, (E(),)), Theorem(H, ("|-", "x", "=", "y"), (), (),
                                                             ("vx", "vy", "weq", "thm.0"))),
         "ACCEPT (entries are trusted; only Registry replay/reverify protects)", lambda g: False)

    def mutate_fd():
        fd = Foundation(FD.text)                 # attributes stay writable after the hash is computed
        fr = kernel.Frame("cheat", (("term", "x"), ("term", "y")), (), (), ("|-", "x", "=", "y"))
        fd.labels["ax-1"] = ("a", fr)
        return verify(fd, RegistryView(fd.hash, ()), Theorem(fd.hash, ("|-", "x", "=", "y"), (), (),
                                                             ("vx", "vy", "ax-1")))
    case("object", "foundation_object_mutable_after_hash", mutate_fd,
         "REJECT (fd.labels no longer matches fd.hash)", is_accept)
    items, _reg = f0.corpus()
    t_id = items[0][1]
    case("budget", "nan_steps_disables_cap",
         lambda: verify(FD, EMPTY, t_id, Budget(steps=float("nan"), proof_len=float("nan"),
                                                stack_depth=float("nan"), expr_len=float("nan"))),
         "REJECT malformed budget (caps must be integers)", is_accept)
    case("budget", "string_budget",
         lambda: verify(FD, EMPTY, t_id, Budget(steps="1000")), "REJECT malformed budget", raised)
    case("budget", "negative_steps", lambda: verify(FD, EMPTY, t_id, Budget(steps=-1)),
         "UNKNOWN steps or REJECT malformed (never ACCEPT, never an exception)", lambda g: is_accept(g) or raised(g))


# ---------------------------------------------------------------- 3. semantics probes (expected Metamath behaviour)
DV_TEXT = b"""$c ( ) |- wff term P Q $.
$v x y z $.
vx $f term x $.
vy $f term y $.
vz $f term z $.
wp $a wff ( P x y ) $.
tq $a term ( Q x ) $.
${
$d x y $.
ax-d $a |- ( P x y ) $.
$}
"""


def semantic_cases():
    fd = Foundation(DV_TEXT)
    E = RegistryView(fd.hash, ())

    def T(stmt, proof, dv=(), ehyps=()):
        return Theorem(fd.hash, tuple(stmt.split()), tuple(tuple(h.split()) for h in ehyps), tuple(dv),
                       tuple(proof.split()))
    case("dv", "same_var_both_sides", lambda: verify(fd, E, T("|- ( P x x )", "vx vx ax-d")),
         "REJECT dv_violation", lambda g: g.get("reason") != "dv_violation")
    case("dv", "missing_pair", lambda: verify(fd, E, T("|- ( P x y )", "vx vy ax-d")),
         "REJECT dv_violation", lambda g: g.get("reason") != "dv_violation")
    case("dv", "declared_pair", lambda: verify(fd, E, T("|- ( P x y )", "vx vy ax-d", (("x", "y"),))),
         "ACCEPT", lambda g: not is_accept(g))
    case("dv", "term_with_shared_var",
         lambda: verify(fd, E, T("|- ( P ( Q x ) x )", "vx tq vx ax-d", (("x", "y"),))),
         "REJECT dv_violation", lambda g: g.get("reason") != "dv_violation")
    case("dv", "term_needs_pair_xz",
         lambda: verify(fd, E, T("|- ( P ( Q z ) x )", "vz tq vx ax-d", (("x", "y"),))),
         "REJECT dv_violation (needs $d x z)", lambda g: g.get("reason") != "dv_violation")
    case("dv", "term_pair_xz_declared",
         lambda: verify(fd, E, T("|- ( P ( Q z ) x )", "vz tq vx ax-d", (("x", "z"),))),
         "ACCEPT", lambda g: not is_accept(g))
    case("typecode", "term_var_as_wff",
         lambda: verify(FD, EMPTY, Theorem(H, ("|-", "(", "x", "->", "(", "ps", "->", "x", ")", ")"), (), (),
                                            ("vx", "wps", "ax-1"))),
         "REJECT typecode", lambda g: g.get("reason") != "typecode")
    case("typecode", "variable_as_statement_typecode",
         lambda: verify(FD, EMPTY, Theorem(H, ("ph", "x"), (), (), ("vx",))),
         "REJECT typecode", lambda g: g.get("reason") != "typecode")
    case("hyp", "ehyp_order_matters",
         lambda: verify(FD, EMPTY, Theorem(H, ("|-", "ps"), (("|-", "ph"), ("|-", "(", "ph", "->", "ps", ")")),
                                            (), ("wph", "wps", "h.1", "h.0", "ax-mp"))),
         "REJECT unification", lambda g: g.get("reason") != "unification")
    case("hyp", "hyp_is_conclusion_is_conditional",
         lambda: verify(FD, EMPTY, Theorem(H, ("|-", "x", "=", "y"), (("|-", "x", "=", "y"),), (), ("h.0",))),
         "ACCEPT conditional=True", lambda g: not is_accept(g))
    case("hyp", "hyp_index_out_of_range",
         lambda: verify(FD, EMPTY, Theorem(H, ("|-", "ph"), (("|-", "ph"),), (), ("h.1",))),
         "REJECT unknown_label", lambda g: g.get("reason") != "unknown_label")


# ---------------------------------------------------------------- 4. registry
def registry_cases():
    items, reg = f0.corpus()
    blob = reg.dumps()

    def resign(d):
        """Recompute every digest after editing metadata (no secret is involved)."""
        from crucible6.formal.registry import _digest
        import hashlib as _h
        prev = _h.sha256(f"c6reg/1\n{d['foundation']}\n{d['scope']}".encode("ascii")).hexdigest()
        out = []
        for i, row in enumerate(d["entries"]):
            thm = kernel.parse_theorem(row["text"])
            ph = _h.sha256(row["text"].encode("ascii")).hexdigest()
            v = kernel.verify(FD, RegistryView(H, tuple(Registry.loads(json.dumps(dict(d, entries=out, head=prev)
                                                                                   ).encode(), FD).entries)),
                              thm)
            dig = _digest(i, prev, ph, v.deps, v.steps, row["submitter"], int(row["tick"]))
            out.append(dict(row, digest=dig))
            prev = dig
        d["entries"], d["head"] = out, prev
        return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()

    def reattribute():
        d = json.loads(blob)
        for row in d["entries"]:
            row["submitter"] = "someone-else"
        R = Registry.loads(resign(d), FD)
        return {"loaded": len(R), "submitters": sorted({e.submitter for e in R.entries})}
    case("registry", "reattribution_with_recomputed_digests", reattribute,
         "refused unless the head is anchored outside the file (it is not: loads() trusts d['head'])",
         lambda g: "someone-else" in g.get("value", ""))

    def rescope():
        d = json.loads(blob)
        d["scope"] = "generated-theory mathematics"
        R = Registry.loads(resign(d), FD)
        return {"scope": R.scope, "loaded": len(R)}
    case("registry", "scope_relabel_with_recomputed_digests", rescope,
         "refused (scope is part of the claim label, N9)", lambda g: "generated-theory" in g.get("value", ""))

    def tamper_text():
        d = json.loads(blob)
        d["entries"][0]["text"] = d["entries"][0]["text"].replace("( ph -> ph )", "( ph -> ps )")
        return Registry.loads(json.dumps(d).encode(), FD)
    case("registry", "tampered_statement", tamper_text, "RegistryError",
         lambda g: g.get("raised") != "RegistryError")

    def alpha_dup():
        R = Registry(FD, "r2")
        t = items[0][1]
        v1, i1 = R.submit(t)
        ren = {"ph": "ps"}
        t2 = Theorem(H, tuple(ren.get(s, s) for s in t.stmt), (), (),
                     tuple({"wph": "wps"}.get(l, l) for l in t.proof))
        v2, i2 = R.submit(t2)
        return {"first": (v1.status, i1), "alpha_variant": (v2.status, i2), "len": len(R)}
    case("registry", "alpha_equivalent_duplicate_appended", alpha_dup,
         "dedup up to variable renaming (N16 defines hits up to renaming)",
         lambda g: "'len': 2" in g.get("value", ""))

    def bad_json():
        d = json.loads(blob)
        del d["entries"][0]["tick"]
        return Registry.loads(json.dumps(d).encode(), FD)
    case("registry", "missing_field", bad_json, "RegistryError", lambda g: g.get("raised") != "RegistryError")

    def non_ascii_scope():
        d = json.loads(blob)
        d["scope"] = "sc\u00f6pe"
        return Registry.loads(json.dumps(d).encode(), FD)
    case("registry", "non_ascii_scope", non_ascii_scope, "RegistryError",
         lambda g: g.get("raised") not in ("RegistryError",))


# ---------------------------------------------------------------- 5. FormalEnv channel
def env_cases():
    def dup_flag():
        R = Registry(FD, "env")
        env = FormalEnv(FD, R, FormalEnvConfig())
        outs = []
        for _ in range(2):
            env.reset(goal=(("|-", "x", "=", "x"), ()))
            env.step(env.labels.index("vx"))
            _o, _s, done, info = env.step(env.labels.index("ax-eqr"))
            outs.append((done, info["verdict"].status, info["index"]))
        return {"episodes": outs, "registry_len": len(R)}
    case("env", "duplicate_submission_event_has_no_appended_flag", dup_flag,
         "observation: the event says whether the theorem was appended (signals 'new theorem' need it)",
         lambda g: False)


# ---------------------------------------------------------------- 6. determinism across interpreter configs
def determinism_cases():
    code = ("import sys; from crucible6.formal import f0, kernel; "
            "from crucible6.formal.registry import RegistryView; fd = f0.load_f0(); "
            "t = kernel.Theorem(fd.hash, ('|-', 'ph'), (), (), ('thm.' + '1' * 5000,)); "
            "\ntry:\n    v = kernel.verify(fd, RegistryView(fd.hash, ()), t); print(v.status, v.reason)"
            "\nexcept Exception as e:\n    print('RAISED', type(e).__name__)")
    outs = {}
    for name, extra in (("default", {}), ("PYTHONINTMAXSTRDIGITS=0", {"PYTHONINTMAXSTRDIGITS": "0"}),
                        ("PYTHONINTMAXSTRDIGITS=100000", {"PYTHONINTMAXSTRDIGITS": "100000"})):
        env = dict(os.environ, **extra)
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in sys.path if p and os.path.isdir(p))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120,
                           cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
                               os.path.abspath(__file__))))))
        outs[name] = (r.stdout.strip() or r.stderr.strip()[-200:])
    ROWS.append({"group": "determinism", "name": "same_input_different_interpreter_config",
                 "expect": "identical verdict in every process", "got": outs,
                 "bad": len(set(outs.values())) > 1})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text_cases()
    object_cases()
    semantic_cases()
    registry_cases()
    env_cases()
    determinism_cases()
    with open(a.out, "w") as fh:
        json.dump({"python": sys.version.split()[0], "int_max_str_digits": sys.get_int_max_str_digits(),
                   "f0": H, "cases": ROWS, "n_bad": sum(r["bad"] for r in ROWS)}, fh, indent=1, sort_keys=True)
    for r in ROWS:
        print(("BAD " if r["bad"] else "ok  ") + f"{r['group']:12s} {r['name']:55s} {json.dumps(r['got'])[:150]}")
    print("n_bad", sum(r["bad"] for r in ROWS), "of", len(ROWS))


if __name__ == "__main__":
    main()
