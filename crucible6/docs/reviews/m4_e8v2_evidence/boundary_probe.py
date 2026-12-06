"""R2 pre-registration review of E8/v2: probes of the C6-FORM-1/2 trust boundary at c6/h bd41487b1.

Run against the reviewed code (PYTHONPATH = the c6/h checkout's crucible6/src):
    cd <c6/h checkout>/crucible6 && CUDA_VISIBLE_DEVICES= PYTHONPATH=src taskset -c 48-55 \
        python <this file> --out probes.json
Each probe records what happened; `finding` marks behaviour that contradicts a stated property (kernel docstring,
H.json C6_FORM_fixes, E8/v2 scope statements). Uses F0 only (no evaluation seeds).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from crucible6.formal import f0, kernel
from crucible6.formal.kernel import Budget, Foundation, Theorem, format_theorem, verify, verify_text
from crucible6.formal.registry import Registry, RegistryView

FD = f0.load_f0()
H = FD.hash
E = RegistryView(H, ())
CHEAT = ("a", kernel.Frame("ax-1", (("term", "x"), ("term", "y")), (), (), ("|-", "x", "=", "y")))
FALSE = Theorem(H, ("|-", "x", "=", "y"), (), (), ("vx", "vy", "ax-1"))
ROWS = []


def rec(name, claim, fn, finding_if):
    try:
        got = fn()
        got = {"status": got.status, "reason": got.reason, "detail": got.detail[:100]} \
            if isinstance(got, kernel.Verdict) else {"value": repr(got)[:300]}
    except BaseException as e:                     # noqa: BLE001 - recording is the point
        got = {"raised": type(e).__name__, "msg": str(e)[:160]}
    ROWS.append({"name": name, "claim": claim, "got": got, "finding": bool(finding_if(got))})


def accepted(g):
    return g.get("status") == "ACCEPT"


def raised(g):
    return "raised" in g


def fresh():
    return Foundation(FD.text)


def p_setattr():
    fd = fresh()
    object.__setattr__(fd, "labels", dict(fd.labels, **{"ax-1": CHEAT}))
    return verify(fd, RegistryView(fd.hash, ()), FALSE)


def p_dict_setitem():
    fd = fresh()
    dict.__setitem__(fd.labels, "ax-1", CHEAT)
    return verify(fd, RegistryView(fd.hash, ()), FALSE)


def p_instance_dict():
    fd = fresh()
    fd.__dict__["labels"] = dict(fd.labels, **{"ax-1": CHEAT})
    return verify(fd, RegistryView(fd.hash, ()), FALSE)


def p_uninit_theorem():
    return verify(FD, E, Theorem.__new__(Theorem))


def p_uninit_foundation():
    return verify(Foundation.__new__(Foundation), E, FALSE)


class TwoFaced:
    """A registry whose .entries changes between reads (the kernel claims to read registries once)."""

    def __init__(self):
        self.reads = 0
        self.foundation = H

    @property
    def entries(self):
        self.reads += 1
        return ()


def p_reads():
    r = TwoFaced()
    verify(FD, r, Theorem(H, ("|-", "x", "=", "x"), (), (), ("vx", "ax-eqr")))
    return {"entries_reads": r.reads}


class Exits:
    foundation = H

    @property
    def entries(self):
        raise SystemExit(3)


def p_base_exception():
    return verify(FD, Exits(), Theorem(H, ("|-", "x", "=", "x"), (), (), ("vx", "ax-eqr")))


def p_submit_text_cap():
    """verify_text applies budget.text_len; Registry.submit_text (the registry's text channel, used by loads)
    parses first and never applies it."""
    t = format_theorem(Theorem(H, ("|-", "x", "=", "x"), (), (), ("vx", "ax-eqr")))
    b = Budget(text_len=len(t) - 1)
    v1 = verify_text(FD, E, t, b)
    v2, idx = Registry(FD, "r2").submit_text(t, b)
    return {"verify_text": v1.status + " " + v1.reason, "submit_text": v2.status, "appended_index": idx}


def p_alpha_key_collision():
    """alpha_key renames variables to '<typecode>#<n>' strings; a foundation constant with that spelling collides."""
    text = (b"$c |- wff ( ) wff#1 $.\n$v ph ps $.\nwph $f wff ph $.\nwps $f wff ps $.\n"
            b"ax-a $a |- ph wff#1 $.\nax-b $a |- ph ph $.\n")
    fd = Foundation(text)
    reg = Registry(fd, "r2")
    v1, i1 = reg.submit(Theorem(fd.hash, ("|-", "ph", "wff#1"), (), (), ("wph", "ax-a")))
    v2, i2 = reg.submit(Theorem(fd.hash, ("|-", "ph", "ph"), (), (), ("wph", "ax-b")))
    return {"first": (v1.status, i1), "second_distinct_statement": (v2.status, i2), "registry_len": len(reg),
            "registered": [" ".join(e.stmt) for e in reg.entries]}


def p_numpy_goal():
    import numpy as np
    from crucible6.formal.env import FormalEnv, FormalEnvConfig
    reg = Registry(FD, "r2")
    env = FormalEnv(FD, reg, FormalEnvConfig())
    goal = tuple(np.array(["|-", "x", "=", "x"]))            # numpy.str_ elements (a str subclass)
    env.reset(goal=(goal, ()))
    env.step(env.labels.index("vx"))
    _o, _s, done, info = env.step(env.labels.index("ax-eqr"))
    v = info.get("verdict")
    return {"done": done, "verdict": None if v is None else (v.status, v.reason, v.detail)}


def p_knife_substring():
    """mmdiff._classify accepts knife output when rc == 0 and '0 diagnostics issued' is a substring."""
    from crucible6.formal import mmdiff
    return {"rc0_10_diagnostics": mmdiff._classify("knife", 0, "10 diagnostics issued.\n"),
            "rc0_0_diagnostics": mmdiff._classify("knife", 0, "0 diagnostics issued.\n")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec("foundation_object_setattr", "Foundation is immutable; verify re-hashes it per call", p_setattr, accepted)
    rec("foundation_dict_setitem", "Foundation tables are read-only (_RO)", p_dict_setitem, accepted)
    rec("foundation_instance_dict", "Foundation is immutable", p_instance_dict, accepted)
    rec("uninitialised_theorem", "verify never raises", p_uninit_theorem, raised)
    rec("uninitialised_foundation", "verify never raises", p_uninit_foundation, raised)
    rec("registry_read_count", "registries are read once", p_reads, lambda g: "'entries_reads': 1" not in
        g.get("value", ""))
    rec("registry_base_exception", "verify never raises (any registry object gets a verdict)", p_base_exception,
        raised)
    rec("submit_text_ignores_text_len", "text_len bounds a submission's text", p_submit_text_cap,
        lambda g: "'submit_text': 'ACCEPT'" in g.get("value", ""))
    rec("alpha_key_collision", "dedup only identifies theorems equal up to renaming", p_alpha_key_collision,
        lambda g: "'registry_len': 1" in g.get("value", ""))
    rec("numpy_str_goal", "observation: FormalEnv goals of numpy strings are now refused", p_numpy_goal,
        lambda g: False)
    rec("knife_classifier_substring", "knife accept = exit 0 and '0 diagnostics issued'", p_knife_substring,
        lambda g: "'rc0_10_diagnostics': 'accept'" in g.get("value", ""))
    out = {"python": sys.version.split()[0], "commit": subprocess.run(["git", "rev-parse", "HEAD"],
                                                                     capture_output=True, text=True).stdout.strip(),
           "kernel": kernel.__file__, "probes": ROWS, "n_findings": sum(r["finding"] for r in ROWS)}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    for r in ROWS:
        print(("FINDING " if r["finding"] else "ok      ") + f"{r['name']:32s} {json.dumps(r['got'])[:170]}")


if __name__ == "__main__":
    main()
