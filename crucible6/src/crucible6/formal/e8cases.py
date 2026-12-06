"""E8/v2 case builders (evaluator-side; not trusted): kernel-guided random proofs, well-formed random hypotheses,
a random FormalEnv agent, the trust-boundary / input-size battery, the registry-tamper battery, and the loader of
R2's independent adversarial-foundation generator (vendored verbatim as crucible6.formal.adversarial, pinned by
sha256). Deterministic in the given formal.rand.Draws.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path

from . import kernel
from .kernel import Budget, Foundation, Theorem
from .registry import Registry, RegistryError, RegistryView

ADVERSARIAL_SHA256 = "b046f06a5fb487120de0c83bc9c4d3a3c1c147f666eb4ce7a78bdb299ee0bb74"   # formal/adversarial.py
R2_ORIGINAL_SHA256 = "64f4c51d924cb4d8c9414e448a1a5852956ff09a9c31b05362395334e8087488"   # its body = R2's weird_diff.py
ADVERSARIAL_HEADER_LINES = 6


def adversarial_digests() -> dict:
    """sha256 of the vendored generator file and of its body after the attribution header."""
    from . import adversarial
    data = Path(adversarial.__file__).read_bytes()
    body = b"".join(data.splitlines(keepends=True)[ADVERSARIAL_HEADER_LINES:])
    return {"path": adversarial.__file__, "sha256": hashlib.sha256(data).hexdigest(),
            "body_sha256": hashlib.sha256(body).hexdigest()}


def r2_generator():
    """R2's adversarial-foundation generator (cases_for(seed, per_found) -> (Foundation, [(kind, entries,
    Theorem)])), vendored as crucible6.formal.adversarial; its file sha256 is checked against the pin first."""
    from . import adversarial
    got = adversarial_digests()
    if got["sha256"] != ADVERSARIAL_SHA256:
        raise RuntimeError(f"{got['path']} sha256 {got['sha256']} differs from the pinned {ADVERSARIAL_SHA256}")
    return adversarial


def dup_ehyp_frames(fd: Foundation, entries, thm: Theorem) -> bool:
    """True if some frame of the case's .mm (an axiom, a registry entry or the submission) has two identical $e
    statements (R2-F9: mmverify.py keys $e by statement and wrongly rejects such databases)."""
    frames = [tuple(e for (_l, e) in ax.ehyps) for ax in fd.axioms] + [tuple(e.ehyps) for e in entries]
    return any(len(set(f)) != len(f) for f in frames + [tuple(thm.ehyps)])


def _shuffle(xs: list, d) -> list:
    for i in range(len(xs) - 1, 0, -1):
        j = d.below(i + 1)
        xs[i], xs[j] = xs[j], xs[i]
    return xs


def random_tree(g, tc: str, d, depth: int, n_vars: int = 4):
    """A random syntax tree of typecode tc (variables limited to the first n_vars of each sort), or None."""
    vs = g.vars_of.get(tc, [])[:n_vars]
    rules = g.rules.get(tc, [])
    if vs and (depth <= 0 or not rules or d.below(3) == 0):
        return vs[d.below(len(vs))]
    cands = [r for r in rules if depth > 0 or not r.args]
    if not cands:
        return None
    r = cands[d.below(len(cands))]
    kids = [random_tree(g, s, d, depth - 1, n_vars) for s in r.argsorts]
    return None if any(k is None for k in kids) else (r.label,) + tuple(kids)


def random_hyps(g, d, k: int, depth: int = 2) -> tuple:
    out = []
    for _ in range(k):
        t = random_tree(g, "wff", d, depth)
        if t is not None:
            out.append(g.stmt(t))
    return tuple(out)


class DvRecorder:
    """A $d set containing every pair of distinct variables, recording the pairs asked about."""

    def __init__(self, seen=()):
        self.seen = set(seen)

    def __contains__(self, pair) -> bool:
        self.seen.add(pair)
        return True


def walk_theorem(fd: Foundation, entries, ehyps, d, length: int = 40, max_stack: int = 6):
    """A kernel-guided random proof: each step applies a random label the kernel can apply (assertions preferred).
    Returns the Theorem proving the last single |- stack entry reached after >= 3 labels (its $d = the pairs the
    kernel checked), or None. The kernel only guides; acceptance is re-checked by verify and the statement by a
    semantic oracle."""
    reg = RegistryView(fd.hash, tuple(entries))
    labels = [lab for (lab, _t, _v) in fd.floats] + [ax.label for ax in fd.axioms] + \
        [f"h.{i}" for i in range(len(ehyps))] + [f"thm.{e.index}" for e in entries]
    res = {}
    for lab in labels:
        st = kernel.resolve(fd, reg, Theorem(fd.hash, ("|-",), tuple(ehyps), (), (lab,)))
        if not isinstance(st, kernel.Verdict):
            res[lab] = st[0]
    stack, steps, proof, rec, best = [], 0, [], DvRecorder(), None
    for _t in range(length):
        order = _shuffle(list(res), d)
        if d.below(10) < 7:
            order.sort(key=lambda lab: res[lab][0] != "a")
        for lab in order:
            trial, r2 = list(stack), DvRecorder(rec.seen)
            r = kernel.step(fd, res[lab], trial, r2, Budget(), steps, len(proof))
            if not isinstance(r, kernel.Verdict) and len(trial) <= max_stack:
                stack, rec, steps = trial, r2, r
                proof.append(lab)
                break
        if len(stack) == 1 and stack[0][0] == "|-" and len(proof) >= 3:
            best = (len(proof), stack[0], frozenset(rec.seen))
    if best is None:
        return None
    vi = fd.var_index
    dv = tuple(sorted(best[2], key=lambda p: (vi[p[0]], vi[p[1]])))
    return Theorem(fd.hash, tuple(best[1]), tuple(ehyps), dv, tuple(proof[:best[0]]))


def hypothesize(fd: Foundation, entries, thm: Theorem, d):
    """A conditional theorem from an unconditional one: a random intermediate |- result X of the proof (not the
    last step) is cut out and replaced by the hypothesis h.<k> = X (k = number of existing hypotheses). The rest of
    the proof is unchanged, so the kernel must ACCEPT it and the rule (hyps => stmt) must be valid in every model.
    None if the proof has no such intermediate."""
    reg = RegistryView(fd.hash, tuple(entries))
    res = kernel.resolve(fd, reg, thm)
    if isinstance(res, kernel.Verdict):
        return None
    stack, starts, cand, steps = [], [], [], 0
    for pos, st in enumerate(res):
        n_pop = 0 if st[0] == "h" else len(st[1].floats) + len(st[1].ehyps)
        start = pos if n_pop == 0 else starts[len(starts) - n_pop]
        r = kernel.step(fd, st, stack, DvRecorder(), Budget(), steps, pos)
        if isinstance(r, kernel.Verdict):
            return None
        steps = r
        del starts[len(starts) - n_pop:]
        starts.append(start)
        if stack[-1][0] == "|-" and st[0] == "a" and pos < len(res) - 1:
            cand.append((start, pos, stack[-1]))
    if not cand:
        return None
    start, pos, x = cand[d.below(len(cand))]
    k = len(thm.ehyps)
    proof = tuple(thm.proof[:start]) + (f"h.{k}",) + tuple(thm.proof[pos + 1:])
    return Theorem(thm.foundation, thm.stmt, tuple(thm.ehyps) + (tuple(x),), thm.dv, proof)


def env_drive(fd: Foundation, reg: Registry, d, episodes: int, goals=None, actions: int = 160) -> dict:
    """A random agent on FormalEnv (pushes the kernel can apply, conjecture symbols, END, SUBMIT). goals: optional
    list of (stmt, ehyps) used in turn for goal episodes (conditional goals exercise h.i). Returns event counts."""
    from .env import FormalEnv, FormalEnvConfig
    env = FormalEnv(fd, reg, FormalEnvConfig(episode_actions=actions), submitter="e8-random")
    ev = {"accept": 0, "reject": 0, "appended": 0, "step_failed": 0, "budget": 0, "other": 0}
    for k in range(episodes):
        goal = goals[k % len(goals)] if goals and d.below(2) == 0 else None
        env.reset(goal=goal)
        done, info = False, {}
        while not done:
            r = d.below(1000)
            if len(env.stack) == 1 and len(env.proof) >= 3 and d.below(10) < 3:
                a = env.A_SUBMIT
            elif r < 5:
                a = env.A_SUBMIT
            elif r < 15:
                a = env.A_SYM + d.below(len(env.symbols))
            elif r < 20:
                a = env.A_END
            else:
                n_h = len(env.ehyps)
                cands = list(range(env.A_HYP)) + [env.A_HYP + i for i in range(n_h)] + \
                    [env.A_THM + j for j in range(min(len(reg), env.cfg.thm_max))]
                _shuffle(cands, d)
                a = d.below(len(fd.floats))
                for c in cands[:40]:
                    lab = env.labels[c] if c < env.A_HYP else (f"h.{c - env.A_HYP}" if c < env.A_THM
                                                               else f"thm.{c - env.A_THM}")
                    st = kernel.resolve(fd, reg, Theorem(fd.hash, ("|-",), env.ehyps, (), (lab,)))
                    if isinstance(st, kernel.Verdict):
                        continue
                    trial = list(env.stack)
                    out = kernel.step(fd, st[0], trial, DvRecorder(), Budget(), 0, 0)
                    grow = 600 if len(env.stack) < 3 else 80
                    if not isinstance(out, kernel.Verdict) and (len(trial) <= len(env.stack) or d.below(1000) < grow):
                        a = c
                        break
            _o, _s, done, info = env.step(a)
        v = info.get("verdict")
        if v is None:
            ev["budget" if env.n_act >= env.cfg.episode_actions else "other"] += 1
        elif "index" not in info:
            ev["step_failed"] += 1
        else:
            ev["accept" if v.accepted else "reject"] += 1
            ev["appended"] += bool(info.get("appended"))
    return ev


def env_replay(fd: Foundation, reg: Registry, thms) -> dict:
    """Replay known proofs through FormalEnv actions (a scripted Track-D agent): goal (stmt, ehyps), then one push
    action per proof label (foundation label, h.<i>, thm.<k> of `reg`). Exercises conditional goals, the
    hypothesis actions and the $d recorder on the learner channel. Proofs citing registry theorems (thm.k) are
    skipped: they were built against another registry. Returns counts."""
    from .env import FormalEnv, FormalEnvConfig
    ev = {"replayed": 0, "accept": 0, "appended": 0, "conditional_appended": 0, "skipped": 0, "not_accepted": 0}
    for t in thms:
        cfg = FormalEnvConfig(episode_actions=len(t.proof) + 2, max_hyps=max(8, len(t.ehyps)))
        env = FormalEnv(fd, reg, cfg, submitter="e8-replay")
        idx = {lab: i for i, lab in enumerate(env.labels)}
        acts = []
        for lab in t.proof:
            hi = kernel._index(lab, kernel.HYP)
            acts.append(idx[lab] if lab in idx else env.A_HYP + hi if hi is not None and hi >= 0 else None)
        if None in acts:
            ev["skipped"] += 1
            continue
        env.reset(goal=(tuple(t.stmt), tuple(t.ehyps)))
        info, done = {}, False
        for a in acts:
            _o, _s, done, info = env.step(a)
            if done:
                break
        ev["replayed"] += 1
        v = info.get("verdict")
        if v is not None and v.accepted:
            ev["accept"] += 1
            ev["appended"] += bool(info.get("appended"))
            ev["conditional_appended"] += bool(info.get("appended") and t.ehyps)
        else:
            ev["not_accepted"] += 1
    return ev


# ---------------------------------------------------------------------------------------------- batteries
class _EqTuple(tuple):
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False
    __hash__ = tuple.__hash__


class _EqStr(str):
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False
    __hash__ = str.__hash__


class _Boom:
    foundation = property(lambda self: (_ for _ in ()).throw(RuntimeError("hostile registry")))
    entries = property(lambda self: (_ for _ in ()).throw(RuntimeError("hostile registry")))


def boundary_battery(fd: Foundation, entries, thm: Theorem):
    """[(name, thunk)]: object-API and budget cases (R2-F1/F3, G4). Expected: every thunk returns a Verdict that is
    REJECT malformed (never raises, never ACCEPTs); the honest control `thm` is ACCEPTed separately."""
    reg = RegistryView(fd.hash, tuple(entries))
    t = thm
    out = [
        ("tuple_subclass_stmt", lambda: kernel.verify(fd, reg, dataclasses.replace(t, stmt=_EqTuple(t.stmt)))),
        ("str_subclass_symbol", lambda: kernel.verify(fd, reg, dataclasses.replace(
            t, stmt=(_EqStr(t.stmt[0]),) + t.stmt[1:]))),
        ("str_subclass_label", lambda: kernel.verify(fd, reg, dataclasses.replace(
            t, proof=t.proof[:-1] + (_EqStr(t.proof[-1]),)))),
        ("list_proof", lambda: kernel.verify(fd, reg, dataclasses.replace(t, proof=list(t.proof)))),
        ("theorem_subclass", lambda: kernel.verify(fd, reg, type("T2", (Theorem,), {})(
            t.foundation, t.stmt, t.ehyps, t.dv, t.proof))),
        ("foundation_subclass", lambda: kernel.verify(type("F2", (Foundation,), {})(fd.text), reg, t)),
        ("foundation_text_tampered", lambda: _tampered_fd_verify(fd, reg, t)),
    ]
    for name, val in (("nan", float("nan")), ("bool", True), ("negative", -1), ("str", "9"), ("none", None)):
        out.append((f"budget_{name}", lambda v=val: kernel.verify(fd, reg, t, Budget(steps=v, expr_len=v))))
        out.append((f"budget_text_{name}", lambda v=val: kernel.verify_text(
            fd, reg, kernel.format_theorem(t), Budget(text_len=v))))
    for name, r in (("none", None), ("object", object()), ("entries_none", RegistryView(fd.hash, None)),
                    ("hostile", _Boom()), ("entries_generator", RegistryView(fd.hash, (e for e in entries)))):
        out.append((f"registry_{name}", lambda r=r: kernel.verify(fd, r, t)))
    return out


def _tampered_fd_verify(fd, reg, t):
    fd2 = Foundation(fd.text)
    object.__setattr__(fd2, "text", fd.text + b"\n")
    return kernel.verify(fd2, reg, t)


def text_battery(fd: Foundation, thm: Theorem):
    """[(name, text, budget, expected (status, reason) or None, max_cpu_seconds)] for verify_text (R2-F2/F11, G5).
    expected None means 'any REJECT malformed'."""
    good = kernel.format_theorem(thm)
    lines = good.split("\n")
    p = lines[-2]
    out = []
    for name, text in (("crlf", good.replace("\n", "\r\n")), ("tab", good.replace(" ", "\t", 1)),
                       ("nul", good.replace(" ", "\0", 1)), ("double_space", good.replace(" ", "  ", 1)),
                       ("leading_space", " " + good), ("blank_line", good.replace("\n", "\n\n", 1)),
                       ("no_final_newline", good[:-1]), ("bom", "﻿" + good),
                       ("homoglyph", good.replace("$p", "$р")), ("dollar_t", good.replace("$=", "$t $=")),
                       ("double_eq", good.replace("$=", "$= $=")), ("compressed", p.split("$=")[0] + "$= ( ) A $."),
                       ("question", good.replace(" $.\n", " ? $.\n")), ("upper_hash", good.replace(
                           thm.foundation, thm.foundation.upper())),
                       ("short_hash", good.replace(thm.foundation, thm.foundation[:-1]))):
        out.append((name, text, Budget(), None, 1.0))
    for pre in ("thm.", "h."):
        for n in (19, 5000, 100000):
            out.append((f"index_{pre}{n}", good.replace(" $.\n", f" {pre}{'7' * n} $.\n"), Budget(),
                        ("REJECT", "malformed"), 1.0))
    out.append(("text_len_cap", good, Budget(text_len=len(good) - 1), ("UNKNOWN", "text_len"), 1.0))
    short = f"$e |- {fd.vars[0]} $.\n"               # short hypotheses after the existing $d / $e lines
    many = "\n".join(lines[:-2]) + "\n" + short * 30000 + "\n".join(lines[-2:])
    out.append(("hyps_30000_linear", many, Budget(), ("ACCEPT", ""), 3.0))
    out.append(("hyps_cap", many, Budget(hyps=29999), ("UNKNOWN", "hyps"), 3.0))
    out.append(("huge_text", good + "x" * (1 << 20), Budget(text_len=1 << 20), ("UNKNOWN", "text_len"), 1.0))
    return out


def run_text_case(fd, entries, text, budget):
    t0 = time.process_time()
    v = kernel.verify_text(fd, RegistryView(fd.hash, tuple(entries)), text, budget)
    return v, time.process_time() - t0


def tamper_battery(fd: Foundation, reg: Registry, extra: Theorem = None):
    """[(name, file bytes)] that loads(..., expected=reg.anchor()) must refuse with RegistryError (R2-F4/F5, G6):
    re-attribution, scope relabel, tick change and truncation with honestly recomputed digests; an extra honest
    entry; raw edits of text, digest and head; malformed JSON."""
    rows = json.loads(reg.dumps())["entries"]

    def rebuild(scope, rows2):
        r = Registry(fd, scope)
        for row in rows2:
            r.submit_text(row["text"], Budget(), row["submitter"], row["tick"])
        return r.dumps()
    out = []
    if rows:
        out.append(("reattribute", rebuild(reg.scope, [dict(r, submitter="mallory") for r in rows])))
        out.append(("tick", rebuild(reg.scope, [dict(r, tick=r["tick"] + 1) for r in rows])))
        out.append(("truncate", rebuild(reg.scope, rows[:-1])))
        d = json.loads(reg.dumps())
        d["entries"][-1]["digest"] = "0" * 64
        out.append(("digest_edit", json.dumps(d).encode()))
        d = json.loads(reg.dumps())
        d["entries"][-1]["text"] = d["entries"][-1]["text"].replace(" $.\n", " $.\n\n")
        out.append(("text_edit", json.dumps(d).encode()))
    out.append(("scope_relabel", rebuild(reg.scope + "-relabelled", rows)))
    d = json.loads(reg.dumps())
    d["head"] = "f" * 64
    out.append(("head_edit", json.dumps(d).encode()))
    out.append(("not_json", b"\xff{"))
    if extra is not None:                              # an honest extra entry appended after the anchor
        r = Registry.loads(reg.dumps(), fd)
        n = len(r)
        r.submit(extra)
        if r.appended(n):
            out.append(("extra_entry", r.dumps()))
    return out


def loads_refused(fd: Foundation, data, anchor: dict) -> tuple:
    """(refused with RegistryError, exception type name or '')."""
    try:
        Registry.loads(data, fd, expected=anchor)
        return False, ""
    except RegistryError:
        return True, "RegistryError"
    except Exception as e:                             # noqa: BLE001 - anything else is a finding
        return False, type(e).__name__
