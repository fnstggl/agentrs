"""R2 review (M4 formal): the learner channel (FormalEnv) end to end, which E8/v1 does not exercise.

Random agents drive FormalEnv on F0 and on FG foundations (review seeds) in conjecture mode (goal=None):
actions are biased toward pushes the kernel can apply, with occasional END/SUBMIT/conjecture symbols. Afterwards
every registry entry is re-verified from scratch (Registry.reverify), the registry round-trips through
dumps/loads, and every unconditional |- entry is checked semantically (F0: f0_semantics models; FG: fg_audit's
independent evaluator in the drawn model M). Any failure is a soundness or integrity defect of the env path.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f0_semantics  # noqa: E402
import fg_audit  # noqa: E402

from crucible6.formal import f0, gen, kernel  # noqa: E402
from crucible6.formal.env import FormalEnv, FormalEnvConfig  # noqa: E402
from crucible6.formal.registry import Registry  # noqa: E402


def drive(fd, reg, rng, episodes):
    env = FormalEnv(fd, reg, FormalEnvConfig(episode_actions=160), submitter="r2-random")
    events = {"accept": 0, "reject": 0, "step_failed": 0, "budget": 0, "other": 0}
    for _ep in range(episodes):
        env.reset(goal=None)
        done = False
        while not done:
            r = rng.random()
            if len(env.stack) == 1 and len(env.proof) >= 3 and rng.random() < 0.3:
                a = env.A_SUBMIT
            elif r < 0.005:
                a = env.A_SUBMIT
            elif r < 0.015:
                a = env.A_SYM + rng.randrange(len(env.symbols))
            elif r < 0.02:
                a = env.A_END
            else:
                # pick a push that the kernel can apply right now, if any (probe on a copy of the stack)
                cands = list(range(env.A_HYP)) + [env.A_THM + k for k in range(min(len(reg), env.cfg.thm_max))]
                rng.shuffle(cands)
                a = rng.randrange(len(fd.floats))          # fallback: a $f push never fails
                for c in cands[:40]:
                    lab = env.labels[c] if c < env.A_HYP else f"thm.{c - env.A_THM}"
                    st = kernel.resolve(fd, reg, kernel.Theorem(fd.hash, ("|-",), (), (), (lab,)))
                    if isinstance(st, kernel.Verdict):
                        continue
                    trial = list(env.stack)
                    out = kernel.step(fd, st[0], trial, _Any(), kernel.Budget(), 0, 0)
                    grow = 0.6 if len(env.stack) < 3 else 0.08
                    if not isinstance(out, kernel.Verdict) and (len(trial) <= len(env.stack) or rng.random() < grow):
                        a = c
                        break
            _o, _s, done, info = env.step(a)
        v = info.get("verdict")
        if v is None:
            events["budget" if env.n_act >= env.cfg.episode_actions else "other"] += 1
        elif isinstance(v, kernel.Verdict) and "index" not in info:
            events["step_failed"] += 1
        else:
            events["accept" if v.accepted else "reject"] += 1
    return events


class _Any:
    def __contains__(self, pair):
        return True


def check(fd, reg, sem):
    bad_reverify = [i for i in range(len(reg)) if not reg.reverify(i).accepted]
    rt = Registry.loads(reg.dumps(), fd)
    false_stmts = []
    n_sem = 0
    for e in reg.entries:
        if e.unconditional:
            ok = sem(e.stmt)
            n_sem += ok is not None
            if ok is False:
                false_stmts.append(" ".join(e.stmt))
    return {"entries": len(reg), "unconditional": sum(e.unconditional for e in reg.entries),
            "with_dv": sum(bool(e.dv) for e in reg.entries), "citing": sum(any(x.startswith("thm.") for x in e.proof)
                                                                         for e in reg.entries),
            "reverify_failures": bad_reverify, "roundtrip_head_equal": rt.head == reg.head,
            "semantically_checked": n_sem, "false_in_model": false_stmts}


def one(args):
    kind, seed, episodes = args
    rng = random.Random(20261206 + seed)
    if kind == "F0":
        fd = f0.load_f0()
        reg = Registry(fd, f0.SCOPE_F0)
        MS = f0_semantics.models(n_random=60)

        def sem(stmt):
            if len(f0_semantics.parse_all(stmt)) != 1:
                return None
            return f0_semantics.locally_valid([], stmt, MS)[0]
    else:
        G = gen.foundation(seed)
        fd = G.foundation
        S = fg_audit.FGSem(G)
        reg = Registry(fd, gen.SCOPE_FG)

        def sem(stmt):
            if stmt[0] != "|-" or "=" not in stmt or len(S.eq_parses(stmt)) != 1:
                return None
            return S.locally_valid([], stmt)[0]
    ev = drive(fd, reg, rng, episodes)
    return f"{kind}{seed if kind != 'F0' else ''}", dict(events=ev, **check(fd, reg, sem))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--n-fg", type=int, default=7)
    ap.add_argument("--seed-base", type=int, default=9_950_000)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import multiprocessing as mp
    jobs = [("F0", 0, a.episodes)] + [("FG", a.seed_base + i, a.episodes) for i in range(a.n_fg)]
    with mp.Pool(a.procs) as pool:
        out = dict(pool.imap(one, jobs))
    summ = {"registries": len(out), "entries": sum(v["entries"] for v in out.values()),
            "unconditional": sum(v["unconditional"] for v in out.values()),
            "with_dv": sum(v["with_dv"] for v in out.values()), "citing": sum(v["citing"] for v in out.values()),
            "reverify_failures": sum(len(v["reverify_failures"]) for v in out.values()),
            "roundtrip_all_equal": all(v["roundtrip_head_equal"] for v in out.values()),
            "semantically_checked": sum(v["semantically_checked"] for v in out.values()),
            "false_in_model": sum(len(v["false_in_model"]) for v in out.values())}
    with open(a.out, "w") as fh:
        json.dump({"summary": summ, "per_registry": out}, fh, indent=1, sort_keys=True)
    print(json.dumps(summ, indent=1))
    for k, v in out.items():
        print(k, v["events"], v["entries"], v["unconditional"], v["with_dv"], v["citing"])


if __name__ == "__main__":
    main()
