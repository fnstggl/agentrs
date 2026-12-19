"""Matched frozen evaluation (swm3/transfer PREREG section 2): the ONLY difference between arms is the loaded state.

    frozen_eval.py --name N --state empty|<final-state.json or snapshot.json> --salt-from <stream run dir>
                   --select D12|D24|D13-24|V24 [--offset i --limit n] [--ablation NAME] [--strong]
                   [--cap USD] [--strong-cap USD]

The benchmark's held-out test of ``arc2`` seed 0 at width 1: every slot ``reset_before``, one user, served
serially; the learner (``EnsembleCarcLearner``, the f200_ours settings) restores its frozen state before every
instance (``restore_on_reset``) and learns nothing (``learn=False``). Arm A passes ``--state empty``; arm B the
stream's final state. Both copy the stream's ``alias-salt``, so every observation is identical. The stores' SHA-256
is checked after every reset and before the first action on every instance.

``--ablation`` applies a named, unit-tested transform (``swm2.carc.ablate``) to the loaded state and the learner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

R = common.load_run()
F200 = dict(model="claude-haiku-5-5", k=5, min_agree=3, max_calls=20, max_buy=5, first_demos=2, max_tokens=16000,
            posthoc_calls=10, parallel=5, effort="", escalate_effort="", split_rule="buy", esc_after=2, esc_calls=3,
            strong_max_tokens=12000, plan="fffTff", think_max_tokens=28000, learner="ens")


def selection(name: str) -> list[str]:
    """PREREG section 2: the 92 non-smoke held-out tasks of arc2 seed 0, ordered by a fixed hash."""
    from continual_arc.configs import test_schedule
    ho = [s.task_id for s in test_schedule("arc2", 0, "held-out").slots]
    smoke = {s.task_id for s in test_schedule("arc2-smoke", 0, "held-out").slots}
    rest = sorted((t for t in ho if t not in smoke),
                  key=lambda t: hashlib.sha256(f"swm3-transfer/v1/{t}".encode()).hexdigest())
    assert len(rest) == 92, len(rest)
    sets = {"D12": rest[:12], "D24": rest[:24], "D13-24": rest[12:24], "V24": rest[24:48], "V12": rest[24:36]}
    return sets[name]


def schedule_for(select: str, offset: int, limit: int):
    from continual_arc.configs import test_schedule
    from continual_arc.schedule import Schedule
    s = test_schedule("arc2", 0, "held-out", width=1)
    keep = set(selection(select))
    slots = [x for x in s.slots if x.task_id in keep]
    assert len(slots) == len(keep) and all(x.reset_before and x.user == 0 for x in slots)
    slots = slots[offset:offset + limit] if limit else slots[offset:]
    meta = {**s.meta, "transfer_select": select, "offset": offset, "n": len(slots)}
    return Schedule(name=s.name + f"-{select}", seed=s.seed, slots=slots,
                    sources={t: v for t, v in s.sources.items() if any(x.task_id == t for x in slots)},
                    meta=meta, users=1)


def load_state(spec: str) -> dict | None:
    if spec == "empty":
        return None
    d = json.loads(Path(spec).read_text())
    return d["stores"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--salt-from", required=True)
    p.add_argument("--select", required=True, choices=("D12", "D24", "D13-24", "V24", "V12"))
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ablation", default="none")
    p.add_argument("--strong", action="store_true", help="the original Opus escalation (f200_ours settings)")
    p.add_argument("--cap", type=float, default=2.0)
    p.add_argument("--strong-cap", type=float, default=8.0)
    p.add_argument("--gml", default="", help="mechanism store (swm2.gml) for the GML layer; empty: the baseline")
    p.add_argument("--readings", default="", help="reading store (swm2.gml.readings) for the reading-prior layer")
    p.add_argument("--fake", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    ns = argparse.Namespace(**F200, name=a.name, cap=a.cap, fake=a.fake, resume=a.resume, force=False,
                            strong_model="claude-opus-5-5" if a.strong else "", strong_cap=a.strong_cap,
                            no_knowledge=False, seed=0, config="arc2", unsealed=True)
    from swm2.carc import ablate
    from swm2.carc import budget as budget_mod
    state = load_state(a.state)
    state, hook = ablate.apply(a.ablation, state)
    h0 = common.sha(state) if state is not None else common.sha(None)

    if a.gml:
        import swm2.carc.ensemble as ens_mod
        from swm2.gml.learner import GMLCarcLearner
        mstate = json.loads(Path(a.gml).read_text())

        class Bound(GMLCarcLearner):
            def __init__(self, llm, **kw):
                super().__init__(llm, mech_state=mstate, **kw)
        ens_mod.EnsembleCarcLearner = Bound          # run.make_learner imports the class at call time
    if a.readings:
        import swm2.carc.ensemble as ens_mod
        from swm2.gml.readings import ReadingCarcLearner
        rstate = json.loads(Path(a.readings).read_text())

        class BoundR(ReadingCarcLearner):
            def __init__(self, llm, **kw):
                super().__init__(llm, reading_state=rstate, **kw)
        ens_mod.EnsembleCarcLearner = BoundR
    orig_make = R.make_learner

    def make_learner(args, *, arm, state, frozen, trace):
        L = orig_make(args, arm=arm, state=state, frozen=frozen, trace=trace)
        assert L.learn is False and L.restore_on_reset is True
        hook(L)
        want = common.sha(L.stores.state)
        hlog = Path(trace).parent / "state_hashes.jsonl"
        orig_reset, orig_act = L.reset, L.act
        seen: set[int] = set()

        def check(where: str, step: int | None) -> None:
            got = common.sha(L.stores.state)
            with hlog.open("a") as f:
                f.write(json.dumps({"where": where, "step": step, "sha": got, "ok": got == want}) + "\n")
            if got != want:
                raise RuntimeError(f"state isolation broken at {where} step {step}")

        def reset():
            orig_reset()
            hook(L)
            check("reset", None)

        def act(obs):
            budget_mod.CALL_CONTEXT["step"] = obs.step
            if obs.step not in seen:
                seen.add(obs.step)
                check("first_act", obs.step)
            return orig_act(obs)
        L.reset, L.act = reset, act
        check("start", None)
        return L

    R.make_learner = make_learner
    s = schedule_for(a.select, a.offset, a.limit)
    work = Path(os.environ["CARC_WORK"]) / a.name
    meta = {"code": common.code_hashes(["experiments/swm3/transfer/frozen_eval.py",
                                        "experiments/swm3/transfer/common.py", "src/swm2/carc/ablate.py",
                                        "src/swm2/gml/learner.py", "src/swm2/gml/mechanisms.py",
                                        "src/swm2/gml/readings.py"]),
            "args": vars(a), "settings": {k: v for k, v in vars(ns).items() if k not in ("name",)},
            "state_sha256": h0, "state_file_sha256": (hashlib.sha256(Path(a.state).read_bytes()).hexdigest()
                                                      if a.state != "empty" else None),
            "readings_sha256": hashlib.sha256(Path(a.readings).read_bytes()).hexdigest() if a.readings else None,
            "gml_sha256": hashlib.sha256(Path(a.gml).read_bytes()).hexdigest() if a.gml else None,
            "salt_sha256": hashlib.sha256((Path(a.salt_from) / "alias-salt").read_bytes()).hexdigest(),
            "slots_sha256": common.sha([[x.task_id, x.instance_seed] for x in s.slots]),
            "budget_at_start": common.BUDGET.status(), "t0": time.time()}
    # beside the run directory (run.py's run_one wipes the directory of a fresh run), then copied into it
    side = work.parent / f"{a.name}.transfer_meta.json"
    side.write_text(json.dumps(meta, indent=1))
    t0 = time.time()
    out = R.run_one(ns, s, arm="ours", state=state, frozen=True, salt_from=Path(a.salt_from),
                    extra={"kind": "transfer:held-out", "select": a.select, "offset": a.offset,
                           "ablation": a.ablation, "gml": bool(a.gml), "readings": bool(a.readings), "state_kind": "empty" if a.state == "empty" else "loaded",
                           "state_sha256": h0, "slots_sha256": meta["slots_sha256"],
                           "salt_sha256": meta["salt_sha256"], "strong": a.strong,
                           "code": meta["code"]})
    meta["wall_s"] = round(time.time() - t0)
    (work / "transfer_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: out[k] for k in ("all", "counters", "stores", "stopped")}, indent=1))
    print(f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
