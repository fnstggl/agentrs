"""EXECUTION_PRIORITIES 5 and 6: do proposals conditioned on the structure of the current failure beat unconditional ones at the same number of evaluations?

Arms trained with identical networks, problems, steps and evaluations: full; targetonly (sees the task, not where the current program fails); nofailure (inputs
and program only: general architectural bias); shuffled (failures of another problem). Untrained opponents: random programs over the same operations with the same,
4x and unlimited evaluations. Interventions on the finished full inventor: failure removed, target only, failure of another problem.
Unseen: nesting of operations never practised (newpairs), deeper nesting (deeper), more hidden terms and more turns than practised (longer)."""
import numpy as np
import torch

from swm2.investigation import invent as V
from swm2.investigation import meta as M


def run(arm, seed, steps=1200, labels="own"):
    torch.manual_seed(seed)
    net = V.Inventor()
    salt = 100 + seed if seed else 9                                                         # seed 0 is the development run
    look = lambda a, **k: {q: V.judge(net, q, a, salt=salt, **k) for q in V.KINDS}
    out = {"arm": arm, "seed": seed, "params": sum(p.numel() for p in net.parameters()), "untrained": look(arm)}
    out["practice"] = V.practise(net, steps, arm, seed=seed, log=100, labels=labels)
    out["trained"] = look(arm)
    out["more_turns"] = {q: V.judge(net, q, arm, turns=10, salt=salt) for q in ("longer", "deeper")}
    if arm == "full":
        out["interventions"] = {a: look(a) for a in ("nofailure", "targetonly", "shuffled")}
    M.save(f"inventor_{arm}_{seed}", out)
    torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/inventor_{arm}_{seed}.pt")
    print(arm, seed, {q: [round(float(np.mean(x)), 3) for x in v["log_ratio"]] for q, v in out["trained"].items()}, flush=True)


def chance(seed):
    """Random programs over the same operations, the same problems and the same number of evaluations as the arms of this seed."""
    M.save(f"inventor_random_{seed}", {"arm": "random", "seed": seed, "trained": {q: V.judge(None, q, salt=100 + seed) for q in V.KINDS}})


def opponents():
    out = {f"random{K}": {q: V.judge(None, q, K=K, salt=9) for q in V.KINDS} for K in (8, 32, 400)}
    out["random8_more_turns"] = {q: V.judge(None, q, turns=10, salt=9) for q in ("longer", "deeper")}
    M.save("inventor_opponents", out)
    print({k: {q: round(float(np.mean(x["log_ratio"][-1])), 3) for q, x in v.items()} for k, v in out.items()}, flush=True)


def screened(seed):
    """The strongest conventional opponent with the same number of validations: all candidates are fitted on the learning rows and the best are validated (greedy search).
    Added on 2026-12-27 after the seeds 1-4 had been registered, before any of their results was read."""
    salt = 100 + seed if seed else 9
    out = {"arm": "screen", "seed": seed, "trained": {q: V.judge("screen", q, salt=salt) for q in V.KINDS}, "one": {q: V.judge("screen", q, K=1, salt=salt) for q in V.KINDS}}
    M.save(f"inventor_screen_{seed}", out)
    print("screen", seed, {q: round(float(np.mean(v["log_ratio"][-1])), 3) for q, v in out["trained"].items()}, {q: round(float(np.mean(v["log_ratio"][-1])), 3) for q, v in out["one"].items()}, flush=True)
