"""F6 / addendum 6: does the learner choose an action because of what becomes possible later? Paired problems, fixed budget, frozen continuations.

Arms: full = returns after the frozen policy has finished; myopic = judged at once; noclue = the sign is missing; shuffled = returns of other actions. These
learn first to read evidence (answer head only, on histories that are partly privileged, so that informative readings occur at all) and then to investigate; scratch = everything at once from the start. In the scratch run and
in the staged run without rich histories the reader never learned the path (random play reaches it in under 1% of the histories): FAILURE_LEDGER V2. With them but without led starts
it read the path and the policy still stayed in the trap, because it never met the states in which the path pays."""
import time

import numpy as np
import torch

from swm2.investigation import decide as D
from swm2.investigation import meta as M
from swm2.investigation import pilots as P

W = dict(warm=1000, wide=256, rich=0.75, starts=0.5)
ARMS = {"full": W, "myopic": dict(horizon=0, **W), "noclue": W, "shuffled": dict(shuffle=True, **W), "scratch": {}}
E = dict(credit="expected", **W)                                                             # repaired credit rule (FAILURE_LEDGER V10)
ARMS |= {"full2": E, "myopic2": dict(E, horizon=0), "noclue2": E, "shuffled2": dict(E, shuffle=True)}
C = dict(credit="critic", **W)                                                               # second repair: V10 gambles, "expected" forgets rare actions
ARMS |= {"full3": C, "myopic3": dict(C, horizon=0), "noclue3": C, "shuffled3": dict(C, shuffle=True)}
O = dict(credit="cooling", **W)                                                              # third repair: optimism finds the plan, the expectation then corrects it
ARMS |= {"full4": O, "myopic4": dict(O, horizon=0), "noclue4": O, "shuffled4": dict(O, shuffle=True)}
ARMS |= {a[:-1] + "5": v for a, v in ARMS.items() if a.endswith("3")}                          # like 3, but the critic predicts a distribution over returns (its squared error never learned them)
T = dict(credit="hindsight", **W)                                                             # two roles: the hopeful rule only explores, the expected return decides (found on seed 0 with finished networks: V10, 4th continuation)
for q, follow in (("6", "policy"), ("7", "critic")):                                          # who finishes the branches while learning: the explorer or the one that decides
    ARMS |= {"full" + q: dict(T, follow=follow), "myopic" + q: dict(T, follow=follow, horizon=0), "noclue" + q: dict(T, follow=follow), "shuffled" + q: dict(T, follow=follow, shuffle=True)}
    ARMS |= {a + q: dict(T, follow=follow) for a in ("once", "untied", "fourfold")}
ARMS |= {"wander7": dict(T, follow="critic", wander=True), "nocluewander7": dict(T, follow="critic", wander=True)}      # the simpler rival named by the architecture challenger (V7)
ARMS["summed7"] = dict(T, follow="critic")                                                    # control: as many weights as "bound", sums instead of products
ARMS |= {a + "bound7": dict(T, follow="critic", **({"horizon": 0} if a == "myopic" else {"shuffle": True} if a == "shuffled" else {})) for a in ("", "myopic", "noclue", "shuffled")}      # actions and situation are multiplied
SHAPE = {**{a + "bound": dict(bind=True) for a in ("", "myopic", "noclue", "shuffled")}, "summed": dict(bind="sum"), "once": dict(depth=1), "untied": dict(depth=1, blocks=4), "fourfold": dict(depth=4)}    # is it the repeated pass? one pass with the same weights; one pass through twice as many different layers (equal computation, twice the numbers); four passes
SIZE = dict(d=64, blocks=2, depth=2, slots=6)                                                  # (scratch seed 0 ran at d=96, slots=8)


def fixed(plan):
    """A fixed list of named actions, the same for every problem."""
    def f(env):
        want = np.array([D.Twins.NAMES.index(plan[min(k, len(plan) - 1)]) for k in env.n])
        return (env.perm == want[:, None]).argmax(1)
    return f


def privileged(env):
    """Knows the hidden key and lens: the best that three units can buy."""
    want = np.where(env.n == 0, env.clue, np.where(env.n == 1, 2 + env.lens, 4))
    return (env.perm == want[:, None]).argmax(1)


def report(net, clue=True, seed=0, B=600):
    env = lambda k=0: D.Twins(np.random.default_rng([77, seed, k]), B, clue)
    e = env()
    out = {}
    for nm, f in {"learned": D.by_policy(net), "explorer": D.by_policy(net, by="policy"), "random": D.at_random(5), "myopic_exact": D.myopic_exact(net), "fixed_peek": fixed(["peek", "stop"]), "fixed_path": fixed(["keyA", "lens0", "read"]), "privileged": privileged}.items():
        x = env()
        l, k = D.play(f, x, net)
        each = l.round(4).tolist()
        k = k[:, :3]
        out[nm] = {"loss": float(l.mean()), "exact_loss": float(x.exact().mean()) if clue else None, "right_key_first": float((k[:, 0] == x.clue).mean()), "key_first": float((k[:, 0] < 2).mean()), "peek_first": float((k[:, 0] == 5).mean()),
                   "stop_first": float((k[:, 0] == 6).mean()), "right_lens_second": float((k[:, 1] == 2 + x.lens).mean()) if k.shape[1] > 1 else 0.0}
        if nm in ("learned", "explorer", "myopic_exact", "fixed_peek"):
            out[nm]["per_problem"] = each
        if nm == "learned":                                                                  # the two halves are twins: do opposite signs reverse the first choice?
            h = B // 2
            out[nm]["twins_reversed"] = float(((k[:h, 0] == 0) & (k[h:, 0] == 1)).mean())
    # forced interventions on the first action, every branch finished by the learned policy
    R, _ = D.branches(net, env(), 20)
    R0, _ = D.branches(net, env(), 0)
    kind = np.take_along_axis(R, np.argsort(e.perm, 1), 1)                                   # position -> named action
    kind0 = np.take_along_axis(R0, np.argsort(e.perm, 1), 1)
    i = np.arange(B)
    named = lambda x: {"right_key": -float(x[i, e.clue].mean()), "wrong_key": -float(x[i, 1 - e.clue].mean()), "peek": -float(x[:, 5].mean()), "stop": -float(x[:, 6].mean()), "lens": -float(x[:, 2:4].mean()), "read": -float(x[:, 4].mean())}
    out["forced_final_loss"], out["forced_immediate_loss"] = named(kind), named(kind0)
    x = env()
    out["ranking_first"] = D.ranking(net, x)
    x.step(D.by_policy(net)(x))
    live = np.flatnonzero(~x.done())
    out["ranking_second"] = D.ranking(net, x.clone(live)) if len(live) > 20 else None
    out["depth"] = {d: float(D.play(D.by_policy(net, depth=d), env(), net)[0].mean()) for d in (1, 2, 4)}
    return out


def run(arm, seed, rounds=250, minutes=None, tag=""):
    clue = not arm.startswith("noclue")
    torch.manual_seed(seed)
    net = D.Policy(D.Twins.FT, D.Twins.FA, answers=4, bins=31 if arm[-1] in "567" else 0, by="critic" if arm[-1] in "67" else "policy", **dict(SIZE, **SHAPE.get(arm.rstrip("67"), {})))
    before = report(net, clue, seed)
    t = time.process_time()
    rec = D.learn(lambda r, B: D.Twins(r, B, clue), net, rounds=rounds, B=96, seed=seed, minutes=minutes, log=50, **ARMS[arm])
    M.save(f"twins_{arm}{tag}_{seed}", {"arm": arm, "seed": seed, "train": rec, "cpu_s": round(time.process_time() - t, 1), "params": sum(p.numel() for p in net.parameters()), "weights": P.digest({a: b.numpy() for a, b in net.state_dict().items()}), "untrained": before, "trained": report(net, clue, seed)})
    r = report(net, clue, seed)
    print(arm, seed, {k: round(v["loss"], 3) for k, v in r.items() if isinstance(v, dict) and "loss" in v}, r["learned"]["twins_reversed"], r["forced_final_loss"], flush=True)
    torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/twins_{arm}{tag}_{seed}.pt")
