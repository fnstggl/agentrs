"""Experience with a kind of operation, judged over kinds nobody has seen (DESIGN_KINDS.md).
kinds.py draw SALT KINDS PUBLIC PRIVATE        the packet: past problems and new ones; answers and values go into the private file only
kinds.py answer PUBLIC FOLDER KIND ...         my learner; it reads the public file and nothing else
kinds.py told PUBLIC PRIVATE OUT.npz KIND ...  privileged: the same prior from true operations
kinds.py judge PUBLIC PRIVATE FILE.npz ...     losses and intervals over kinds"""
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src")]
from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import kinds as KI, manner as MA, pins, revise as RV                         # noqa: E402

PAST, SEEN, PAID, ASKED, NEW, AT = 1024, 24, 48, 64, 32, (0, 4, 8, 16, 24, 32, 48)
HOW = dict(rounds=200, weight=4., over=1.8)
R_KEYS = ("W", "p", "o", "k", "cuts")


def draw(salt, count, past=PAST, new=NEW):
    count = int(count)
    g = S.rng("v3 kinds readouts", salt)
    pool = [KI.Readout(g) for _ in range(256)]
    kinds, thrown = KI.draw(salt, count)
    many, _ = KI.draw(f"{salt} mixed", past)
    of = {R.W.tobytes(): j for j, R in enumerate(pool)}

    def packed(D):
        return {"x": D["x"].astype(np.float16), "v": D["v"].astype(np.float16), "y": D["y"].astype(np.uint8), "r": np.array([of[w.tobytes()] for w in D["W"]], np.uint8)}
    pub, prv = {f"readout_{q}": np.array([getattr(R, q) for R in pool]) for q in R_KEYS}, {}
    P = [packed(KI.world([KI.either(op)], (salt, "past", i), past, SEEN, pool=pool)) for i, (op, _) in enumerate(kinds)]
    M = packed(KI.world([KI.either(op) for op, _ in many], (salt, "mixed"), past, SEEN, pool=pool))
    for q in ("x", "v", "y", "r"):
        pub[f"past_{q}"], pub[f"mixed_{q}"] = np.stack([p[q] for p in P]), M[q]
    T, U, order, crossed = [], [], [], []
    for i, (op, _) in enumerate(kinds):
        D = KI.world([KI.either(op)], (salt, "new", i), new, PAID, ASKED, pool=pool, twins=True)
        j = S.rng("v3 kinds order", salt, i).permutation(2 * new)
        T.append({q: v[j] for q, v in packed(D).items()})
        U.append(D["u"][j])
        order.append(j)
        crossed.append(np.roll(D["y"], new, 0)[j][:, 8:32])                                  # what the twin says at the same rows
    t = {q: np.stack([d[q] for d in T]) for q in T[0]}
    pub |= {"new_x": t["x"], "new_v": t["v"], "new_r": t["r"], "new_y": t["y"][:, :, :PAID], "crossed_y": np.stack(crossed).astype(np.uint8)}
    prv |= {"asked_y": t["y"][:, :, PAID:], "u": np.stack(U), "order": np.stack(order), "kinds": np.array(json.dumps([f for _, f in kinds])), "thrown": thrown, "salt": np.array(salt)}
    return pub, prv, kinds


def problems(pub, what, i=None):
    """Problems of the packet as the learner wants them"""
    x, v, y, r = (pub[f"{what}_{q}"] if i is None else pub[f"{what}_{q}"][i] for q in ("x", "v", "y", "r"))
    C = np.stack([KI.Readout(**{q: pub[f"readout_{q}"][j] for q in R_KEYS}).curves(w.astype(float)) for j, w in zip(r, v)])
    return {"x": x.astype(np.float32), "y": y.astype(np.int64), "curves": C, "rows": y.shape[1]}


def forecasts(M, T, ask, seed):
    """Restarted at every number of labels -> forecasts [labels, problems, questions, C], log probability given to all labels before they were heard [labels, problems]"""
    P, E = [], [np.zeros(len(T["y"]))]
    for l, m in zip(AT, (*AT[1:], None)):
        p, _, e = MA.answers(M, T, l, ask, seed=seed, upto=m)
        P.append(p)
        E.append(E[-1] + e if m else None)
    return np.stack(P), np.stack(E[:-1])


def either_or(a, b):
    """Two readers beside each other, half the belief each before the first label"""
    w = 1 / (1 + np.exp(np.clip(b[1] - a[1], -50, 50)))[:, :, None, None]
    return w * a[0] + (1 - w) * b[0]


def practised(pub, folder, j):
    """The learner after the whole past of kind ``j`` (None: of the mixed past), kept in a file"""
    f = os.path.join(folder, f"manner.{'mixed' if j is None else j}.npz")
    if not os.path.exists(f):
        t = time.time()
        M, book = MA.practise(MA.Manner(), problems(pub, "mixed") if j is None else problems(pub, "past", j), **HOW)
        np.savez(f + f".{os.getpid()}.npz", m=M.m.numpy(), L=M.L.numpy(), seconds=time.time() - t, best=min(book, key=lambda q: q[1])[0])
        os.replace(f + f".{os.getpid()}.npz", f)
    z, M = np.load(f), MA.Manner()
    M.m, M.L = torch.tensor(z["m"]), torch.tensor(z["L"])
    return M, dict(seconds=round(float(z["seconds"]), 1), rounds=int(z["best"]))


def answer(pub, i, folder, seed=0):
    """-> {arm: [labels, problems, questions, C]}, facts"""
    (mixed, _), (foreign, _) = practised(pub, folder, None), practised(pub, folder, (i + 1) % len(pub["past_y"]))
    T, P, none, ask = problems(pub, "new", i), problems(pub, "past", i), MA.Manner(), slice(PAID, PAID + ASKED)
    own, facts = {}, {"seconds": {}}
    own[PAST], q = practised(pub, folder, i)
    facts["seconds"][f"own {PAST}"], facts[f"rounds {PAST}"] = q["seconds"], q["rounds"]
    for n in (64, 256):
        t = time.time()
        own[n], book = MA.practise(none, MA.part(P, np.arange(min(n, len(P["y"])))), seed=seed, **HOW)
        facts["seconds"][f"own {n}"], facts[f"rounds {n}"] = round(time.time() - t, 1), min(book, key=lambda q: q[1])[0]
    best = own[PAST]
    arms = {"none": none, "mixed": mixed, "foreign": foreign, **{f"own {n}": own[n] for n in (64, 256, PAST)}, "pointwise": MA.Pointwise(best, mixed), "pointwise, generic": MA.Pointwise(best, none)}
    t = time.time()
    said = {n: forecasts(M, T, ask, seed) for n, M in arms.items()}
    out = {n: p for n, (p, _) in said.items()}
    facts["seconds"]["one arm, all reads"] = round((time.time() - t) / len(arms), 1)
    out["own or mixed"], out["foreign or mixed"] = either_or(said[f"own {PAST}"], said["mixed"]), either_or(said["foreign"], said["mixed"])      # memory beside the generic reader, by what each had said of the labels
    out["recall"] = np.stack([np.stack(MA.recall(none, T, P, l, ask, seed, whole=True)) for l in AT])
    # after 8 labels: go on with 24 new ones, the twin's replies, or the old ones again; and from the start with all 32. The same number of steps each
    z = MA.answers(best, T, 8, ask, seed=seed, steps=160)[1]
    y = T["y"].copy()
    y[:, 8:32] = pub["crossed_y"][i]
    go = lambda l, y=None: MA.answers(best, T, l, ask, y=y, seed=seed + 1, steps=160, start=z)[0]
    fork = {"on": go(32), "crossed": go(32, y), "again": go(8), "restart": MA.answers(best, T, 32, ask, seed=seed + 2)[0], "restored": go(32)}
    return out, fork, facts


def told_prior(op, seed):
    return MA.told(MA.Manner(), KI.either(op), np.random.default_rng(seed), count=3000)


def loss(p, y):
    """[..., problems, questions, C], [problems, questions] -> [..., problems]"""
    q = np.maximum(np.take_along_axis(p, np.broadcast_to(y[..., None], (*p.shape[:-1], 1)).astype(int), -1)[..., 0].astype(float), 1e-6)
    return -np.log(q / np.maximum(p.astype(float).sum(-1), 1e-6)).mean(-1)


def needed(own, level):
    """Smallest number of labels (straight lines between those measured) at which the mean loss is down to ``level``; more than all of them: nan"""
    for (a, x), (b, y) in itertools.pairwise(zip(AT, own)):
        if x <= level:
            return float(a)
        if y <= level:
            return a + (b - a) * (x - level) / (x - y)
    return float("nan")


def judge(pub, prv, files):
    y, L, F, facts = prv["asked_y"], {}, {}, {}
    for f in files:
        z = np.load(f)
        for a in z.files:
            if a.startswith(("arm:", "fork:")):
                for i, p in zip(z["kinds"], z[a]):
                    (L if a[0] == "a" else F).setdefault(a.split(":", 1)[1], {})[int(i)] = loss(p, y[int(i)]).mean(-1)
        if "facts" in z.files:
            facts |= {int(i): q for i, q in zip(z["kinds"], json.loads(str(z["facts"])))}
    whole = [i for i in range(len(y)) if all(i in v for v in L.values())]
    V = {a: np.array([v[i] for i in whole]) for a, v in L.items()}                           # [kinds, labels]
    say = lambda d: [round(float(q), 4) for q in RV.interval(d)] + [int((d > 0).sum())]
    over = lambda a, b: {str(m): say(V[b][:, j] - V[a][:, j]) for j, m in enumerate(AT)}
    top = f"own {PAST}"
    out = {"kinds": len(whole), "labels": AT, "loss": {a: np.round(v.mean(0), 4).tolist() for a, v in V.items()}}
    if top in V:
        C = out["contrasts"] = {f"{a} over {b}": over(a, b) for a, b in ((top, "none"), (top, "mixed"), (top, "own 256"), ("own 256", "own 64"), ("own 64", "none"), (top, "pointwise"), (top, "pointwise, generic"), ("pointwise", "mixed"), (top, "foreign"),
                                                                        (top, "recall"), ("mixed", "none"), ("foreign or mixed", "mixed"), ("own or mixed", "mixed"), (top, "own or mixed"), ("told", top)) if a in V and b in V}
        n = [[needed(V[a][i], V["mixed"][i, j]) for a in (top,)] for i in range(len(whole)) for j in (AT.index(24), AT.index(48))]
        n = np.array(n).reshape(len(whole), 2)
        out["labels own needs for what mixed reaches"] = {str(m): dict(mean=round(float(np.nanmean(n[:, j])), 1), interval=[round(float(q), 1) for q in RV.interval(n[~np.isnan(n[:, j]), j])], never=int(np.isnan(n[:, j]).sum())) for j, m in enumerate((24, 48))}
        saved = 48 - np.nanmean(n[:, 1])
        out["new operations until the past is paid back (labels, at what mixed reaches with 48)"] = round(PAST * SEEN / saved) if saved > 0 else None
        G = {a: np.array([v[i] for i in whole]) for a, v in F.items()}
        out["after 8 labels"] = {"loss": {a: round(float(v.mean()), 4) for a, v in G.items()}, **{f"on over {b}": say(G[b] - G["on"]) for b in ("again", "crossed", "restart")}, "restored equals on": bool(np.array_equal(G["restored"], G["on"]))}
        low = lambda a, *m, over=0.: all(C[a][str(q)][1] > over for q in m)
        out["verdicts"] = {"1 new operations are cheaper after experience with their kind: own over none and over mixed at 8, 24, 48": low(f"{top} over none", 8, 24, 48) and low(f"{top} over mixed", 8, 24, 48),
                           "2 it grows: 1024 over 256 and 256 over 64 at 8 and 24": low(f"{top} over own 256", 8, 24) and low("own 256 over own 64", 8, 24),
                           "3 it learned what one observation says about another: own over the pointwise control at 8 and 24": low(f"{top} over pointwise", 8, 24),
                           "4 of this kind only: own over foreign at 8, 24, 48, and a foreign past beside the generic reader does no harm (above -.01 everywhere)": low(f"{top} over foreign", 8, 24, 48) and low("foreign or mixed over mixed", *AT, over=-.01),
                           "5 abstraction, not recall: own over recall at 8, 24, 48": low(f"{top} over recall", 8, 24, 48),
                           "6 further labels are used: on over again and over crossed, no worse than a restart (above -.005)": all(out["after 8 labels"][f"on over {b}"][1] > 0 for b in ("again", "crossed")) and out["after 8 labels"]["on over restart"][1] > -.005}
        out["seconds"] = {q: round(float(np.mean([f["seconds"][q] for f in facts.values()])), 1) for q in next(iter(facts.values()))["seconds"]} if facts else None
        out["by kind, own over mixed at 8 and 24"] = np.round((V["mixed"] - V[top])[:, [AT.index(8), AT.index(24)]], 3).tolist()
    if "u" in prv:
        out["loss with the true operation"] = round(float(np.mean([-np.log(np.maximum(1e-6, MA.fits(torch.tensor(prv["u"][i][:, None, PAID:]), torch.as_tensor(problems({**pub, "new_y": np.concatenate([pub["new_y"], y], 2)}, "new", i)["curves"][:, PAID:]).gather(2, torch.tensor(y[i].astype(int))[:, :, None, None].expand(-1, -1, 1, KI.BINS))[:, :, 0]).numpy())).mean() for i in whole])), 4)
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    torch.set_num_threads(1)
    if a[0] == "draw":
        pub, prv, _ = draw(*a[1:3])
        np.savez_compressed(a[3], **pub), np.savez_compressed(a[4], **prv)
    elif a[0] == "judge":
        print(json.dumps({"read_with": receipt, **judge(dict(np.load(a[1])), dict(np.load(a[2])), a[3:])}, indent=1).replace("\n    ", " "))
    elif a[0] == "told":
        pub, prv, who = dict(np.load(a[1])), dict(np.load(a[2])), list(map(int, a[4:]))
        kinds = KI.draw(str(prv["salt"]), len(pub["new_y"]))[0]
        np.savez_compressed(a[3], kinds=who, **{"arm:told": np.array([forecasts(told_prior(kinds[i][0], i), problems(pub, "new", i), slice(PAID, PAID + ASKED), 0)[0] for i in who], np.float16)})
    else:
        pub, who = dict(np.load(a[1])), list(map(int, a[3:]))
        os.makedirs(a[2], exist_ok=True)
        for i in who:
            f = os.path.join(a[2], f"kind.{i}.npz")
            if os.path.exists(f):
                continue
            x, q, n = answer(pub, i, a[2])
            np.savez_compressed(f + ".part.npz", kinds=[i], facts=json.dumps([n]), **{f"arm:{b}": np.array([v], np.float16) for b, v in x.items()}, **{f"fork:{b}": np.array([v], np.float16) for b, v in q.items()})
            os.replace(f + ".part.npz", f)
            print("finished", i, n, flush=True)
