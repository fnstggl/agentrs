"""How should trainings be spent? python fidelity.py NAME SEED CHOICE [rows=2048 problems=16 purse=200000 parts=known,new arms=...]
One purse of operations for proposals and trials after the 64 first graphs (trained as each arm trains), then the same deployment for all: the four graphs with the best held scores, fresh weights, 1000 updates on all rows.
Arms: NAME:UPDATESxBATCH:KIDS, NAME one of evolution, library, chance, screened."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, lab as LAB, records as RD, teach as T, worlds as W
from evidence import pair
from read import Library

ARMS = "evolution:300x128:48,evolution:150x128:96,evolution:150x64:192,evolution:75x64:384,screened:300x128:48,screened:150x64:192,library:150x64:192,chance:150x64:192"


def order(lib):
    texts = [G.canon(lib.graphs.text(i)) for i in range(len(lib.graphs))]
    o = [texts.index(G.canon(t)) for t in json.load(open(f"{RD.RUNS}/v3_portfolio_port0b.json"))["sets"]["one for all"]["graphs"] if G.canon(t) in texts]
    return o + [i for i in range(len(texts)) if i not in o]


if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    n, P, purse, S = int(kw.get("rows", 2048)), int(kw.get("problems", 16)), float(kw.get("purse", 200000)), int(kw.get("first", 64))
    print("card", RD.cap(7), "GB", flush=True)
    o, res = torch.tensor(order(lib), device="cuda"), {}
    for part in kw.get("parts", "known,new").split(","):
        key, w, env, _ = T.problems(f"fidelity {seed} {part}", P, W.TRAIN if part == "known" else W.DEVELOP, most=n)
        J, out, info = W.Judge(w, 1024), {}, {}
        for arm in kw.get("arms", ARMS).split(","):
            who, u, kids = arm.split(":")
            u, b = map(int, u.split("x"))
            plan, t0, curve = LAB.Plan(updates=u, batch=b, purse=purse), time.time(), []
            prop = dict(evolution=LAB.evolution(), chance=LAB.chance, library=LAB.shelf(lib.graphs.pick(o[S:])), screened=LAB.screened()).get(who)
            see = lambda N, t: curve.append((round(float((N.spent - (N.start if hasattr(N, "start") else N.spent)).mean())), round(float(N.loss.gather(1, N.held.argmax(1)[:, None]).mean()), 4)))
            N = LAB.run(env, n, key, plan, lib.graphs.pick(o[:S].repeat(P)), prop, int(kids), J=J, watch=see)
            d = LAB.deploy(N, J)
            out[arm] = d
            info[arm] = dict(tried=N.N, spent=round(float((N.spent - N.start).mean())), first=round(float(N.start.mean())), deployment=round(float(d.work.mean())), curve=curve, seconds=round(time.time() - t0))
            print(part, arm, "one", round(float(d.one.mean()), 4), "four", round(float(d.mix.mean()), 4), json.dumps(info[arm]), flush=True)
        ref = ARMS.split(",")[0] if ARMS.split(",")[0] in out else list(out)[0]
        res[part] = dict(loss={a: dict(one=round(float(d.one.mean()), 4), four=round(float(d.mix.mean()), 4)) for a, d in out.items()}, against={a: pair(out[ref].mix, d.mix, 8) for a, d in out.items() if a != ref}, info=info, by_problem={a: [round(float(x), 4) for x in d.mix] for a, d in out.items()})
        print(part, json.dumps(dict(against=res[part]["against"])), flush=True)
    RD.save(f"v3_fidelity_{name}", dict(choice=sys.argv[3], rows=n, problems=P, purse=purse, results=res, complete=True))
