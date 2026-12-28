"""One complete episode, written down link by link; research and deployment are two processes that share a file of sentences. python live.py NAME SEED MEMORY.SET AGENT|evolution [learn=2.0.1.1.0.1 kids=24 purse=230000 show=0]
Research (this process, ``episode.research_episode``): before every round the forecast for each child is on record, then the children are trained and paid, then the next round is decided. Export: sentences only, their sha256.
Deployment (a second process, started with the name of that file and nothing else): new learners from fresh random weights on the acquired rows, private judge. ``show``: the problem whose whole chain is printed; it is fixed on the command line.
Checked here and written into the record: the file holds no number of a trial; the deployed graphs are the exported ones; every graph of the final four has an unbroken line of parents back to a first graph; forecasts were written before the outcome existed."""
import hashlib
import json
import os
import subprocess
import sys
import time

import torch

from swm2.v3gpu import contract, episode as E, graph as G, lab as LAB, records as RD, teach as T, worlds as W
from arena import network, remembered
from scout import HEAR

B, ROWS = 16, 2048
host = lambda seed: T.problems(f"live {seed}", B, W.DEVELOP, most=ROWS)


def plan_of(kw):
    return LAB.Plan(updates=150, batch=128, purse=float(kw.get("purse", 230000)), whole=True, learn=LAB.learning(kw.get("learn", "2.0.1.1.0.1")))


def deploy(file, seed, kw):
    """The second process"""
    raw = open(file, "rb").read()
    d = json.loads(raw)
    key, w, env, _ = host(seed)
    from types import SimpleNamespace
    r = LAB.fresh(SimpleNamespace(texts=d["sentences"], top=d["top"], B=B, chosen=None), env, ROWS, plan_of(kw), key, W.Judge(w, 1024))
    print(json.dumps(dict(pid=os.getpid(), read=hashlib.sha256(raw).hexdigest(), mixture=[round(float(x), 4) for x in r.mix], each=[[round(float(y), 4) for y in x] for x in r.each], work=[round(float(x)) for x in r.work])))


if __name__ == "__main__":
    contract.check()
    if sys.argv[1] == "deploy":
        deploy(sys.argv[2], int(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:]))
        sys.exit()
    name, seed, mem, who, kw = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], dict(a.split("=", 1) for a in sys.argv[5:])
    b, kids, t0 = int(kw.get("show", 0)), int(kw.get("kids", 24)), time.time()
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    key, w, env, _ = host(seed)
    first, J, log = remembered(mem, {}), W.Judge(w, 1024), []
    policy = LAB.evolution()
    if who != "evolution":
        a, hear, n = network(who)
        policy = LAB.scouted(a, times=8, n=n, own=True, **HEAR[hear])

    def said_first(notes, t, k, m):                                                          # the host notes when a forecast was there and that no outcome of the round was
        r = policy(notes, t, k, m)
        f = getattr(notes, "said_before", None)
        log.append(dict(round=t, outcomes_known=notes.N, forecast=None if not f else hashlib.sha256(f[-1][2].numpy().tobytes()).hexdigest()[:16], private_visible=notes.loss is not None))
        return r
    art, trace, N = E.research_episode(None, env, plan_of(kw), key, policy=said_first, memory=first.pick(torch.arange(len(first), device="cuda").repeat(B)), kids=kids, n=ROWS, read=256, J=J)
    file = f"{RD.RUNS}/v3_live_{name}_export.json"
    raw = json.dumps(dict(top=art.top, sentences=art.texts), sort_keys=True).encode()
    open(file, "wb").write(raw)
    sha = hashlib.sha256(raw).hexdigest()
    held, born, parent, private = N.held.cpu(), N.born.cpu(), N.parent.cpu(), N.loss.cpu()
    text = lambda j: N.pick(torch.full((B, 1), j, device="cuda")).text(b)
    lines, whole = [], True
    for q in range(B):
        for j in art.chosen[q].tolist():
            line = [j]
            while int(born[q, line[-1]]) > 0:
                p = int(parent[q, line[-1]])
                whole &= 0 <= p < line[-1] and int(born[q, p]) < int(born[q, line[-1]]) and float(held[q, p]) > LAB.NEVER / 2
                line.append(p)
            if q == b:
                lines.append(line[::-1])
    rounds, before = [], 0
    for r in trace:
        m = r["held"].shape[1]
        ok = r["held"][b] > LAB.NEVER / 2
        x = dict(round=r["round"], known_before=before, trained=int(ok.sum()), best_so_far=round(float(held[b, :before + m].max()), 4), spent=round(float(r["spent"][b])), deciding=None if r["decided"] is None else round(float(r["decided"][b])))
        if r["forecast"] is not None and bool(ok.any()):
            f, was = -r["forecast"][b, :, 0].float(), held[b, :before].max()
            x.update(best_forecast=round(float(f.max()), 3), came=round(float((r["held"][b, f.argmax()] - was) * 10), 3), rank_agreement=round(float(torch.corrcoef(torch.stack([f[ok].argsort().argsort().float(), r["held"][b][ok].argsort().argsort().float()]))[0, 1]), 3) if int(ok.sum()) > 2 else None)
        rounds.append(x)
        before += m
    sizes = N.N
    chain = [[dict(graph=json.loads(text(j)), held=round(float(held[b, j]), 4), round=int(born[b, j])) for j in l] for l in lines[:2]]
    del N, policy
    torch.cuda.empty_cache()
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "deploy", file, str(seed), *sys.argv[5:]], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    d = json.loads(out)
    checks = dict(another_process=d["pid"] != os.getpid(), same_bytes=d["read"] == sha, only_sentences=all(set(json.loads(x)) <= {"nodes", "rounds", "v", "s", "out", "learn"} for x in art.texts), unbroken_lines=whole,
                  decided_before_outcomes=all(x["outcomes_known"] == sum(y["held"].shape[1] for y in trace[:x["round"]]) for x in log), private_loss_out_of_reach=not any(x["private_visible"] for x in log))
    rec = dict(seed=seed, memory=mem, who=who, learn=kw.get("learn", "2.0.1.1.0.1"), kids=kids, commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip(), checks=checks, export_sha256=sha, shown=b, mechanism=w.name(b),
               classes=int(env.k[b]), rounds=rounds, lines=chain, decisions=log, exported=[json.loads(x) for x in art.texts[b * art.top:(b + 1) * art.top]], deployed=dict(mixture=d["mixture"][b], each=d["each"][b], work=d["work"][b]), before_search=round(float(private[b, :64][held[b, :64].argmax()]), 4),
               all_problems=dict(mixture=d["mixture"], mean=round(sum(d["mixture"]) / B, 4), graphs=sizes), seconds=round(time.time() - t0), complete=True)
    print(json.dumps({k: rec[k] for k in ("checks", "mechanism", "rounds", "before_search", "deployed")}), flush=True)
    if not all(checks.values()):
        raise SystemExit(f"broken link: {checks}")
    RD.save(f"v3_live_{name}", rec)
