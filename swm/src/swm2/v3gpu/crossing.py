"""Connects the owner's ``v3/intervene.py`` to the investigator as it runs: one real episode is frozen when its first trial has been paid and measured but not yet heard; it is told either what really
came out or what came out in another problem with as many classes; the present policy goes on to deployment. Graph, learning rule and next action are then exchanged one by one, every cell with a
fresh learner."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os

import torch

from . import contract
from . import episode as E
from . import graph as G
from . import standalone as SA


def driver():
    """The unchanged reference file at the root of the checkout."""
    spec = importlib.util.spec_from_file_location("v3_intervene", os.path.join(contract.ROOT, "v3", "intervene.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Frozen(Exception):
    pass


def freeze(agent, env, budget, key, policy):
    """Runs an episode until its first trial comes back. -> (state before anything is heard, outcome of the trial, where, cost, forecast) or None if nobody tries anything."""
    got = {}
    real = E.listen

    def stop(agent, env, s, w, feed, tried, on, cost, said, before):
        got.update(s=s.pick(torch.arange(env.B, device=env.dev)), w=w, feed=feed, tried=tried, on=on, cost=cost, said=said, before=before)
        raise Frozen
    E.listen = stop
    try:
        E.research_episode(agent, env, budget, key, policy=policy)
    except Frozen:
        return got
    finally:
        E.listen = real
    return None


def raw(d):
    b = io.BytesIO()
    torch.save(d, b)
    return b.getvalue()


def pairs(agent, env, budget, key, judge, policy, cap=None, most=64):
    """One entry for every pair (problem, donor of the outcome): the table of ``v3/intervene.py`` with absolute private losses, or the reason why it could not be made."""
    run, f = driver().run, freeze(agent, env, budget, key, policy)
    if f is None:
        return []
    out, w = [], f["w"]
    n, k = f["s"].n[w], env.k[w]
    for i in range(min(len(w), most)):
        same = ((n == n[i]) & (k == k[i])).nonzero()[:, 0]
        same = same[same != i]
        if not len(same):
            out.append(dict(problem=int(w[i]), refused="no donor with as many rows and classes"))
            continue
        j = int(same[(int(key[w[i]]) % len(same))])
        b = w[i:i + 1]
        one, jd = env.pick(b), type(judge).__new__(type(judge))
        jd.X, jd.y = judge.X[b], judge.y[b]
        snap = f["s"].pick(b).pack()
        say = lambda q: raw(dict(feed=f["feed"][q:q + 1].cpu(), tried=f["tried"][q:q + 1].cpu()))

        def decide(snapshot, response):
            s, d = E.State.unpack(snapshot, env.dev), torch.load(io.BytesIO(response), map_location=env.dev, weights_only=True)
            zero = torch.zeros(1, dtype=torch.long, device=env.dev)
            E.listen(agent, one, s, zero, d["feed"], d["tried"], f["on"][i:i + 1], f["cost"][i:i + 1], f["said"][b], f["before"][b])
            s.round += 1
            art, tr, _ = E.research_episode(agent, one, budget, s.key, policy=policy, state=s)
            t = torch.full((1,), budget.final, device=env.dev)
            a = json.loads(SA.pack(art, 0, t))
            return dict(action=json.dumps(dict(next=E.WS.ACTIONS[int(tr[0].act[0])], rows=int(art.n[0]))).encode(), graph=json.dumps(a["graph"], sort_keys=True).encode(), update=json.dumps(a["rule"], sort_keys=True).encode(), cost=float(art.work[0]))

        def deploy(action, graph, update, seed):
            rows = torch.tensor([json.loads(action)["rows"]], device=env.dev)
            art, t = SA.unpack([json.dumps(dict(version=1, graph=json.loads(graph), rule=json.loads(update), updates=budget.final)).encode()], rows, env.dev)
            r = E.deploy(art, one, budget, s_key[None], jd, seed=f"crossing {seed}")
            return float(r.loss[0]), float(r.work[0])
        s_key = key[b][0]
        try:
            r = run(snapshot=snap, factual=say(i), swapped=say(j), decide=decide, topology=lambda g: G.canon(g.decode()).encode(), deploy=deploy, seed=1, cap=cap or float(f["s"].cap[b][0]) * 1.5)
            out.append(dict(problem=int(b[0]), donor=int(w[j]), **r))
        except ValueError as e:
            out.append(dict(problem=int(b[0]), donor=int(w[j]), refused=str(e)))
    return out


def seal(agent):
    """Digest of the investigator that was examined."""
    h = hashlib.sha256()
    for k, v in sorted(agent.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]
