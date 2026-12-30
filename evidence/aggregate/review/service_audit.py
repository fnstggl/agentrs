"""Replay service deadlines and prior-head decisions from public records."""
import base64
from collections import Counter, defaultdict
import json
import lzma
from pathlib import Path
from random import Random
import sys

import numpy as np
from aggregate.archive import read as records
from aggregate.review import indicator_check as exact
from aggregate.review import panel as p
from lab.graph import Program
from lab.integer_batch import run as execute

BASE = Path("aggregate")
ARMS = ("memo","guard","fresh","gaussian","hard","incremental","raw")
EARLY = Path(__file__).with_name("service_early.json")


def requests():
    raw = lzma.decompress(base64.decodebytes((BASE/"requests.xz.b64").read_bytes()))
    data = json.loads(raw)
    p.check(p.encoded(data)==raw,"archive encoding")
    for file,stamp in data["lock"]["files"].items():
        p.check(p.digest(Path(file).read_bytes())==stamp,"revision")
    return data


def systems(stream):
    for g in range(16):
        for name in ("select","store"):
            tag = str(g)+"-"+name
            paid = stream[f"obs/{tag}-integrated.json"][0]["rows"]
            terms,flip = p.systems(g)[name]
            rows = [(tuple(w),n) for w,n in paid]
            p.check(len(rows)==32 and flip==rows[0][1]//8,"stream")
            for word,y in rows:
                n = p.physical(terms,word)
                p.check(y==(8-n if flip else n),"input answer")
            yield tag,g,name,terms,flip,rows


def rebuild(root):
    """Optional reconstruction of the missing early predicate lists."""
    import torch
    from aggregate.transfer import model,lock,key
    from aggregate.sparse import solve
    torch.set_num_threads(1)
    stream,archive = records(),requests()
    net = model(root,"live")
    p.check(key(net)==archive["lock"]["net"]==stream["live/run.json"][-1]["key"],"network")
    early = {}
    for tag,g,name,_,flip,rows in systems(stream):
        for n in (4,8):
            result = archive[tag+"-4"]["decisions"]
            out = {}
            for arm,ref in (("fresh",net),("gaussian",None)):
                terms,edits,raw,_ = lock(ref,rows[:n])
                obs = result[arm][str(n)]
                p.check(len(edits)==obs["search"]["edits"] and
                        p.digest(raw.encode())==obs["digest"],"early program")
                out[arm] = terms
            (kind,wiring,orientation),stats = solve(rows[:n])
            terms = tuple((kind,*t) for t in wiring)
            expected = result["hard"][str(n)]
            p.check(flip==orientation and stats==expected["search"] and
                    p.compile_digest(terms)[0]==expected["digest"],"early sparse fit")
            out["hard"] = terms
            early[tag+"-"+str(n)] = out
    return early


def candidate(stream,early,tag,arm,n):
    if arm in ("raw","incremental"):
        return p.NAMED
    key = "fresh" if arm in ("memo","guard","fresh") else arm
    if n<16:
        terms = early[tag+"-"+str(n)][key]
    elif arm=="hard":
        entry = stream[f"pilot/{tag}-integrated.json"][0][str(n)]
        terms = entry["graphs"]["hard"]["terms"]
    else:
        model = "gaussian" if key=="gaussian" else "live"
        terms = stream[f"transfer/{tag}-{model}.json"][0][str(n)]["terms"]
    return tuple(tuple(t) for t in terms)


def packed(vm,words,k):
    encoded = execute(vm,np.array(words))[:,-1]
    p.check(all(0<=c<1<<k for c in encoded),"output size")
    return (encoded[:,None]>>np.arange(k))&1


def check_reuse(old,new,flip):
    # Evaluate the existing graph and head alone, before reading the
    # next decision, refitting or reconstructing its replacement.
    vm,w,rational = old
    x = packed(vm,[word for word,_ in new],len(w))
    guess = p.rounded(x@np.array(w),flip)
    exact_guess = exact.infer_exact(x.tolist(),rational,flip)
    p.check(guess.tolist()==exact_guess,"old head boundary")
    return int((guess!=[value for word,value in new]).sum())


def size_of_state(arm,history,x,n,y,raw,w,flip):
    if arm in ("hard","fresh","gaussian"):
        return 0
    if arm=="incremental":
        t = history.get("n",0)
        block = x[t:].astype(float)
        a = np.asarray(history.get("a",np.eye(12)))+block.T@block
        b = np.asarray(history.get("b",np.full(12,8/12)))+block.T@y[t:]
        p.check(np.allclose(a,x.T@x+np.eye(12)) and np.allclose(b,x.T@y+8/12),
                "incremental moments")
        history.update(a=a.tolist(),b=b.tolist())
    history.update(n=n,raw=raw,w=w,flip=flip)
    return len(p.encoded(history))


def evaluate(root,arms,stream,early,tag,g,law,truth,flip,rows,caps,counts,stats,blocks):
    p.check(root["paid"]==p.digest(p.encoded(rows)),"tape")
    order = list(ARMS)
    Random(972731+64*g+caps[0]+int(law=="select")).shuffle(order)
    p.check(root["order"]==order and set(root["decisions"])==set(ARMS),"method order")
    p.check(set(root["queries"])=={str(n) for n in caps},"request coverage")
    prefix = str(len(caps))+"-"
    questions,labels = {},{}
    for n in caps:
        questions[n] = p.words(971833+100*g+n,16,8)
        values = [p.physical(truth,w) for w in questions[n]]
        labels[n] = [8-v if flip else v for v in values]
        p.check(root["queries"][str(n)]==labels[n],"test responses")
    compiled = {}
    for arm in arms:
        accum = stats[prefix+arm]
        ledger = root["decisions"][arm]
        p.check(set(ledger)==set(root["queries"]),"decisions")
        elapsed,previous,old = 0.,0,None
        state,failed = {},False
        for n in caps:
            if failed:
                p.check(ledger[str(n)]==dict(missed=True,hits=0),"post-failure")
                accum["missed"] += 1
                continue
            should = False
            if previous and arm in ("memo","guard"):
                errors = check_reuse(old,rows[previous:n],flip)
                blocked = arm=="guard" and not old[0].initial and p.dynamic(rows[:n])
                should = not errors and not blocked
                blocks[arm,law,n].append((errors,len(rows[previous:n]),blocked))
            action = ledger[str(n)]
            p.check(action["reused"] is should,"reuse decision")
            p.check(action["prefix"]==p.digest(p.encoded(rows[:n])),"prefix binding")
            if should:
                p.check(action["search"] is None,"extra search")
            else:
                terms = candidate(stream,early,tag,arm,n)
            if terms not in compiled:
                raw = exact.body(terms)
                vm = Program.load(raw)
                p.check(vm.dump()==raw,"reload")
                compiled[terms] = raw,vm
            raw,vm = compiled[terms]
            p.check(p.digest(raw.encode())==action["digest"] and
                    len(raw.encode())==action["size"],"program")
            if arm=="hard":
                if n>=16:
                    body = stream[f"pilot/{tag}-integrated.json"][0][str(n)]
                    p.check(body["cost"]["hard"]==action["search"],"search receipt")
                p.check(action["search"]["rows"]==n,"solver budget")
            elif not should:
                expected = None if arm in ("raw","incremental") else dict(edits=20)
                p.check(action["search"]==expected,"editor work")
            if previous and arm=="memo":
                counts["unchanged_programs"] += int(old[0].dump()==raw)
            y = p.natural(rows[:n])
            x = packed(vm,[w for w,v in rows[:n]],len(terms))
            w = action["head"]
            fitted = exact.exact_ridge(x.tolist(),y.tolist())
            p.check(np.max(abs(np.array(fitted,float)-w))<1e-9,"cold readout")
            q = packed(vm,questions[n],len(terms))
            predicted = p.rounded(q@w,flip).tolist()
            p.check(predicted==exact.infer_exact(q.tolist(),fitted,flip)==action["guess"],"predictions")
            size = size_of_state(arm,state,x,n,y,raw,w,flip)
            p.check(action["saved"]==size,"serialized state")
            p.check(all(np.isfinite(action[z]) and action[z]>0 for z in ("cpu","wall","peak_kib")),
                    "time and memory")
            elapsed += action["cpu"]
            failed = elapsed>10 or size>2**20 or action["peak_kib"]>2**20
            hits = 0 if failed else int(np.sum(np.array(predicted)==labels[n]))
            p.check(failed==action["missed"] and hits==action["hits"],"deadline grade")
            previous,old = n,(vm,w,fitted)
            counts["requests"] += 1
            counts["predictions"] += len(predicted)
            counts["worst_stream_cpu"] = max(elapsed,counts["worst_stream_cpu"])
            accum["cpu"] += action["cpu"]
            accum["wall"] += action["wall"]
            accum["state"] = max(accum["state"],size)
            accum["peak_kib"] = max(accum["peak_kib"],action["peak_kib"])
            accum["reuses"] += int(should)
            accum["missed"] += int(failed)
            accum[law+str(n)] += hits


def run():
    stream,archive = records(),requests()
    early = json.loads(EARLY.read_bytes())
    counts,stats,blocks = Counter(),defaultdict(Counter),defaultdict(list)
    p.check(archive["lock"]["net"]==stream["live/run.json"][-1]["key"],"training binding")
    expected = {"lock"}
    used = set()
    for tag,g,law,truth,flip,rows in systems(stream):
        for caps in ((32,),(4,8,16,32)):
            label = tag+"-"+str(len(caps))
            expected.add(label)
            evaluate(archive[label],ARMS,stream,early,tag,g,law,truth,flip,rows,caps,counts,stats,blocks)
        for n in (4,8):
            used.add(tag+"-"+str(n))
        for arm in ARMS:
            once,multi = [archive[tag+"-"+width]["decisions"][arm]["32"] for width in ("1","4")]
            for field in ("digest","guess","hits"):
                p.check(once[field]==multi[field],"final outcome drift")
    p.check(set(archive)==expected and set(early)==used,"record coverage")
    p.check((BASE/"service.json").read_bytes()==p.encoded(stats)+b"\n","overall receipt")
    details = {}
    for (arm,law,n),values in blocks.items():
        if arm=="memo":
            guard = blocks["guard",law,n]
            p.check([z[:2] for z in guard]==[z[:2] for z in values],"policy divergence")
            errors = [z[0] for z in values]
            details[law+str(n)] = dict(blocks=len(values),mismatches=sum(errors),min=min(errors),
                            max=max(errors),measurements=sum(v[1] for v in values),clean=errors.count(0))
    costs = {}
    for count in ("1","4"):
        cost = {a:stats[count+"-"+a]["cpu"] for a in ARMS}
        costs[count] = {a:round(100*(1-cost[a]/cost[b]),4)
                        for a,b in (("memo","fresh"),("guard","fresh"),("incremental","raw"))}
    counts["missed"] = sum(v["missed"] for v in stats.values())
    counts["reuses"] = sum(v["reuses"] for v in stats.values())
    counts["largest_saved"] = max(v["state"] for v in stats.values())
    counts["peak_kib"] = max(v["peak_kib"] for v in stats.values())
    return dict(checks=counts,blocks=details,cpu_savings_percent=costs,
                receipt=p.digest(p.encoded(stats)),early=p.digest(EARLY.read_bytes()))


if __name__=="__main__":
    if len(sys.argv)>1:
        print(p.encoded(rebuild(Path(sys.argv[1]))).decode())
    else:
        print(p.encoded(run()).decode())
