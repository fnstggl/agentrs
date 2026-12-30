"""Development worksheet audit without production host, buyer, inverse or trial imports."""
from collections import Counter
from hashlib import sha256
from itertools import permutations,product
from pathlib import Path
from random import Random
import sys
import json
import numpy as np

from lab.graph import Program
from lab.integer_batch import run as d01
if __package__:
    from .frontier_check import PAIRS,answer,enumerate_named
    from .frontier import solve
else:
    from frontier_check import PAIRS,answer,enumerate_named
    from frontier import solve


def verify(ok,message):
    if not ok:
        raise ValueError(message)


def raw(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def sha(v):
    return sha256(v).hexdigest()


def read(path):
    text = path.read_bytes()
    data = json.loads(text)
    verify(raw(data)==text,"noncanonical receipt")
    return data


def encode(spec):
    """Regenerate wire indices and serialized D01 instructions independently."""
    law,pairs,leaves = spec
    ops,index = [],{}
    def add(*node):
        if node not in index:
            index[node] = len(ops)
            ops.append(node)
        return index[node]
    def equals(v,i):
        return add("compare",v,add("constant",i))
    clock = add("read",0)
    add("write",0,add("gather",clock,(1,2,3,4,5,6,7,0)))
    finish = equals(clock,7)
    token = add("input")
    current = []
    for j in range(7):
        signal = add("select",equals(clock,j),token,add("read",j+1))
        add("write",j+1,signal)
        current.append(add("read",j+1))
    current.append(token)
    reference = current.copy()
    cells = 8
    if law=="history":
        for j in sorted({v for _,v in pairs}):
            past = add("read",cells)
            reference[j] = past
            new = add("select",equals(current[j],0),past,current[j])
            add("write",cells,add("select",finish,new,past))
            cells += 1
    def tree(i):
        if i>=len(pairs):
            return current[leaves[i-len(pairs)]]
        u,v = pairs[i]
        number = add("combine",current[u],add("affine",reference[v],-1,3))
        below = equals(add("gather",number,(1,1,1,0,0,0,0)),1)
        return add("select",below,tree(2*i+1),tree(2*i+2))
    out = tree(0)
    return raw(dict(initial=[0]*cells,nodes=ops,out=out))


def points(sheets):
    for sheet in sheets:
        last = [0]*8
        for x in sheet:
            yield x,last
            last = [v or w for v,w in zip(x,last,strict=True)]


def greedy(rows,law):
    # Branch row membership and best copying columns as bit sets.
    copies = [sum((x[j]==y)<<i for i,(x,h,y) in enumerate(rows)) for j in range(8)]
    split = [sum((x[a]<(h[b] if law=="history" else x[b]))<<i
                 for i,(x,h,y) in enumerate(rows)) for a,b in PAIRS]
    left = set(range(56))
    pairs = []
    todo = [(1<<len(rows))-1]
    def best(s):
        return max((m&s).bit_count() for m in copies)
    for i in range(7):
        s = todo[i]
        j = min(left,key=lambda a:(-best(s&split[a])-best(s&~split[a]),a))
        pairs.append(PAIRS[j])
        left.remove(j)
        todo += [s&split[j],s&~split[j]]
    scores = np.asarray([[(m&s).bit_count() for m in copies] for s in todo[7:]])
    scores = scores[np.arange(8),ASSIGNMENTS].sum(axis=1)
    winner = int(scores.argmax())
    return int(scores[winner]),(law,pairs,ASSIGNMENTS[winner].tolist())


ASSIGNMENTS = np.array(list(permutations(range(8))),dtype=np.int16)


def proposals(rows,record,proxy,cost):
    counts = [sum(x[j]==v for x,h,v in rows) for j in range(8)]
    verify(counts==record["sources"] and max(counts)<len(rows),"simple alternative")
    baseline = ("simple",[],[counts.index(max(counts))])
    variants = [(max(counts),baseline)]+[greedy(rows,l) for l in ("current","history")]
    verify(raw(variants)==raw(record["greedy"]),"greedy matching")
    witness = []
    for law in ("current","history"):
        hits,work = enumerate_named(rows,law)
        witness.extend(hits)
        cost["partitions"] += work
        value = record["solver"]["laws"][law]
        verify(value["complete"] and value["count"]==len(hits),"incomplete support")
    bank = record["bank"]
    verify(len(bank)==record["solver"]["count"] and not record["solver"]["truncated"]
           and sorted(map(raw,bank))==sorted(map(raw,witness)),"all named alternatives")
    utilities = []
    replies = [[answer(*test,x,h) for x,h in proxy] for test in bank]
    for result in replies:
        utilities.append(sum(a==b for other in replies for a,b in zip(result,other,strict=True)))
    verify(record["utility"]==utilities and record["selected"]==utilities.index(max(utilities))
           and not record["fallback"],"ranking")
    return dict(start=("simple",[],[0]),simple=baseline,
                greedy=max(variants,key=lambda z:z[0])[1],first=bank[0],pooled=bank[record["selected"]])


def books(seed):
    r = Random(seed)
    return [[[r.randrange(4) for _ in range(8)] for _ in range(24)] for _ in range(32)]


def run(root):
    markers = [read(root/stage/"active.key") for stage in ("fit","judge")]
    verify(markers[0]==markers[1],"stage provenance")
    for filename,stamp in markers[0].items():
        verify(sha(Path(filename).read_bytes())==stamp,"code changed")
    proxy = list(points(books(1552901)))
    cost,aliases,scores = Counter(),{},{}
    for law in ("current","history"):
        summary = Counter()
        for g in range(16):
            path = str(g)+"-"+law+"-active.json"
            case,bill = read(root/"fit"/path)
            observed,charge = read(root/"judge"/path)
            tape = case["tape"]
            verify(len(tape)==len(case["log"])==32 and
                   all(len(q)==len(y)==8 and all(len(x)==8 and all(type(v) is int and
                   0<=v<=3 for v in x) for x in q) for q,y in tape),"sheet count")
            r = Random(1512901+g)
            truth = (law,r.sample(PAIRS,7),r.sample(range(8),8))
            flip = r.randrange(2)
            def code(v):
                return 3-v if flip else v
            verify(tape[:2]==[[[[v]*8]*8,[code(v)]*8] for v in (0,3)],"opening")
            measured = [(x,h,code(y)) for q,answers in tape
                        for (x,h),y in zip(points([q]),answers,strict=True)]
            verify(all(answer(*truth,x,h)==y for x,h,y in measured),"paid readings")
            queries = books(1542901+g)
            targets = np.array([code(answer(*truth,x,h)) for x,h in points(queries)]).reshape(32,24)
            verify(sha(raw(targets.tolist()))==observed["targets"],"targets")
            ys = np.asarray([v for q in tape for v in q[1]])
            scored,cache = {},{}
            for n in (16,32):
                item = case["locks"][str(n)]
                verify(item["prefix"]==sha(raw(tape[:n])),"prefix")
                choices = proposals(measured[:8*n],item,proxy,cost)
                cost["locks"] += 1
                bank = item["bank"]
                bound = solve([truth,*bank])
                verify(bound["complete"] and bound["distinct"]==1 and bound["best"]==1.,"alias")
                cost["named"] += len(bank)
                if len(bank)>1:
                    verify(law=="current","unexpected alias")
                    differences = sum(len({answer(*model,x,None) for model in [truth,*bank]})!=1
                                      for x in product(range(4),repeat=8))
                    verify(differences==0,"full current cube")
                    aliases[f"{g}-{n}"] = len(bank)
                verify(set(choices)==set(item["graphs"]),"graph coverage")
                for arm,spec in choices.items():
                    body = encode(spec)
                    stamp = sha(body)
                    verify(raw(item["graphs"][arm])==raw(dict(spec=spec,digest=stamp,size=len(body))),
                           "program mismatch")
                    if stamp not in cache:
                        vm = Program.load(body.decode())
                        goal = code(d01(vm,np.asarray(queries).reshape(32,-1))[:,7::8])
                        seen = code(d01(vm,np.asarray([q for q,_ in tape]).reshape(32,-1))[:,7::8])
                        direct = [code(answer(*spec,x,h)) for x,h in points(queries)]
                        paid = [code(answer(*spec,x,h)) for x,h,_ in measured]
                        verify(goal.ravel().tolist()==direct and seen.ravel().tolist()==paid,"execution")
                        cache[stamp] = goal,seen
                    goal,seen = cache[stamp]
                    for m in (16,32) if n==16 else (32,):
                        tag = f"{arm}-{n}-{m}"
                        scored[tag] = dict(body=stamp,flip=flip,hits=int((goal==targets).sum()),
                                           sheets=int((goal==targets).all(axis=1).sum()),
                                           measured=int((seen.ravel()[:8*m]==ys[:8*m]).sum()),
                                           outputs="".join(str(v) for v in goal.ravel()))
                        summary[tag] += scored[tag]["hits"]
            verify(scored==observed["scores"] and len(cache)==observed["executions"],"grades")
            cost.update(executions=len(cache),grades=len(scored),sheets=len(tape))
        scores[law] = dict(summary)
    return dict(counts=dict(cost),aliases=aliases,hits=scores)


if __name__=="__main__":
    print(raw(run(Path(sys.argv[1]))).decode())
