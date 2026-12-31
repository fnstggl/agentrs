"""Trace-based service cost. Keep simulation of repeated selection explicit."""
from pathlib import Path
import json
from random import Random
import resource
import sys
import numpy as np
from lab.rollup import build,predict,orientation,check
from work.route import digest,canonical,commit_once
from .source import systems,labels,KINDS
from .trial import now,since,mark
from .writer import answers

LIMIT = 4.
MEM = 2**20


def read(p):
    return json.loads(p.read_bytes())


def request(g,n):
    rng = Random(9745102 + 64*g+n)
    return [[[rng.randint(-3,3) for _ in range(6)] for _ in range(13)] for _ in range(64)]


def run(n,source,mode,tape,query,chosen,bills,state):
    t = now()
    previous = 0
    errors = [0,0]
    selection = (0.,0.)
    if state is not None and mode in ('cache','increment'):
        raw,stale,paid = json.loads(state)
        if mode=='increment':
            previous,errors = stale,paid
            check(previous==16 and n==32)
    else:
        cap = n if mode=='cold' else 16
        if source=='native':
            graph = tape['locks'][str(cap)]['graphs']['search']
            selection = bills[0][f'fit{cap}']
        else:
            graph = chosen[source]
            fields = ['generate','check']
            if source=='hybrid':
                fields.append('native')
            selection = [sum(bills[1][f][i] for f in fields) for i in (0,1)]
        raw = build(graph['tree']).dump()
        check(digest(raw.encode())==graph['sha'])
    p = predict(raw,tape['x'][previous:n])
    _,cost = orientation(p,tape['y'][previous:n])
    errors = [a+b for a,b in zip(errors,cost,strict=True)]
    sign = 1 if errors[0]<=errors[1] else -1
    output = sign*predict(raw,query)
    keep = b''
    if mode=='increment':
        keep = canonical([raw,n,errors])
    if mode=='cache':
        keep = canonical([raw,None,None])
    charge = since(t)
    bill = dict(selection=selection,deploy=charge,read=len(state or b''),write=len(keep),
                program=len(raw),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return output,keep,bill,dict(sha=digest(raw.encode()),sign=sign,errors=errors,from_row=previous)


def trial(root,g,k):
    name = f'{g}-{k}.json'
    tape,cost = read(root/'active'/name)
    locked,alltimes = read(root/'writer'/'active'/name)
    check(locked['prefix']==tape['locks']['16']['prefix'])
    choice,times = locked['arms']['live'],alltimes['live']
    results = {}
    for deadlines in ((16,32),(32,)):
        streams = {}
        for source in ('direct','hybrid','native'):
            for mode in (['rebuild','cache','increment']+(['cold'] if source=='native' else [])):
                state,used,failed = None,0.,False
                steps = []
                for n in deadlines:
                    q = request(g,n)
                    y,state,bill,r = run(n,source,mode,tape,q,choice,(cost,times),state)
                    used += bill['selection'][0]+bill['deploy'][0]
                    failed = failed or used>LIMIT or bill['write']>MEM or bill['peak_kib']>MEM
                    t = now()
                    truth = np.asarray(labels(systems(g)[k],q))
                    grade = mark(y,truth)
                    grade.update(answers=answers(y))
                    r.update(n=n,inputs=digest(canonical(q)),raw=grade,failed=failed,
                             last=0 if failed else grade['last'],hits=0 if failed else grade['hits'],
                             complete=0 if failed else grade['complete'])
                    bill.update(judge=since(t),cumulative=used)
                    steps.append([r,bill])
                streams[source+'/'+mode] = steps
            for i in range(len(deadlines)):
                refs = [streams[source+'/'+mode][i][0] for mode in ('rebuild','cache','increment')]
                for field in ('sha','errors','sign','inputs','raw'):
                    check(refs[0][field]==refs[1][field]==refs[2][field])
        results[str(deadlines[0])] = streams
    return results


def totals(rows):
    out = {}
    for name in ('16','32'):
        for key in rows[0][name]:
            streams = [r[name][key] for r in rows]
            results = []
            for stage in zip(*streams,strict=True):
                r,b = zip(*stage,strict=True)
                s = {q:sum(v[q] for v in r) for q in ('last','hits','complete','failed')}
                s.update(n=r[0]['n'],max_memory_kib=max(v['peak_kib'] for v in b),
                         largest=max(v['write'] for v in b),
                         cpu=round(sum(v['cumulative'] for v in b),6),
                         current_deploy_cpu=round(sum(v['deploy'][0] for v in b),6))
                results.append(s)
            out[name+'/'+key] = results
    return out


def main(root,dest):
    rows = [trial(root,g,k) for g in range(16) for k in KINDS]
    info = dict(rows=rows,totals=totals(rows))
    commit_once(dest,canonical(info))
    print(digest(canonical(info)))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
