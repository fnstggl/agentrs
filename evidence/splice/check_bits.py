"""Sparse terminal-bit development controls and conditional diagnostics."""
import json
from itertools import product
from pathlib import Path
from time import process_time
import sys
from work.route import canonical,digest,commit_once
from lab.graph import check
from . import edsm,cold_latent
from .obscured import draw,artifact,refit,A,LAWS,Host

ROOT=Path(__file__).parent


def success(pred,truth):
    return sum(x==y for x,y in zip(pred,truth,strict=True))


def deployed(t,rows,goals,truth):
    if not t:
        return dict(raw=None,hits=0)
    raw=artifact(t)
    prefix=refit(raw,rows,[w for w,y in rows])
    return dict(raw=digest(raw.encode()),hits=success(refit(raw,rows,goals),truth),
                fit=success(prefix,[y for w,y in rows]))


def control():
    # A no-change prior over a constant reading needs no further measurement.
    # Separately compare a one-letter control leading to a two-letter question.
    # The joint pattern uses a hidden fair nuisance bit, and a separate fair goal.
    cases=[]
    for n,g in product(range(2),repeat=2):
        # 0 reaches a state with reading n. 1 reads n xor g. 2 reads g.
        h=Host((1,2,3)*4,(0,n,n^g,g))
        cases.append([h.ask([0]),h.ask([1]),h.ask([2])])
    def best(k):
        groups={}
        for row in cases:
            groups.setdefault(tuple(row[:k]),[0,0])[row[-1]]+=1
        return sum(map(max,groups.values()))
    check([best(k) for k in range(3)]==[2,2,4])
    check(all(sum(r[j] for r in cases if r[-1]==v)==1 for j,v in product(range(2),repeat=2)))
    return dict(constant=deployed([0]*A,[((0,),1)],[(2,1,2)],[1]),pairs=cases,
                optimum=[best(k) for k in range(3)])


def case(law,index):
    h,rows,goals=draw('check',law,index)
    truth=[h.ask(w) for w in goals]
    data=[]
    frozen={}
    for n in (16,32):
        r=rows[:n]
        variants=[r,list(reversed(r))]
        entry={}
        for target,mode in [('merge',None),('three',3),('four',4)]:
            t=process_time()
            if mode:
                info=cold_latent.solve(mode,A,r,goals)
                table=info['witness'][0] if info['witness'] else None
                forecast=info.pop('forecasts')
                if info['count']:
                    # Class conditional only for the matching iid shape.
                    info.update(hits=success([int(b>a) for a,b in forecast],truth),
                                maximum=sum(max(a,b) for a,b in forecast),
                                low=sum(min(a,b) for a,b in forecast),
                                sha=digest(canonical(forecast)))
                if law==f'iid{mode}' and info['complete']:
                    check(info['count'] and all(pair[v]>0 for pair,v in zip(forecast,truth,strict=True)))
            else:
                info=edsm.fit(A,r)
                table=info['table']
            elapsed=process_time()-t
            if n==16:
                frozen[target]=table
            start=process_time()
            new=deployed(table,r,goals,truth)
            locked=deployed(frozen[target],r,goals,truth) if n==32 else new
            if table:
                check(new['fit']==n)
            cost=process_time()-start
            # Independent reordering test. Inputs, decoder convention and evidence identical.
            t=process_time()
            inv=(cold_latent.solve(mode,A,variants[1],goals) if mode else edsm.fit(A,variants[1]))
            if mode:
                check(inv.pop('forecasts')==forecast)
            check(all(info[k]==inv[k] for k in inv))
            entry[target]=dict(result=info,rebuild=new,locked=locked,
                                cpu=elapsed,deploy=cost,reverse=process_time()-t)
        data.append(entry)
    return dict(law=law,index=index,data=data)


def without_time(rows):
    for row in rows:
        for block in row['data']:
            for rec in block.values():
                for k in ('cpu','reverse','deploy'):
                    rec.pop(k)
    return rows


if __name__=='__main__':
    cold_latent.prepare()
    repeat=sys.argv[1:]==['repeat']
    check(repeat or not sys.argv[1:])
    results=[]
    for law in LAWS:
        for index in range(12):
            path=ROOT/'.cache'/f'base-{law}-{index}.json'
            if not repeat:
                path.parent.mkdir(exist_ok=True)
                if not path.exists():
                    commit_once(path,canonical(case(law,index)))
                item=json.loads(path.read_bytes())
                check((item['law'],item['index'])==(law,index))
            else:
                item=case(law,index)
            results.append(item)
        sample=results[-12:]
        print(law,flush=True)
        for arm in ('merge','three','four'):
            m=[r['data'][0][arm] for r in sample]
            k=[r['data'][1][arm] for r in sample]
            print(arm,*[sum(x[t]['hits'] for x in y) for t,y in
                       [('locked',m),('locked',k),('rebuild',k)]],
                  'forecast',*[sum(x['result'].get('hits',0) for x in z) for z in (m,k)],
                  'capped',sum(x['result'].get('complete') is False for x in m+k),
                  'cpu',round(sum(x['cpu'] for x in m+k),3),flush=True)
    path=ROOT/'base.json'
    if repeat:
        saved=json.loads(path.read_bytes())
        check(saved['controls']==control() and without_time(results)==without_time(saved['cases']))
    else:
        commit_once(path,canonical(dict(controls=control(),cases=results)))
