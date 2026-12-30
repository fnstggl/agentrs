"""Development screen. Execute from evidence, one writer per group."""
import base64
import json
import lzma
from pathlib import Path
import resource
import sys
from time import process_time,monotonic
from collections import Counter
from lab.graph import check
from work.route import canonical,commit_once
from . import host
from .choose import buy,fit,signature
from .fixture import draw,inputs,stream,grade,KINDS

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
GROUPS=range(8)
BUYERS=('fixed','passive','feedback')


def unit(h,kind,old,target,offset):
    tick,wall=process_time(),monotonic()
    public=inputs(h)
    def ask(w):
        return host.answer(target,offset,w)
    paths={}
    for buyer in BUYERS:
        rows,session=buy(old,public['start'],public['fixed'],public['options'],buyer,ask)
        graphs,a=fit(old,rows,public['design'])
        lock=signature(graphs)
        check(len(rows)==16)
        rows.extend([w,ask(w)] for w in public['late'])
        full,b=fit(old,rows,public['design'])
        check(len(rows)==32 and lock==signature(graphs))
        paths[buyer]=dict(session=session,paid=rows,frozen=graphs,rebuilt=full,lock=lock,
                          solves={'16':a,'32':b})
    goals=stream(h,'goals',128,12)
    check(len(set(map(tuple,goals+public['design'])))==160)
    test=[[x,ask(x)] for x in goals]
    meter=Counter()
    cache={}
    for data in paths.values():
        graphs=dict(start=old,reference=target,**data['frozen'])
        scores={}
        for n in (16,32):
            if n==32:
                graphs.update({a+'32':g for a,g in data['rebuilt'].items()})
            t=process_time()
            rows=data['paid'][:n]
            result={a:grade(g,rows,test,cache,meter) for a,g in graphs.items()}
            meter['cpu']+=process_time()-t
            check(result['reference']['perfect']==128)
            if n==32:
                check(all(result[a]==r for a,r in scores['16'].items()))
            scores[str(n)]=result
        data['scores']=scores
    return dict(group=h,kind=kind,old=old,target=target,offset=offset,inputs=signature(public),
            goals=signature(test),paths=paths,judge=dict(meter),cpu=process_time()-tick,
            wall=monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)


def run(h,archive=False):
    check(h in GROUPS)
    TMP.mkdir(exist_ok=True)
    old,cases=draw(h)
    data=[]
    for k in KINDS:
        target,offset=cases[k]
        path=TMP/f'pilot-{h}-{k}.json'
        if not archive and not path.exists():
            commit_once(path,canonical(unit(h,k,old,target,offset)))
        row=json.loads(path.read_bytes())
        check((row['group'],row['kind'],row['old'],row['target'],row['offset'])==
              (h,k,old,target,offset))
        if k=='play':
            check(row['paths']['fixed']['paid'][:8]==json.loads(data[0])['paths']['fixed']['paid'][:8])
        data.append(canonical(row)+b'\n')
        print(h,k,round(row['cpu'],2),flush=True)
    if archive:
        commit_once(ROOT/f'pilot-{h}.xz.b64',base64.b64encode(lzma.compress(b''.join(data)))+b'\n')


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    for h in GROUPS if save else map(int,sys.argv[1:]):
        run(h,save)
