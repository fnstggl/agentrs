"""Independent case checkpoints and header-only progress, no interim selection."""
import base64
import json
import lzma
from pathlib import Path
import resource
import subprocess
import sys
from time import process_time,monotonic
import numpy as np
from work.route import commit_once,canonical,digest
from lab.graph import check
from . import host,statistical,thermal_inverse
from .compile import build,encode
from .local import BUYERS,buy,sha,local,opportunity
from .sim import Trial,forecast

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
GROUPS=range(8)


def cpu():
    u=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+u.ru_utime+u.ru_stime


def solve(rows,w,noisy):
    graphs,stats=local(rows,w,noisy)
    if not noisy:
        tick=cpu()
        graphs['join'],j=thermal_inverse.solve(rows,w)
        stats['join']=dict(j,cpu=cpu()-tick)
    tick=cpu()
    graphs['tempered'],s=statistical.solve(rows,w,noisy)
    stats['tempered']=dict(s,cpu=cpu()-tick)
    trial=Trial(rows,w,noisy)
    scores=trial.score(list(graphs.values()))
    stats['loss']=dict(zip(graphs,scores.tolist()))
    stats['audit_frames']=trial.meter['frames']
    check((stats['loss']['tempered']<1e6)==bool(s['support']))
    if not noisy and j['count']:
        check(stats['loss']['join']==0)
    return graphs,stats


def judge(weights,g,b,paths,tests):
    goals=[[[encode(u) for u in x],[b+y for y in host.clean(g,weights,x)]] for x in tests]
    stats={}
    for n in (16,32):
        raw=[]
        known={}
        cases={}
        for buyer,d in paths.items():
            graphs=dict(reference=g,**d['frozen'])
            if n==32:
                graphs.update({k+'32':v for k,v in d['rebuilt'].items() if k!='start'})
            axes={}
            for name,z in graphs.items():
                code=sha(z)
                if code not in known:
                    known[code]=len(raw)
                    raw.append(build(z,weights).dump())
                axes[name]=known[code]
            cases[buyer]=[d['paid'][:n],axes]
        t=cpu()
        result=subprocess.run([sys.executable,'-m','thermal.judge'],input=canonical([raw,cases,goals]),
                              stdout=subprocess.PIPE,check=True)
        scores,record=json.loads(result.stdout)
        stats[str(n)]=dict(record,all_cpu=cpu()-t)
        for buyer,s in scores.items():
            check(s['reference']['perfect']==128)
            check(all(s[k]['hash']==digest(raw[i].encode()) for k,i in cases[buyer][1].items()))
            if n==32:
                check(all(s[k]==v for k,v in paths[buyer]['scores']['16'].items()))
            paths[buyer]['scores'][str(n)]=s
    return sha(goals),stats


def unit(h,k,noisy,w,g,b):
    tick,t=cpu(),monotonic()
    public=host.public(h)
    start,fixed,menu,late=public
    eps=host.noise(h,noisy)
    paths={}
    for buyer in BUYERS:
        ask=host.instrument(g,w,b,eps)
        rows,session=buy(w,noisy,start,fixed,menu,buyer,ask)
        graphs,a=solve(rows,w,noisy)
        lock=sha(graphs)
        exports={name:digest(build(z,w).dump().encode()) for name,z in graphs.items()}
        check(len(rows)==16)
        rows.extend([x,ask(x)] for x in late)
        full,c=solve(rows,w,noisy)
        check(len(rows)==32 and sha(graphs)==lock)
        t0=process_time()
        diagnostic=opportunity(Trial(rows[16:],w,noisy),graphs['greedy'],a['pair'])
        diagnostic['cpu']=process_time()-t0
        paths[buyer]=dict(paid=rows,session=session,frozen=graphs,rebuilt=full,lock=lock,
                exports=exports,solves={'16':a,'32':c},opportunity=diagnostic,scores={})
    goals,stats=judge(w,g,b,paths,host.stream(h,'goals',128,16))
    for p in paths.values():
        check(all(p['scores']['16'][k]['hash']==v for k,v in p['exports'].items()))
    return dict(group=h,kind=k,noisy=noisy,weights=w,graph=g,offset=b,
                public=sha(public),error=sha(eps),goals=goals,judge=stats,paths=paths,
                cpu=cpu()-tick,wall=monotonic()-t,peak=resource.getrusage(0).ru_maxrss,
                child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def run(h,archive=False):
    check(h in GROUPS)
    TMP.mkdir(exist_ok=True)
    w,cases=host.draw(h)
    data=[]
    for noisy in (False,True):
        for k in host.KINDS:
            g,b=cases[k]
            p=TMP/f'pilot-{h}-{int(noisy)}-{k}.json'
            if not archive and not p.exists():
                commit_once(p,canonical(unit(h,k,noisy,w,g,b)))
            row=json.loads(p.read_bytes())
            check((row['group'],row['kind'],row['noisy'],row['weights'],row['graph'],row['offset'])==
                  (h,k,noisy,w,g,b))
            if k=='lag':
                check(row['paths']['passive']['paid'][0]==json.loads(data[-1])['paths']['passive']['paid'][0])
            data.append(canonical(row)+b'\n')
            print(h,k,noisy,round(row['cpu'],2),flush=True)
    if archive:
        commit_once(ROOT/f'pilot-{h}.xz.b64',base64.b64encode(lzma.compress(b''.join(data)))+b'\n')


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    for h in GROUPS if save else map(int,sys.argv[1:]):
        run(h,save)
