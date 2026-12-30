"""Registered ordinal pilot, one complete case per resumable checkpoint."""
import base64
import json
import lzma
from pathlib import Path
import resource
import subprocess
import sys
from time import process_time,monotonic
from work.route import commit_once,canonical,digest
from lab.graph import check
from . import host
from .compile import build,encode
from .question import BUYERS,buy,sha,solve

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
GROUPS=range(8)


def cpu():
    u=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+u.ru_utime+u.ru_stime


def judge(g,read,paths,tests):
    goals=[[encode(a,b),read(a,b)] for a,b in tests]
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
                code=build(z).dump()
                if code not in known:
                    known[code]=len(raw)
                    raw.append(code)
                axes[name]=known[code]
            cases[buyer]=[d['paid'][:n],axes]
        t=cpu()
        result=subprocess.run([sys.executable,'-m','matchup.judge'],input=canonical([raw,cases,goals]),
                              stdout=subprocess.PIPE,check=True)
        scores,record=json.loads(result.stdout)
        stats[str(n)]=dict(record,all_cpu=cpu()-t)
        for buyer,s in scores.items():
            check(s['reference']['iid']==s['reference']['equal']==512)
            check(all(s[k]['hash']==digest(raw[i].encode()) for k,i in cases[buyer][1].items()))
            if n==32:
                check(all(s[k]==v for k,v in paths[buyer]['scores']['16'].items()))
            paths[buyer]['scores'][str(n)]=s
    return sha(goals),stats


def unit(h,k):
    tick,t=cpu(),monotonic()
    g,flip=host.draw(h)[k]
    def read(a,b):
        return host.answer(g,flip,a,b)
    public=host.public(h)
    opening,fixed,options,late=public
    design=host.stream(h,'design',128,10)
    paths={}
    for buyer in BUYERS:
        rows,session=buy(opening,fixed,options,design,buyer,read)
        short,a=solve(rows)
        lock=sha(short)
        exports={name:digest(build(z).dump().encode()) for name,z in short.items()}
        check(len(rows)==16)
        rows.extend([x,y,read(x,y)] for x,y in late)
        full,c=solve(rows)
        check(len(rows)==32 and sha(short)==lock)
        paths[buyer]=dict(paid=rows,session=session,frozen=short,rebuilt=full,lock=lock,
                          exports=exports,solves={'16':a,'32':c},scores={})
    tests=host.stream(h,'goals',512,10)+host.stream(h,'balanced-goals',512,10,True)
    check(len({sha(q) for q in design+tests})==1152)
    goals,stats=judge(g,read,paths,tests)
    for p in paths.values():
        check(all(p['scores']['16'][k]['hash']==v for k,v in p['exports'].items()))
    return dict(group=h,kind=k,graph=g,flip=flip,public=sha(public),design=sha(design),
                goals=goals,judge=stats,paths=paths,cpu=cpu()-tick,wall=monotonic()-t,
                peak=resource.getrusage(0).ru_maxrss,child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def run(h,archive=False):
    check(h in GROUPS)
    TMP.mkdir(exist_ok=True)
    data=[]
    for k,(g,f) in host.draw(h).items():
        p=TMP/f'pilot-{h}-{k}.json'
        if not archive and not p.exists():
            commit_once(p,canonical(unit(h,k)))
        row=json.loads(p.read_bytes())
        check((row['group'],row['kind'],row['graph'],row['flip'])==(h,k,g,f))
        for buyer,path in row['paths'].items():
            check(sha(path['frozen'])==path['lock'])
            check(len(path['paid'])==32 and len(path['session']['log'])==8)
        data.append(canonical(row)+b'\n')
        print(h,k,round(row['cpu'],2),flush=True)
    if archive:
        commit_once(ROOT/f'pilot-{h}.xz.b64',base64.b64encode(lzma.compress(b''.join(data)))+b'\n')


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    for h in GROUPS if save else map(int,sys.argv[1:]):
        run(h,save)
