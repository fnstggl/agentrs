"""One process per distinct grading horizon and one atomic checkpoint per case."""
import base64
import json
import lzma
from pathlib import Path
import resource
import subprocess
import sys
from time import process_time,monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import host
from .choose import BUYERS,buy,solve,sha
from .compile import build,encode

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
GROUPS=range(8)


def kids():
    return resource.getrusage(resource.RUSAGE_CHILDREN)


def cpu():
    return process_time()+kids().ru_stime+kids().ru_utime


def unit(block,kind,g,offset):
    tick,t=cpu(),monotonic()
    start,fixed,menu,late=host.stimuli(block)
    design=host.stream(block,'design',64,12)
    def ask(w):
        return host.response(g,offset,w)
    paths={}
    for b in BUYERS:
        rows,session=buy(start,fixed,menu,b,ask)
        short,m=solve(rows,design)
        lock=sha(short)
        check(len(rows)==16)
        rows.extend([x,ask(x)] for x in late)
        full,n=solve(rows,design)
        check(len(rows)==32 and lock==sha(short))
        paths[b]=dict(session=session,paid=rows,frozen=short,rebuilt=full,
                      lock=lock,solves={'16':m,'32':n},scores={})
    # Only the scoring process receives the unseen motions.
    words=host.stream(block,'goals',128,12)
    check(len(set(map(canonical,words+design)))==192)
    goals=[[[encode(x) for x in w],ask(w)] for w in words]
    judge={}
    for k in (16,32):
        pool={}
        raw=[]
        batch={}
        for b,v in paths.items():
            graphs=dict(start=[],reference=g,**v['frozen'])
            if k==32:
                graphs.update({a+'32':p for a,p in v['rebuilt'].items()})
            mapping={}
            for a,p in graphs.items():
                key=sha(p)
                if key not in pool:
                    pool[key]=len(raw)
                    raw.append(build(p).dump())
                mapping[a]=pool[key]
            batch[b]=[v['paid'][:k],mapping]
        w=monotonic()
        tick2=cpu()
        result=subprocess.run([sys.executable,'-m','cascade.judge'],input=canonical([raw,batch,goals]),
                                stdout=subprocess.PIPE,check=True)
        out,stats=json.loads(result.stdout)
        judge[str(k)]=dict(stats,child=cpu()-tick2,elapsed=monotonic()-w)
        for b,v in paths.items():
            scores=out[b]
            check(scores['reference']['perfect']==128)
            check(all(scores[a]['hash']==digest(raw[j].encode()) for a,j in batch[b][1].items()))
            if k==32:
                check(all(scores[a]==z for a,z in v['scores']['16'].items()))
            v['scores'][str(k)]=scores
    return dict(group=block,kind=kind,host=g,head=offset,design=sha(design),source=sha(host.stimuli(block)),
                goals=sha(goals),paths=paths,judge=judge,cpu=cpu()-tick,wall=monotonic()-t,
                peak=resource.getrusage(0).ru_maxrss,child=kids().ru_maxrss)


def run(h,archive=False):
    check(h in GROUPS)
    data=[]
    cases=host.draw(h)
    TMP.mkdir(exist_ok=True)
    for k in host.KINDS:
        g,offset=cases[k]
        p=TMP/f'pilot-{h}-{k}.json'
        if not archive and not p.exists():
            commit_once(p,canonical(unit(h,k,g,offset)))
        row=json.loads(p.read_bytes())
        check((row['group'],row['kind'],row['host'],row['head'])==(h,k,g,offset))
        if k=='smooth':
            check(row['paths']['fixed']['paid'][0]==json.loads(data[0])['paths']['fixed']['paid'][0])
        data.append(canonical(row)+b'\n')
        print(h,k,round(row['cpu'],2),flush=True)
    if archive:
        commit_once(ROOT/f'pilot-{h}.xz.b64',base64.b64encode(lzma.compress(b''.join(data)))+b'\n')


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    for h in GROUPS if save else map(int,sys.argv[1:]):
        run(h,save)
