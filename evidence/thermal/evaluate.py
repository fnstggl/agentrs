"""Held paired credit, execution of paid candidates and deployment on new commands."""
import base64
from collections import Counter
import json
import lzma
from time import process_time,monotonic
import resource
import sys
import numpy as np
import torch
from lab.graph import Program,check
from lab.pair_credit import pack
from work.route import canonical,digest,commit_once
from . import host,practice,fit,pair,statistical,thermal_inverse
from .compile import build,encode
from .local import sha
from .sim import Trial,BASE,proposals
from .judge import grade

COUNT=48
ROOT=practice.ROOT
TMP=practice.TMP


def total():
    kids=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+kids.ru_utime+kids.ru_stime


def models(h):
    result=dict(raw=fit.new(h).eval())
    for n in fit.SIZES:
        for blind in (False,True):
            name=('rotated' if blind else 'live')+str(n)
            result[name]=fit.read(h,n,blind)[0]
    return result


@torch.inference_mode()
def ranks(slate,networks,seed):
    ctx=pack([slate.context])
    scores={}
    for name,net in networks.items():
        a,i,g=net(*ctx)
        scores[name]=g[0].numpy().copy()
        if name=='live1000':
            scores['additive']=net(*ctx,interaction=False)[-1][0].numpy().copy()
    rng=np.random.default_rng(seed)
    scores['random']=rng.random(len(pair.EDGES))
    # The dot product features specify the exact quadratic gain of the
    # linear superposition for two changes. Remove the cross term to rank
    # by separate single-edit gains.
    side=slate.context[-1]
    scores['linear']=side[:,-2].copy()
    scores['independent']=scores['linear']+2*side[:,-3]
    check(all(x.shape==(448,) and np.isfinite(x).all() for x in scores.values()))
    return scores


def choose(slate,trial,scores):
    # Rank-one decisions and hashes are recorded before invoking a pair.
    order={name:np.argsort(-values,kind='stable')[:8] for name,values in scores.items()}
    seals={name:dict(indices=top.tolist(),scores=digest(scores[name].astype('<f8').tobytes()))
           for name,top in order.items()}
    base=float(trial.score([slate.graph])[0])
    each={}
    for name,top in order.items():
        losses=trial.score(slate.emit(top))
        best=int(losses.argmin())
        pick=int(top[best]) if losses[best]<base else -1
        each[name]=dict(rank=seals[name],losses=losses.tolist(),first=int(top[0]),search=pick)
    full=trial.score(slate.emit(np.arange(len(pair.EDGES))))
    for name,top in order.items():
        check(np.array_equal(full[top],np.asarray(each[name]['losses'])))
    j=int(full.argmin())
    each['all']=dict(first=j,search=j if full[j]<base else -1,minimum=float(full[j]),
                     loss=digest(full.astype('<f8').tobytes()))
    return each,base


def deploy_inputs(slate,decisions,w):
    graphs={-1:slate.graph.tolist()}
    for d in decisions.values():
        for key in ('first','search'):
            j=d[key]
            if j not in graphs:
                graphs[j]=slate.emit([j])[0].tolist()
    return {str(j):z for j,z in graphs.items()}


def evaluate(h,i,networks):
    tic,t=total(),monotonic()
    key,w,b,noisy,z=practice.draw(h,i,True)
    ask=host.instrument(z,w,b,host.noise(key,noisy,24))
    offered=host.stream(key,'calibration',24)
    rows=[[x,ask(x)] for x in offered[:8]]
    g,history=practice.start(rows,w,noisy,i%3)
    slate=pair.propose(rows,w,noisy,g)
    inference=process_time()
    predictions=ranks(slate,networks,713441+h*COUNT+i)
    infer_cpu=process_time()-inference
    trial=Trial(rows,w,noisy)
    choices,base=choose(slate,trial,predictions)
    graphs=deploy_inputs(slate,choices,w)
    expensive={}
    for name,fn in [('tempered',lambda:statistical.solve(rows,w,noisy)),
                    ('join',lambda:thermal_inverse.solve(rows,w))]:
        if name=='join' and noisy:
            continue
        tick=total()
        graph,info=fn()
        graphs[name]=graph
        expensive[name]=dict(info,cpu=total()-tick)
    raw={k:build(v,w).dump() for k,v in graphs.items()}
    lock=sha([choices,{n:digest(s.encode()) for n,s in raw.items()}])
    # First release the 16 future measurements after all selections.
    more=[[x,ask(x)] for x in offered[8:]]
    (a,interaction,gain),cost=pair.resolve(slate,more,w,noisy)
    check(sha([choices,{n:digest(s.encode()) for n,s in raw.items()}])==lock)
    words=host.stream(key,'terminal',32,16)
    goals=[[[encode(x) for x in u],[b+v for v in host.clean(z,w,u)]] for u in words]
    cache={}
    tick=process_time()
    grades={k:grade(s,rows,goals,cache) for k,s in raw.items()}
    check(all(grades[k]['hash']==digest(v.encode()) for k,v in raw.items()))
    audit=dict(cpu=process_time()-tick,programs=len(cache),steps=len(cache)*512)
    errors={k:float(np.mean((v-gain)**2)) for k,v in predictions.items() if k not in ('random',)}
    return dict(h=h,i=i,key=key,w=w,noisy=noisy,b=b,z=z,paid=rows,more=more,
        goals=sha(goals),first=history,proposal=slate.spent,branches=cost,source=slate.graph.tolist(),
        tokens=slate.tokens.tolist(),inference_cpu=infer_cpu,work=dict(trial.meter),competitors=expensive,
        choices=choices,lock=lock,loss=base,graphs=graphs,grades=grades,audit=audit,
        singles=a.tolist(),effects=interaction.tolist(),gain=gain.tolist(),errors=errors,
        cpu=total()-tic,elapsed=monotonic()-t,peak=resource.getrusage(0).ru_maxrss)


def run(h,save=False):
    check(h in practice.HISTORIES)
    fit.configure()
    nets=models(h)
    records=[fit.read(h,n,f)[1] for n in fit.SIZES for f in (False,True)]
    summary=dict(h=h,model={k:fit.fingerprint(z.state_dict()) for k,z in nets.items()},fits=records)
    data=[canonical(summary)+b'\n']
    for i in range(COUNT):
        p=TMP/f'eval-{h}-{i}.json'
        if not save and not p.exists():
            commit_once(p,canonical(evaluate(h,i,nets)))
        r=json.loads(p.read_bytes())
        check((r['h'],r['i'],r['key'])==(h,i,practice.draw(h,i,True)[0]))
        data.append(canonical(r)+b'\n')
        if (i+1)%4==0:
            print(h,i+1,flush=True)
    if save:
        commit_once(ROOT/f'progress-{h}.xz.b64',base64.b64encode(lzma.compress(b''.join(data)))+b'\n')


if __name__=='__main__':
    if sys.argv[1]=='archive':
        for h in practice.HISTORIES:
            run(h,True)
    else:
        run(int(sys.argv[1]))
