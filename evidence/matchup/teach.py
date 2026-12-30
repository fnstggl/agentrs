"""Fit an unsigned proposal rule, isolating the value of a related episode."""
import base64
import lzma
import io
import json
import resource
import sys
from time import process_time,monotonic
import torch
from lab.graph import check
from lab.portable import Transport,describe
from work.route import canonical,atomic,commit_once,digest
from .adapt import context,targets
from .archive import ROOT
from .fit import configure,restore,step,fingerprint,SIZES,TMP,tensors
from .experience import HISTORIES,BATCH,FUTURE
from .siblings import batch


def new(h):
    torch.manual_seed(873122+h)
    model=Transport()
    return model,torch.optim.AdamW(model.parameters(),lr=.005)


@torch.no_grad()
def examples(h,i,source):
    data=batch(h,i)
    a,y,b,z,x,q=data
    donor=tensors(*context(a,y))
    terms=describe(donor,source(*donor))
    m,v,_=context(b,z)
    check((m[:,1:]**2==.25).all())
    base,changes,sign=targets(x,q,z[:,0])
    sibling=tensors(v[:,1:],changes,base,sign)
    alternate=tuple(torch.roll(t,1,0) for t in sibling)
    return [(terms,sibling),(terms,alternate)],digest(b''.join(t.tobytes() for t in data))


def save(h,a,b,source,models):
    start,wall=process_time(),monotonic()
    before=[fingerprint(z.state_dict()) for z,_ in models]
    durations=[0.,0.]
    batches=[]
    for i in range(a//BATCH,b//BATCH):
        pairs,sig=examples(h,i,source)
        records=[]
        for k,(model,opt) in enumerate(models):
            t=process_time()
            records.append(step(model,opt,pairs[k]))
            durations[k]+=process_time()-t
        batches.append([sig,records])
    states=[(z.state_dict(),o.state_dict()) for z,o in models]
    buf=io.BytesIO()
    torch.save(states,buf)
    raw=buf.getvalue()
    record=dict(history=h,size=b,previous=a,initial=before,batches=batches,
        source=fingerprint(source.state_dict()),parameters=sum(p.numel() for p in models[0][0].parameters()),
        digests=[fingerprint(w) for w,s in states],checkpoint=digest(raw),bytes=len(raw),
        questions=(b-a)*(24+FUTURE),fitting=durations,cpu=process_time()-start,wall=monotonic()-wall,
        peak=resource.getrusage(0).ru_maxrss)
    return raw,record


def key(h,n):
    return TMP/f'portable-{h}-{n}'


def load(h,n):
    models=[new(h),new(h)]
    if n==0:
        return models
    p=key(h,n)
    raw=p.with_suffix('.pt').read_bytes()
    note=json.loads(p.with_suffix('.json').read_bytes())
    check((note['history'],note['size'],note['checkpoint'])==(h,n,digest(raw)))
    vals=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    for (agent,opt),(w,s),sig in zip(models,vals,note['digests'],strict=True):
        check(fingerprint(w)==sig)
        agent.load_state_dict(w)
        opt.load_state_dict(s)
    return models


def run(h):
    source=restore(h,10000)[0][0][0].eval()
    prior=0
    for n in SIZES:
        models=load(h,prior)
        p=key(h,n)
        if not p.with_suffix('.json').exists():
            raw,record=save(h,prior,n,source,models)
            atomic(p.with_suffix('.pt'),raw)
            commit_once(p.with_suffix('.json'),canonical(record))
        r=json.loads(p.with_suffix('.json').read_bytes())
        check(r['initial']==[fingerprint(q.state_dict()) for q,o in load(h,prior)])
        check(r['source']==fingerprint(source.state_dict()))
        load(h,n)
        print(h,n,round(r['cpu'],2),r['digests'][0][:12],flush=True)
        prior=n
    data=b''.join(key(h,n).with_suffix('.json').read_bytes()+b'\n' for n in SIZES)
    commit_once(ROOT/f'portable-{h}.xz.b64',base64.b64encode(lzma.compress(data))+b'\n')


if __name__=='__main__':
    configure()
    for h in map(int,sys.argv[1:]):
        check(h in HISTORIES)
        run(h)
