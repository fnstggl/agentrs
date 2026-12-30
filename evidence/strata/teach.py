"""Paired experience updates for a compiler of predictive event registers."""
import io
import json
import resource
import sys
from time import process_time,monotonic
import torch
from lab.event_split import EventSplit
from lab.graph import check
from work.route import atomic,commit_once,canonical,digest
from thermal.fit import configure,fingerprint
from .practice import BATCH,batch
from .acquire import TMP,GROUPS

ARM=('learned','scramble')
STEPS=(32,160,500)


def init(h):
    torch.manual_seed(2371353+h)
    net=EventSplit()
    return net,torch.optim.AdamW(net.parameters(),lr=.006)


def path(h,n):
    return TMP/f'compiler-{h}-{n}'


def restore(h,n):
    models=[init(h) for arm in ARM]
    if n==0:
        return models,dict(digests=[fingerprint(m.state_dict()) for m,opt in models])
    p=path(h,n)
    record=json.loads(p.with_suffix('.json').read_bytes())
    raw=p.with_suffix('.pt').read_bytes()
    check((record['h'],record['stop'],record['state'])==(h,n,digest(raw)))
    data=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    for (m,opt),(w,s),sig in zip(models,data,record['digests'],strict=True):
        check(fingerprint(w)==sig)
        m.load_state_dict(w)
        opt.load_state_dict(s)
    return models,record


def save(models):
    buf=io.BytesIO()
    torch.save([(m.state_dict(),o.state_dict()) for m,o in models],buf)
    return buf.getvalue()


def train(h,start,stop,models):
    before=[fingerprint(m.state_dict()) for m,o in models]
    log=[]
    start_cpu,t=process_time(),monotonic()
    spent=[0.,0.]
    for j in range(start,stop):
        arrays,info=batch(h,j)
        a,r,x,y=map(torch.from_numpy,arrays)
        records=[]
        tau=max(.4,1-j/240)
        hard=j>=80
        for i,(m,opt) in enumerate(models):
            tick=process_time()
            loss=m.loss(a,r,x,torch.roll(y,1,0) if i else y,tau,hard)
            check(torch.isfinite(loss).item())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            spent[i]+=process_time()-tick
            records.append([float(loss.detach()),float(norm)])
        log.append(dict(info,values=records))
    raw=save(models)
    return raw,dict(h=h,start=start,stop=stop,log=log,state=digest(raw),bytes=len(raw),initial=before,
           digests=[fingerprint(m.state_dict()) for m,o in models],training=spent,
           queries=sum(x['queries'] for x in log),episodes=(stop-start)*BATCH,
           parameters=sum(p.numel() for p in models[0][0].parameters()),
           cpu=process_time()-start_cpu,wall=monotonic()-t,peak=resource.getrusage(0).ru_maxrss)


def run(h):
    check(h in GROUPS)
    TMP.mkdir(exist_ok=True)
    configure()
    start=0
    for n in STEPS:
        models,prev=restore(h,start)
        p=path(h,n)
        if not p.with_suffix('.json').exists():
            raw,r=train(h,start,n,models)
            atomic(p.with_suffix('.pt'),raw)
            commit_once(p.with_suffix('.json'),canonical(r))
        _,r=restore(h,n)
        check(r['start']==start and r['initial']==prev['digests'])
        print(h,n,round(r['cpu'],2),[round(v[0],4) for v in r['log'][-1]['values']],flush=True)
        start=n


if __name__=='__main__':
    for h in sys.argv[1:]:
        run(int(h))
