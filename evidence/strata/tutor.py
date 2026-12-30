"""Practice, verify and checkpoint probe valuation without assessment access."""
import io
import json
import resource
import sys
from time import process_time,monotonic
import numpy as np
import torch
from lab.graph import check
from lab.question_value import QuestionValue
from thermal.fit import configure,fingerprint
from work.route import atomic,canonical,commit_once,digest
from .acquire import TMP
from . import lessons,utility

SIZES=(100,1000)
HISTORIES=range(8)
BLOCK=100
ARMS=('credit','shifted','blind')
WIDTH=utility.FEATURES+4


def chunk(h,b):
    return TMP/f'questions-{h}-{b}'


def generate(h,b):
    configure()
    t,w=process_time(),monotonic()
    data=[lessons.lesson(h,i) for i in range(b*BLOCK,(b+1)*BLOCK)]
    x,y,z,log=zip(*data)
    block=np.concatenate([x,y,z],axis=-1)
    check(block.shape==(BLOCK,lessons.OFFERS,WIDTH) and block.dtype==np.float32)
    buf=io.BytesIO()
    np.save(buf,block,allow_pickle=False)
    raw=buf.getvalue()
    return raw,dict(h=h,b=b,lessons=list(log),queries=sum(v['queries'] for v in log),
                   pulses=sum(v['pulses'] for v in log),state=digest(raw),bytes=len(raw),
                   cpu=process_time()-t,wall=monotonic()-w,peak=resource.getrusage(0).ru_maxrss)


def read(h,b):
    p=chunk(h,b)
    rec=json.loads(p.with_suffix('.json').read_bytes())
    raw=p.with_suffix('.npy').read_bytes()
    check((rec['h'],rec['b'],rec['state'])==(h,b,digest(raw)))
    x=np.load(io.BytesIO(raw),allow_pickle=False)
    check(x.shape==(BLOCK,lessons.OFFERS,WIDTH) and np.isfinite(x).all())
    return x,rec


def build(h):
    check(h in HISTORIES)
    for b in range(SIZES[-1]//BLOCK):
        p=chunk(h,b)
        if not p.with_suffix('.json').exists():
            raw,log=generate(h,b)
            atomic(p.with_suffix('.npy'),raw)
            commit_once(p.with_suffix('.json'),canonical(log))
        _,info=read(h,b)
        print(h,b,info['queries'],round(info['cpu'],2),flush=True)


def new(h,arm):
    torch.manual_seed(7251497+h)
    net=QuestionValue(utility.FEATURES,utility.TEXT if arm=='blind' else 0)
    return net,torch.optim.AdamW(net.parameters(),lr=.004)


def path(h,n):
    return TMP/f'criterion-{h}-{n}'


def restore(h,n):
    models=[new(h,a) for a in ARMS]
    if not n:
        return models,dict(digests=[fingerprint(m.state_dict()) for m,o in models])
    p=path(h,n)
    raw=p.with_suffix('.pt').read_bytes()
    info=json.loads(p.with_suffix('.json').read_bytes())
    check((info['h'],info['stop'],info['state'])==(h,n,digest(raw)))
    data=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    for (m,o),(weights,s),sig in zip(models,data,info['digests'],strict=True):
        check(fingerprint(weights)==sig)
        m.load_state_dict(weights)
        o.load_state_dict(s)
    return models,info


def train(h,start,stop,models):
    t,w=process_time(),monotonic()
    before=[fingerprint(m.state_dict()) for m,o in models]
    log=[]
    charged=[0.]*len(models)
    blocks=[]
    for b in range(start//BLOCK,stop//BLOCK):
        data,meta=read(h,b)
        blocks.append(meta['state'])
        block=torch.from_numpy(data)
        rng=np.random.default_rng([701499,h,b])
        # Learn each hundred once, with eight passes over the same
        # examples, then discard it. Identical minibatches in all arms.
        for epoch in range(8):
            for ids in rng.permutation(BLOCK).reshape(-1,20):
                batch=block[ids]
                x=batch[:,:,:-4]
                record=[]
                for i,(m,opt) in enumerate(models):
                    tick=process_time()
                    target=batch[:,:,-2:] if i==1 else batch[:,:,-4:-2]
                    loss=m.loss(x,target)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    charged[i]+=process_time()-tick
                    record.append([float(loss.detach()),float(norm)])
                log.append(record)
    buf=io.BytesIO()
    torch.save([(m.state_dict(),o.state_dict()) for m,o in models],buf)
    raw=buf.getvalue()
    return raw,dict(h=h,start=start,stop=stop,blocks=blocks,initial=before,
               digests=[fingerprint(m.state_dict()) for m,o in models],log=log,state=digest(raw),
               training=charged,bytes=len(raw),parameters=sum(p.numel() for p in models[0][0].parameters()),
               cpu=process_time()-t,wall=monotonic()-w,peak=resource.getrusage(0).ru_maxrss)


def teach(h):
    configure()
    start=0
    for n in SIZES:
        p=path(h,n)
        models,before=restore(h,start)
        if not p.with_suffix('.json').exists():
            raw,r=train(h,start,n,models)
            atomic(p.with_suffix('.pt'),raw)
            commit_once(p.with_suffix('.json'),canonical(r))
        _,info=restore(h,n)
        check(info['initial']==before['digests'] and info['start']==start)
        print(h,'teach',n,round(info['cpu'],2),flush=True)
        start=n


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    for h in map(int,sys.argv[1:]):
        build(h)
        teach(h)
