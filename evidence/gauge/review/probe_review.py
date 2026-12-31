"""Independent reconstruction of practice action counterfactuals."""
from collections import Counter
from pathlib import Path
import gzip,json
import math
import numpy as np
import torch
from torch.nn import functional as F
from gauge.review import returns_review as r

check=r.expect
CHARGE=dict(orders=3200,resets=3200,requests=3200,actions=32000,tokens=25600,
            fields=76800,replies=25600)
SHAPES={'x':((100,32,8),'int16'),'y':((100,32,8),'int8'),'choices':((100,4),'int64'),
        'features':((100,4,40),'float32'),'pred':((100,4,8),'float64'),
        'variance':((100,4),'float64'),'root':((100,),'int64'),'edits':((100,4,2),'int64'),
        'start':((100,),'float64'),'error':((100,4,2),'float64'),'value':((100,4,2),'float64')}


def fee(d):
    check(set(d)=={'cpu','wall','kib'} and all(math.isfinite(q) and q>=0 for q in d.values())
          and type(d['kib']) is int and d['kib']>0,'fee')


def read(base,name):
    return json.loads(gzip.decompress((base/(name+'.json.gz')).read_bytes()))


def checkpoints(root,history,training,rank):
    prior,weights=r.load_prior(root,history,training)
    with np.load(root/'ranking'/f'{history}-both.npz',allow_pickle=False) as f:
        saved={k:f[k] for k in f.files}
    center,scale=saved.pop('mu'),saved.pop('sd')
    sel=rank[history]['methods']['both']
    check(r.digest(saved)==sel['net'] and r.sha(center.tobytes()+scale.tobytes())==sel['scaling'],
          'selector')
    return (prior,sel['net']),(weights,{k:torch.from_numpy(v) for k,v in saved.items()},center,scale)


def word(pattern,connector):
    v=r.PATTERNS[pattern]
    return v+np.where(v<4,4*connector,28)


def draws(g,i):
    rng=np.random.default_rng([2518060,1900+g,i])
    n=6+4*(i%4)
    x=rng.integers(36,size=(100,32,8),dtype=np.int16)
    x[:,:2]=r.ANCHORS
    for j in range(4):
        x[:,j+2]=word(10,j)
    for j in range(6,n):
        x[:,j]=word(rng.integers(16,size=100),(j-2)%8)
    options=np.argsort(rng.random((100,16)),axis=1)[:,:4]
    x[:,n:n+4]=word(options,(n-2)%8)
    x[:,n+4]=word(rng.integers(16,size=100),(n-1)%8)
    x[:,n+5]=word(rng.integers(16,size=100),n%8)
    return n,x,r.answers(x,1000+g,i),options


def selectors(params,x,y):
    weights,coef,mu,sd=params
    raw=r.frozen(weights,x,y)
    bank,first=r.variants(raw)
    keep=first==np.arange(72)
    z=r.simulate(bank,x)
    h,ll=r.byte_calibration(z,y)
    fields=r.fields(bank,keep,x,y,z,h,ll)
    layer=torch.tensor(np.clip((fields-mu)/sd,-8,8))
    for j in ('0','2','4'):
        layer=F.linear(layer,coef[j+'.weight'],coef[j+'.bias'])
        if j!='4':
            layer=F.silu(layer)
    scores=layer[:,:,0].numpy()
    pick=np.where(keep,scores,-np.inf).argmax(axis=1)
    # Verify the selected head with the independently concatenated histogram.
    active=np.arange(len(x))
    alt,_=r.calibrate(z[active,pick,None],y)
    check(np.max(np.abs(h[active,pick]-alt[:,0]))<5e-13,'selected head')
    return bank,keep,h,scores,pick,alt


def base_fields(x,offers):
    n=x.shape[1]
    visited=x//4==(n-2)%8
    count=visited.sum((1,2))
    def broadcast(v):
        return np.broadcast_to(v[:,None],offers.shape[:2])
    s=2*(offers%2)-1
    f=offers%4>=2
    anchor=offers>=32
    same=np.diff(s,axis=2)==0
    A=lambda v:v.mean(2)
    output=[np.full(offers.shape[:2],n/32),broadcast(count/32),
            broadcast(np.mean(visited&(x%4>=2),axis=(1,2))),
            broadcast(np.mean(visited&(x%2==1),axis=(1,2))),
            A(s),A(f),A(anchor),A(f*s),A(anchor*s),A(same),A(np.diff(f,axis=2)),
            A(same&f[:,:,1:]),s[:,:,0],s[:,:,-1],f[:,:,0],f[:,:,-1]]
    return output


def descriptors(x,y,offers,selected):
    bank,mask,h,scores,pick,_=selected
    n=x.shape[1]
    z=r.simulate(bank,offers)
    probabilities=r.estimate(h,z)
    rows=np.arange(len(x))
    live=probabilities[rows,pick]
    weights=mask/mask.sum(axis=1,keepdims=True)
    active=np.where(mask,scores,-np.inf)
    soft=np.exp(scores-scores.max(axis=1,keepdims=True))*mask
    soft/=soft.sum(axis=1,keepdims=True)
    avg=(probabilities*weights[:,:,None,None]).sum(axis=1)
    var=((probabilities-avg[:,None])**2*weights[:,:,None,None]).sum(axis=1)
    weighted=(probabilities*soft[:,:,None,None]).sum(axis=1)
    A=lambda v:v.mean(2)
    def prior(a):
        return np.broadcast_to(a[:,None],(len(a),offers.shape[1]))
    belongs=x//4==(n-2)%8
    def average(v):
        return prior((belongs*v).sum((1,2))/(1+belongs.sum((1,2))))
    direction=np.where(x%2,1,-1)*np.where(y==1,1,-1)
    sign=np.where(offers%2,1,-1)
    second=offers%4>=2
    fields=base_fields(x,offers)
    fields.extend([A(var),var.max(2),A(var*second),A(var*(offers>=32)),A(abs(live-avg)),
        A(abs(weighted-avg)),A(abs(weighted-live)),A(live),A(abs(live-.5)),
        A(abs(np.diff(live,axis=2))),A((live-.5)*sign),A(abs(avg-.5)),A((avg-.5)*sign),
        A(abs(avg-.5)*second),prior(scores.max(1)),prior(scores.std(1)),
        prior(h[rows,pick,0]),prior(abs(h[rows,pick,1])),average(direction),
        average(direction*(x%4>=2)),average(direction*(x%4<2)),average(y),
        prior(y.mean((1,2))),prior(mask.mean(1))])
    # Audit-only statistic. Under the same bank, restrict the two score
    # summaries to retained edits, without changing the paid responses.
    clean=np.array([[max(v[m]),v[m].std()] for v,m in zip(scores,mask,strict=True)],dtype='f4')
    return np.stack(fields,axis=-1).astype('f4'),live,A(var),clean


def score(model,x,y):
    bank,mask,h,scores,pick,alt=model
    keep=bank[np.arange(len(bank)),pick,None]
    state=r.simulate(keep,x)
    pred=r.estimate(alt,state)[:,0]
    return np.mean(np.square(pred-y),axis=(1,2))


def indices(n,offer,future):
    check(n in (6,10,14,18) and 0<=offer<4,'index')
    branch=list(range(n))+[n+offer]
    if future:
        branch.extend((n+4,n+5))
    check(len(set(branch))==len(branch) and max(branch)<24,'branch')
    return branch


def session(d,n,models,counts):
    x,y=d['x'],d['y']
    held=x[:,24:],y[:,24:]
    original=selectors(models,x[:,:n],y[:,:n])
    check(np.array_equal(original[4],d['root']),'root')
    features,p,v,clean=descriptors(x[:,:n],y[:,:n],x[:,n:n+4],original)
    check(np.array_equal(features,d['features']),'features')
    check(np.array_equal(p,d['pred']) and np.array_equal(v,d['variance']),'forecast')
    counts.update(masked_max_different=int(np.sum(clean[:,0]!=features[:,0,30])),
                  masked_sd_different=int(np.sum(clean[:,1]!=features[:,0,31])))
    low=score(original,*held)
    values=np.empty((len(x),4,2))
    for j in range(4):
        for future in (0,1):
            cols=indices(n,j,future)
            model=selectors(models,x[:,cols],y[:,cols])
            check(np.array_equal(model[4],d['edits'][:,j,future]),('edit',n,j,future))
            values[:,j,future]=score(model,*held)
            counts['extensions']+=len(x)
    gain=low[:,None,None]-values-[.001,.003]
    for field,want in (('start',low),('error',values),('value',gain)):
        delta=np.abs(d[field]-want).max()
        counts['roundoff']=max(counts['roundoff'],float(delta))
        check(delta<3.e-13,field)
    check(np.array_equal(d['value'],d['start'][:,None,None]-d['error']-[.001,.003]),'charges')
    # Both horizons see the same assessment words, with no extra price there.
    counts.update(credit_winner_changed=int(np.sum(values[:,:,0].argmin(1)!=values[:,:,1].argmin(1))),
                  edit_changed=int(np.sum(d['edits'][:,:,0]!=d['edits'][:,:,1])))
    return clean


def validate(root,group,i,ref,source,models,counts,seen):
    with np.load(root/'inquiry'/str(group)/f'{i}.npz',allow_pickle=False) as f:
        check(set(f.files)=={'info',*SHAPES},'manifest')
        d={name:f[name] for name in SHAPES}
        info=json.loads(f['info'].tobytes())
    check((info['group'],info['block'])==(group,i) and
          (info['emitter'],info['ranker'])==source and info['charge']==CHARGE,'inputs')
    for k,value in info.items():
        if k in ('setup','buy','fit'):
            fee(value)
            fee(ref[k])
        else:
            check(value==ref[k],('metadata',k))
    for k,tensor in d.items():
        check((tensor.shape,tensor.dtype.name)==SHAPES[k] and info['seals'][k]==r.sha(tensor),k)
        if k in ref:
            check(ref[k]==tensor.tolist(),('public lock',k))
    n,x,y,offers=draws(group,i)
    check(n==info['n'] and np.array_equal(x,d['x']) and np.array_equal(y,d['y'])
          and np.array_equal(offers,d['choices']),'paid words')
    for w,bits in zip(x,y,strict=True):
        key=r.sha(w.tobytes()+bits.tobytes())
        check(key not in seen,'same history')
        seen.add(key)
        prefix=set(map(tuple,w[:n]))
        choice=set(map(tuple,w[n:n+4]))
        follow=set(map(tuple,w[n+4:n+6]))
        check(len(choice)==4 and len(follow)==2 and not choice&follow,'distinct branches')
        counts.update(repeated_offer=len(choice&prefix),repeated_follow=len(follow&prefix),
                      assessment_overlap=len(set(map(tuple,w[24:]))&set(map(tuple,w[:24]))))
    counts.update(cases=100,orders=3200,actions=32000,padding=100*(18-n),assessment=800,
                  branches=400,incremental_views=1600,context_orders=100*n,
                  common_followup=200,conditional_test_uses=7200)
    counts[f'prefix_{n}']+=100
    counts[f'connector_{(n-2)%8}']+=100
    clean=session(d,n,models,counts)
    return d['features'],d['value'],d['variance'],clean
