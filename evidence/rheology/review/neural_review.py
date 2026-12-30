"""Neural acquisition, frozen forecasts and interventions. No host/learner imports."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
import base64
import json
import lzma
from pathlib import Path
from random import Random
import sys

import numpy as np
import torch

if __package__:
    from . import teach_review as t
else:
    import teach_review as t


check=t.ensure
GROUPS=t.GROUPS
KINDS=('snap','slide','keep','reverse')
TAPES=dict(zip(GROUPS,Random(2719283).sample(range(100000,200000),8)))
LATE=('replay','neutral','suppress','mutate')
MODEL={'live':('live',10000),'flat':('flat',10000),'shuffle':('shuffle',10000),
       'zero':('live',0),'hundred':('live',100),'thousand':('live',1000)}
STATIC=568


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def grid(words):
    # Static displacement is a separate column. The optimizer sees only 568.
    return np.column_stack((t.responses(words)/t.SCALE,[w[-1][0]/24 for w in words]))


@lru_cache(None)
def reference():
    rng=Random(837293)
    words=[t.commands(rng,n) for n in (10,14) for _ in range(64)]
    return grid(words),grid([[w[-1]] for w in words]),set(words)


@lru_cache(1)
def menu(group):
    rng=Random(514002+TAPES[group])
    rows=[]
    empty=(0,1)
    for q in range(30):
        for j in range(48):
            a,b,c=[rng.randrange(25) for _ in range(3)]
            p,r,s=[rng.randrange(3)+1 for _ in range(3)]
            if j%4==0:
                end=((a,p),)
            elif j%4==1:
                end=((max(a,b),p),(min(a,b),r))
            elif j%4==2:
                end=((a,p),(b,r),(c,s))
            else:
                end=t.commands(rng,6)
            rows.append((empty,)*(6-len(end))+end)
    return rows,grid(rows).reshape(30,48,-1)


def decode(paid):
    words,answers=zip(*paid)
    start,full=answers[:2]
    check(abs(full-start)==1000,'anchors')
    return grid(words),(np.array(answers)-start)/(full-start)


def networks(h,public=False):
    bundle={}
    reconstructed={}
    if public:
        words=t.library()
        raw=t.responses(words)
        inputs,_=t.read_paid(h,raw,words,public=True)
        features=(raw/t.SCALE).astype(np.float32)
        for mode in t.MODES:
            t.audit_family(h,mode,inputs,features,public=True,keep=reconstructed)
    for key,(mode,n) in MODEL.items():
        if public:
            state=reconstructed[mode,n]
        else:
            state=t.load(mode,h,n)[0]['weights']
        check(t.checksum(state)==t.archive()[mode,h,n]['hash'],'model digest')
        net=t.Reader(**t.net_config(mode))
        net.load_state_dict(state)
        bundle[key]=net.eval()
    return bundle


@torch.inference_mode()
def estimate(net,x,y):
    first=torch.tensor(x[None,:,:STATIC],dtype=torch.float32)
    second=torch.tensor(y[None,:],dtype=torch.float32)
    weights=net(first,second).flatten().double().numpy()
    check(np.all(weights>=0) and abs(weights.sum()-1)<1.e-5,'normalization')
    return np.append(weights/weights.sum(),0.)


def ranking(x,prob,offers,public):
    def zero(m):
        return m-(m@prob)[:,None]
    past,choices,design=map(zero,(x,offers,public))
    conditioned=(past*prob)@past.T+.01*np.eye(len(x))
    factors=np.linalg.solve(conditioned,(past*prob)@choices.T)
    adjusted=(choices-factors.T@past)*prob
    gain=adjusted@design.T
    return np.mean(gain*gain,axis=1)/(.01+(adjusted*choices).sum(1))


def normalize(spec):
    values=np.zeros(569)
    for j,w in spec:
        values[j]+=w
    return values/values.sum()


def nonnegative(x,y):
    # Regularized active set on all 568 dynamic cells.
    matrix=np.asfortranarray(x[:,:STATIC])
    scale=np.linalg.norm(matrix,axis=0)
    indices=[]
    weight=np.empty(0)
    for _ in range(48):
        if len(indices)==16:
            break
        residual=y-matrix[:,indices]@weight if indices else y
        gradient=matrix.T@residual/scale
        gradient[indices]=-np.inf
        j=int(gradient.argmax())
        if gradient[j]<1.e-9:
            break
        indices.append(j)
        weight=np.r_[weight,0.]
        while indices:
            block=matrix[:,indices]
            z=np.linalg.solve(block.T@block+1.e-5*np.eye(len(indices)),block.T@y)
            drop=z<=0
            if not drop.any():
                weight=z
                break
            ratio=(weight[drop]/np.maximum(1.e-16,weight[drop]-z[drop])).min()
            weight+=ratio*(z-weight)
            indices=[a for a,v in zip(indices,weight) if v>1.e-10]
            weight=weight[weight>1.e-10]
    return [[int(a),float(v)] for a,v in zip(indices,weight) if v>1.e-9] or [[STATIC,1.]]


def select(x,y,p):
    if np.max(abs(x[:,STATIC]-y))<=.000501:
        return [[STATIC,1.]]
    public=reference()[0]
    return nonnegative(np.vstack((4*x,public)),np.r_[4*y,public@p])


def compare(actual,record):
    check([j for j,q in actual]==[j for j,q in record],'component support')
    check(np.allclose(actual,record,atol=1.e-10,rtol=0),'component weights')


def choose_target(spec):
    z=normalize(spec)
    active=np.flatnonzero(z[:STATIC])
    if not active.size:
        return None
    full,blank,_=reference()
    influence=np.abs(full-blank).mean(0)*z
    return int(active[influence[active].argmax()])


def acquire(item,model):
    h=item['group']
    paid=item['paid']
    words,offers=menu(h)
    preview,_,_=reference()
    x,y=decode(paid)
    cost=x[:2].size+preview.size
    check(len(paid)==32 and len(item['trace'])==30,'number of tests')
    saturated=0
    for step,row in enumerate(item['trace']):
        n=step+2
        p=estimate(model,x[:n],y[:n])
        saturated+=int(np.all(p[:t.N]==0) or np.all(p[t.N:-1]==0))
        check(sha256(p.tobytes()).hexdigest()==row['posterior'],'pre-outcome weight digest')
        candidates=offers[step]
        objective=ranking(x[:n],p,candidates,preview)
        j=int(np.argmax(objective))
        check(row['choice']==j and abs(row['value']-objective[j])<1.e-11,'buyer ranking')
        check(tuple(map(tuple,paid[n][0]))==words[step*48+j],'selected command')
        spec=select(x[:n],y[:n],p)
        compare(spec,row['candidate'])
        queries=[candidates[j]@p,candidates[j]@normalize(spec)]
        check(np.allclose(queries,row['pred'],rtol=0,atol=1.e-10),'forecasts')
        cost+=48*569+96+48*(n+128)+5*n
        check(cost==row['cost'],'proposal meter')
    audit=item['audit']
    check(audit['words']==cost and audit['hash']==digest([paid,item['trace']]),'logged replay')
    check(item['trace'][14]['program']==item['caps']['16']['outputs']['live'][0],'freeze digest')
    return saturated


def change(paid,key):
    if key=='reverse_order':
        return paid[:2]+list(reversed(paid[2:]))
    if key=='replay':
        return paid[:16]+paid[:16]
    if key=='neutral':
        return paid[:16]+8*paid[:2]
    if key=='suppress':
        return paid[:24]
    if key=='mutate':
        return paid[:24]+[[word,1000-out] for word,out in paid[24:]]
    return paid


def inputs(h):
    rng=Random(841302+h)
    words=[t.commands(rng,n) for n in (10,14) for _ in range(64)]
    check(not reference()[2].intersection(words),'public design overlap')
    return words


def law(h,kind,words):
    if kind in ('keep','reverse'):
        value=np.rint(np.array([w[-1][0] for w in words])*1000/24).astype(int)
        return (1000-value if kind=='reverse' else value).tolist()
    parts=t.evaluation_atoms(h,kind=='snap')
    columns,gain=map(np.array,zip(*sorted(parts)))
    return np.rint(1000*(t.responses(words)[:,columns].astype(int)@gain)/
                   (t.SCALE[columns]@gain)).astype(int).tolist()


def dense(p,goals,first,last,gold):
    prediction=np.rint(first+(last-first)*(goals@p)).astype(int)
    err=abs(prediction-gold)
    return [int((err<=20).sum()),float(err.mean()),digest(prediction.tolist())]


def audit_row(item,bundle):
    group,kind=item['group'],item['kind']
    paid=item['paid']
    check(item['tape']==TAPES[group] and item['policy']=='live','group index')
    check([v for w,v in paid]==law(group,kind,[w for w,v in paid]),'host replies')
    saturated=acquire(item,bundle['live'])
    evaluation=inputs(group)
    gold=law(group,kind,evaluation)
    goals=grid(evaluation)
    stats={'gate_saturated':saturated,'edits':int(item['target'] is not None)}
    for n in (16,32):
        cap=item['caps'][str(n)]
        check(cap['gold']==gold,'evaluation replies')
        live_output(item['specs']['live'],paid[:n],evaluation,gold,item['target'],cap)
        names=(*MODEL,'reverse_order','mass','pooled')+(LATE if n==32 else ())
        for key in names:
            tag=key if n==16 else key+'32'
            expected=item['bill'][tag]
            data=change(paid[:n],key)
            check(expected['input']==digest(data),'inference conditioning')
            x,y=decode(data)
            p=estimate(bundle.get(key,bundle['live']),x,y)
            check(sha256(p.tobytes()).hexdigest()==expected['posterior'],'final weight digest')
            check(expected['words']==x.size+2*128*569+312*(len(data)+128),'fit meter')
            forecast=dense(p,goals,paid[0][1],paid[1][1],gold)
            check(forecast==cap['dense'][tag],'dense forecast')
            if n==16:
                check(forecast==item['caps']['32']['dense'][tag],'frozen dense response')
            if key not in ('mass','pooled'):
                selected=select(x,y,p)
                compare(selected,item['specs'][tag])
                if key=='live' and n==16:
                    check(item['target']==choose_target(selected),'causal target')
                    compare(selected,item['trace'][14]['candidate'])
            stats[tag]=forecast[0]
    return stats


def unscaled(words):
    return np.column_stack([t.responses(words),[w[-1][0] for w in words]]).astype(np.int64)


def live_output(spec,paid,goals,gold,target,cap):
    # Reconstruct the selected signals directly. Bytecode and node testing
    # are delegated to a separate interpreter review.
    together=[w for w,v in paid]+goals
    values=unscaled(together)
    multiplier=np.r_[t.SCALE,24]
    scale=sum(v for j,v in spec)
    gains=np.zeros(569,dtype=np.int64)
    for j,z in spec:
        gains[j]=round((1<<20)*z/(multiplier[j]*scale))
    cuts=values.copy()
    if target is not None:
        cuts[:,target]=unscaled([[w[-1]] for w in together])[:,target]
    n=len(paid)
    y=[v for w,v in paid]
    for key in ('live','identity','cut','sham','restore'):
        estimates=((cuts if key=='cut' else values)@gains).tolist()
        z=estimates[:n]
        mu=sum(z)
        variance=n*sum(a**2 for a in z)-mu**2
        covariance=n*sum(a*b for a,b in zip(z,y))-mu*sum(y)
        beta=covariance/variance if variance else 0.
        intercept=(sum(y)-mu*beta)/n
        pred=[]
        for a in estimates[n:]:
            numerator=variance*sum(y)+(n*a-mu)*covariance
            v=round(numerator/(n*variance)) if variance else round(intercept)
            pred.append(min(1000,max(0,v)))
        check(cap['outputs'][key][1:4]==[intercept,beta,pred],'head or reconstructed predictions')
        diff=abs(np.array(pred)-gold)
        check((diff<=20).sum()==cap['score'][key] and diff.mean()==cap['mae'][key],'live quality')
    check(cap['outputs']['live']==cap['outputs']['restore']==cap['outputs']['identity'],'restored bytes')


def primary():
    compressed=Path('rheology/study-live.xz.b64')
    if compressed.is_file():
        raw=lzma.decompress(base64.b64decode(compressed.read_bytes()))
        rows=[json.loads(line) for line in raw.splitlines()]
    else:
        rows=[json.loads((t.ROOT/f'study-{h}-{k}-live.json').read_text())
              for h,k in product(GROUPS,KINDS)]
    mapping={(row['group'],row['kind']):row for row in rows}
    check(len(mapping)==len(rows)==32 and set(mapping)==set(product(GROUPS,KINDS)),'study membership')
    return mapping


def full(public=False):
    cases=primary()
    results={}
    for h in GROUPS:
        nets=networks(h,public=public)
        for kind in KINDS:
            row=cases[h,kind]
            scores=audit_row(row,nets)
            results[f'{h}_{kind}']=scores
            print(h,kind,'replayed',file=sys.stderr,flush=True)
    totals={kind:{name:sum(results[f'{h}_{kind}'][name] for h in GROUPS)
                  for name in results[f'20_{kind}']} for kind in KINDS}
    return dict(aggregate=totals,groups=results,study=digest(list(cases[h,k] for h,k in product(GROUPS,KINDS))))


if __name__=='__main__':
    check(sys.argv[1:] in ([],['--public']),'command line')
    print(json.dumps(full(public='--public' in sys.argv),sort_keys=True))
