"""Owner's acquisition audit. No host, goals, learner or buyer imports."""
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path
import gzip
import json
import sys
import time

import numpy as np


def require(v,why):
    if not v:
        raise ValueError(why)


def digest(v):
    if not isinstance(v,bytes):
        v=json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return sha256(v).hexdigest()


def options():
    # Broadcast all 31 binary tick patterns over each motion column.
    motions=np.asarray(list(product((-1,0,1),repeat=6)))
    ticks=np.asarray(list(product((0,1),repeat=5)))[1:]
    tables=[]
    for mode in range(3):
        sites=np.broadcast_to(np.arange(0,12,2),(31,729,6))
        frozen=np.zeros_like(sites,dtype=bool)
        for pattern in ticks.T:
            moved=(sites+np.where(frozen,0,pattern[:,None,None]*motions))%13
            if mode:
                contact=np.zeros_like(frozen)
                for a in range(6):
                    for b in range(a):
                        new=moved[...,b]==moved[...,a]
                        contact[...,a]|=new
                        contact[...,b]|=new
                if mode==2:
                    frozen=contact&~frozen
                else:
                    moved=np.where(contact,sites,moved)
            sites=moved
        hits=np.stack([((sites-p)%13<4).sum(-1) for p in range(13)],-1)
        tables.append(hits.transpose(1,0,2).reshape(729,31*13))
    table=np.asarray(tables,np.uint8)
    kept={}
    for j in range(403):
        kept.setdefault(table[...,j].tobytes(),j)
    keys=list(kept.values())
    require(len(keys)==150,'signature count')
    words=[ticks[j//13].tolist()+[j%13] for j in keys]
    return words,np.ascontiguousarray(table[...,keys])


def tally(rows):
    # Each row is an entire ordered vector of possible responses.
    return np.stack([(rows==k).sum(axis=0) for k in range(7)],-1)


def check(row,options):
    masks,table=options
    x,y,events=[row[key] for key in ('x','y','events')]
    require(len(x)==len(y)==len(events)==len(row['seals'])==32,'counts')
    require(row['sha']==digest([x,y]),'history')
    require(x[:2]==[[0]*6,[0]*5+[9]] and (y[0]-y[1])%7==1,'opening')
    require([row[q] for q in ('moves','broadcasts','sites','resets','replies','extra_moves')]==[256,160,32,32,32,0],'bill')
    offset=(y[0]-2)%7
    live=np.ones((3,7,729),bool)
    base=table[0,[728,0]*3+[364]]
    control=offset in (0,1)

    cells=3*729*150
    counts=np.repeat(np.asarray([tally(a) for a in table])[:,None],7,1)
    used=np.zeros((7,150),bool)
    def mass():
        out=[0,0]
        if control:
            out[offset]=7*729**7
        return out+[prod(map(int,a.sum(-1))) for a in live]
    discrepancies=0
    sizes={}
    status={}
    for j,(w,b,e) in enumerate(zip(x,y,events)):
        require(e['order']==j and e['prefix']==row['seals'][j]==digest([x[:j],y[:j],w]),'prefix')
        require(type(b) is int and 0<=b<7,'display')
        if j<2:continue
        require(len(e["display"])==7 and all(0<=a<=1+1e-14 for a in e["display"]),"forecast range")
        sizes0=live.sum(-1)
        weights=mass()
        require(e['mass']==weights and e['sizes']==sizes0.tolist(),'prior')
        bins=np.zeros((7,150,7))
        if control:
            bins+=np.eye(7)[base]*sum(weights[:2])
        for law in range(3):
            if weights[law+2]:
                for command in range(7):
                    other=weights[law+2]//int(sizes0[law,command])
                    bins[command]+=counts[law,command]*float(other)
        p=bins/sum(weights)
        utility=-(p*np.log2(np.where(p>0,p,1.))).sum(-1)
        ranked=np.rint(utility*10**10).astype('<i8')
        ranked[used]=-1
        u,jj=np.unravel_index(ranked.argmax(),ranked.shape)
        choice=[(u+1)*a for a in masks[jj][:5]]+[masks[jj][-1]]
        require(w==choice and u+1==e['column'] and jj==e['probe'],'choice')
        if digest(ranked.tobytes())!=e['order_scores']:
            # Mirror normalization order solely for checking integer commitments.
            normalized=np.zeros_like(p)
            if control:
                normalized+=np.eye(7)[base]*(sum(weights[:2])/sum(weights))
            for law in range(3):
                if weights[law+2]:
                    normalized+=counts[law]*(weights[law+2]/sum(weights)/sizes0[law])[:,None,None]
            rr=np.rint(-(normalized*np.log2(np.where(normalized>0,normalized,1.))).sum(-1)*1.e10).astype('<i8')
            rr[used]=-1
            require(digest(rr.tobytes())==e['order_scores'] and np.max(abs(rr-ranked))<=1,'ranking')
            discrepancies+=int((rr!=ranked).sum())
            ranked=rr
        require(ranked[u,jj]==e['entropy_units'] and (ranked==ranked.max()).sum()==e['ties'],'tie')
        require(np.max(abs(np.roll(p[u,jj],offset)-e['display']))<1.e-13,'forecast')
        used[u,jj]=True
        v=(b-offset)%7
        control=control and base[u,jj]==v
        for mode in range(3):
            live[mode,u]&=table[mode,:,jj]==v
            rows=table[mode,live[mode,u]]
            counts[mode,u]=tally(rows)
            cells+=int(rows.size)
        if j in (15,31):
            sizes[str(j+1)]=sum(mass()[2:])
            status[str(j+1)]=sum(1 for a in mass()[2:] if a)
    work=row['work']
    require(work['final_mass']==mass() and sum(mass())>0,'posterior')
    require(work['final_sizes']==live.sum(-1).tolist() and work['support']==digest(live.tobytes()),'end')
    require(work['bank']==digest(table.tobytes()) and work['histogram_cells']==cells,'bank')
    require([work[k] for k in ('orders','actions','commands','sensors','readings','bases','ticks','candidates','total_scores','eligible_scores')]==[32,256,160,32,32,31*3*729,31*3*729*5,150,31500,31065],'work')
    return sizes,status,discrepancies


def run(root):
    cases=json.loads(gzip.decompress((Path(root)/'buy-single.json.gz').read_bytes()))
    order=['Keep','Code','Direct','Yield','Dwell']
    require([(a['g'],a['k']) for a in cases]==[(g,k) for g in sorted(set(a['g'] for a in cases)) for k in order] and len(cases)==40,'roster')
    opts=options()
    out={k:{'support':[],'modes':[]} for k in order[2:]}
    diffs=0
    for r in cases:
        sizes,status,d=check(r,opts)
        diffs+=d
        if r['k'] in out:
            out[r['k']]['support'].append(list(sizes.values()))
            out[r['k']]['modes'].append(list(status.values()))
    displays=[e['display'] for r in cases for e in r['events'][2:]]
    return dict(max_total_error=max(abs(1-sum(p)) for p in displays),
                above_one=sum(max(p)>1 for p in displays),max_excess=max(map(max,displays))-1,
                tapes=len(cases),choices=len(cases)*30,order_scores=40*31500,rounding_variants=diffs,
                order=[16,32],changed=out,history=digest([r['sha'] for r in cases]))


if __name__=='__main__':
    start=time.process_time()
    print(json.dumps(run(sys.argv[1] if len(sys.argv)>1 else 'carousel'),sort_keys=True,separators=(',',':')))
    print('Acquisition audit CPU seconds',time.process_time()-start,file=sys.stderr)
