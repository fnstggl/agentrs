"""Post-selection goal-law agreement with exact integer path weights."""
from functools import lru_cache
from pathlib import Path
import json
import sys
import numpy as np
if __package__:
    from . import proposals_check as pc
else:
    import proposals_check as pc

LENGTHS=(5,7,9,10)
D=4*21*147**10
COLS=('chosen','best_tie','best_paid','best_pool','best_accepted','best_final',
      'sample_winner_law','sample_tie_winner_law')
FLOOR=np.array([j%7==5 for j in range(21)],dtype=np.int8)


@lru_cache(None)
def destinations(first,second):
    branch=[]
    for i in range(49):
        a,b=divmod(i,7)
        row=[]
        for v in range(7):
            x=min(6,a+v) if first else v
            y=min(6,b+v) if second else v
            row.append((x*7+b,a*7+y,x*7+y))
        branch.append(row)
    return branch


@lru_cache(None)
def table(first,second,n,m,k):
    """One reader. Counts of truth links, proposed links, and shared links."""
    pc.check(0<=k<=min(n,m) and n+m-k<=21,'overlap')
    ans=[0]*4
    hist=[1]+[0]*48
    for length in range(1,11):
        nxt=[0]*49
        for j,triple in enumerate(destinations(first,second)):
            weight=hist[j]
            if not weight:
                continue
            nxt[j]+=weight*7*(21-n-m+k)
            a,b,c=weight*(n-k),weight*(m-k),weight*k
            for x,y,z in triple:
                nxt[x]+=a
                nxt[y]+=b
                nxt[z]+=c
        hist=nxt
        pc.check(sum(hist)==147**length,'path weight')
        if length in LENGTHS:
            for j,count in enumerate(hist):
                u,v=divmod(j,7)
                weighted=count*147**(10-length)
                ans[0]+=weighted*(u==v)
                ans[1]+=weighted*(u//2==v//2)
                ans[2]+=weighted*(u+v==6)
                ans[3]+=weighted*(u//2+v//2==6)
    return tuple(ans)


def values(device,mode,w,r,flip):
    """Vector of exact numerators over all 21 requested keys."""
    a=np.array(device[3])[:,None]==np.array(device[2])
    b=(r[:,:,None]==w[:,None,:]) if mode!='flat' else np.zeros((1,21,21),dtype=bool)
    n=a.sum(-1)
    m=b.sum(-1)
    k=(a&b).sum(-1)
    pc.check(n.max()<=15 and m.max()<=15,'writer capacity')
    code=(n*16+m)*16+k
    lookup=np.empty((4096,4),dtype=object)
    for idx in np.unique(code):
        j=int(idx)
        lookup[j]=table(device[0]=='total',mode=='total',j//256,j//16%16,j%16)
    key=2*flip[:,None].astype(np.int8)+FLOOR
    return lookup[code,key].sum(1)


def point(device,flag,model,x,y):
    z=pc.execute(model,x)
    err=[sum(abs((6-u if inv else u)-target) for u,target in zip(z,y,strict=True)) for inv in (0,1)]
    rev=err[1]<err[0]
    mode,shift,w,r=model
    pc.check(shift==0 and device[0] in ('last','total'),'scope')
    return values(device,mode,np.array([w]),np.array([r]),np.array([rev!=flag]))[0]


def evaluate(device,flag,bank,tests=None,truth=None):
    w,r,loss,tie,rev,accepted,final,index=bank
    scores=[]
    pred=[]
    if tests is not None:
        spec=pc.pack([(a[-1]-154,[divmod(b-7,7) for b in a[1:-2]]) for a in tests])
    for i,mode in enumerate(('last','total')):
        span=slice(i*9*pc.B,(i+1)*9*pc.B)
        scores.extend(values(device,mode,w[span],r[span],rev[span]!=flag))
        if tests is not None:
            pred.append(pc.ratings(w[span],r[span],spec,i==1))
    z=np.array(scores,dtype=object)
    best=loss==loss.min()
    tied=best&(tie==tie[best].max())
    row=[z[index],max(z[tied]),max(z[best]),max(z),max(z[accepted]),max(z[final])]
    if tests is not None:
        bits=np.vstack(pred)
        bits[rev]=6-bits[rev]
        hits=(bits==truth).sum(1)
        row.extend([z[hits.argmax()],z[tied][hits[tied].argmax()]])
    return row


def run(root):
    payload,proof=pc.verify(root)
    rows={}
    others={}
    controls=0
    for (buyer,g,k),(tag,x,y,entries) in payload.items():
        device,flip=pc.material(g,k)
        if k not in ('last','total'):
            for (n,arm),(graph,bank) in entries.items():
                pc.check(bank is None and graph['model']==device and (y[0]==5)==flip,'control')
                controls+=1
            continue
        tests=pc.queries(g)
        truth=pc.execute(device,tests,flip)
        raw=json.loads((root/'buy'/buyer/f'{g}-{k}.json').read_bytes())[0]['locks']
        pc.same(pc.sha(raw),tag,'lock')
        for (n,arm),(graph,bank) in entries.items():
            line=evaluate(device,flip,bank,tests,truth)
            pc.check(point(device,flip,graph['model'],x[:n],y[:n])==line[0],'selected')
            rows.setdefault(f'{buyer}.{n}.{arm}.{k}',[]).append(line)
        for n in (16,32):
            for arm in ('start','prior','extended'):
                graph=raw[str(n)]['graphs'][arm]
                pc.same(pc.freeze(graph['model']),graph,'benchmark graph')
                num=point(device,flip,graph['model'],x[:n],y[:n])
                others.setdefault(f'{buyer}.{n}.{arm}.{k}',[]).append(num)
    return dict(denominator=D,columns=COLS,controls=controls,locks=proof['locks'],
                by_group=rows,benchmark=others)


if __name__=='__main__':
    print(pc.encode(run(Path(sys.argv[1]) if len(sys.argv)>1 else pc.ROOT/'prefill/.cache')).decode())
