"""Analog practice by suffix searches. No sampled structure crosses the port."""
from io import BytesIO
import json,re,sys
import numpy as np
from .records import CACHE,commit_once,canonical,digest,measure,require,path,pack
from .port import OPEN,price

BANK=CACHE/'practice'


def simulate(rows,rng):
    p=rng.permutation(12)
    loc,neg,flip=[int(rng.integers(n)) for n in (3,2,2)]
    a=rows.reshape(-1)
    col=((a[:,None]>>p[None,:])&1).astype(bool)
    start=col[:,0]&~col[:,1]
    block=col[:,2]&~col[:,3]
    end=col[:,4]
    factor=(col[:,5]&~col[:,6])^bool(neg)
    if loc==0:
        end=end&factor
    elif loc==1:
        start=start&factor
    else:
        block=block|factor
    codes=(65+4*start+2*block+end).astype(np.uint8).reshape(-1,8)
    suffix=re.compile(b'[EFGH][ABEF]*[BDFH]$')
    out=[]
    for word in codes:
        s=word.tobytes()
        out.append([int(bool(suffix.search(s,0,j)))^flip for j in range(1,9)])
    return np.asarray(out,dtype=np.uint8)


def collect(h,b):
    orders=[]
    replies=[]
    for i in range(100*b,100*b+100):
        x=np.concatenate((np.asarray(OPEN),np.random.default_rng([240724,h,i]).integers(4096,size=(30,8))))
        y=simulate(x,np.random.default_rng([240723,h,i]))
        orders.append(x)
        replies.append(y)
    return np.asarray(orders,dtype=np.uint16),np.asarray(replies,dtype=np.uint8)


def block(h,b):
    root=BANK/str(h)
    root.mkdir(parents=True,exist_ok=True)
    p=root/f'{b}.npz'
    if not p.exists():
        (x,y),cost=measure(collect,h,b)
        fee=dict(h=h,b=b,n=100,price=price(32),sha=digest(x.tobytes()+y.tobytes()),cost=cost)
        buf=BytesIO()
        np.savez(buf,x=x,y=y,record=canonical(fee))
        commit_once(p,buf.getvalue())
    with np.load(p,allow_pickle=False) as v:
        x,y=v['x'],v['y']
        r=json.loads(v['record'].item())
    require((h,b)==(r['h'],r['b']) and r['sha']==digest(x.tobytes()+y.tobytes()),'practice')
    return x,y,r


if __name__=='__main__':
    for h in map(int,sys.argv[1:]):
        for i in range(11):
            block(h,i)
        print('paid',h,flush=True)
    if len(sys.argv)==1:
        commit_once(path('practice'),pack([[block(h,b)[2] for b in range(11)] for h in range(8)]))
