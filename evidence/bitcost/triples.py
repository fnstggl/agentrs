"""Predeclared three-channel, two-price experiment. No installation-specific data."""
from itertools import product
from pathlib import Path
import json
import math

HERE=Path(__file__).resolve().parent
HIGH=[15,0]*5
OPEN=[[],[15],list(range(1,11)),HIGH]


def candidates(m):
    for a,b,c in product(range(6),repeat=3):
        if a<=m and b<=max(a+1,m) and c<=max(b+1,a+1,m):
            yield (a,b,c)


def total(law,word,choice):
    labels=(0,1,2,3,4,5)+choice
    prev=[0]*6
    before=[0]*6
    bits=0
    for token in word:
        r,v=divmod(token,16)
        j=labels[r]
        pred=prev[j] if law=='Delta' else 2*prev[j]-before[j]
        bits+=1+2*abs(v-pred).bit_length()
        before[j],prev[j]=prev[j],v
    return bits


def read_table():
    return json.loads((HERE/'triples_menu.json').read_bytes())


def validate():
    tables=read_table()
    result={}
    for law in ('Delta','Trend'):
        for m in range(1,6):
            item=tables[law][str(m)]
            buckets={}
            for w in [item['first'],*item['after'].values()]:
                if len(w)!=10 or any(t//16 not in [*range(m),6,7,8] for t in w):
                    raise ValueError('script')
            for choice in candidates(m):
                a=total(law,item['first'],choice)
                b=total(law,item['after'][str(a)],choice)
                pool=buckets.setdefault(a,set())
                if b in pool:
                    raise ValueError('ambiguous')
                pool.add(b)
            if set(map(str,buckets))!=set(item['after']):
                raise ValueError('unexpected branch')
            result[f'{law}-{m}']=dict(size=sum(map(len,buckets.values())),first=len(buckets),
                                      widest=max(map(len,buckets.values())))
    return result


def path(ask,cap):
    tables=read_table()
    x,y,events=[],[],[]
    work=dict(scripts=0,simulations=0,simulated_tokens=0,comparisons=0,
              blocks=cap,static_fits=0,static_tokens=0)

    def sample(w,**meta):
        events.append(dict(index=len(x),**meta))
        reading=float(ask(w[:]))
        if not math.isfinite(reading):
            raise ValueError('price')
        x.append(w[:])
        y.append(reading)
        return reading

    for w in OPEN:
        sample(w,opening=True)
    sign=1 if y[0]>=0 else -1
    ramp=sign*(y[2]-y[0])
    law='Trend' if ramp<20 else 'Delta' if ramp<38 else 'static'
    if law=='static':
        for j in range(4,cap):
            field=2*(j-4) if j<12 else 15*(j%2)
            sample([field]*10,static=True)
        labels=None
    else:
        high=108 if law=='Trend' else 90
        scale=min(1.1,max(.9,sign*(y[3]-y[0])/high))
        labels=[0]
        representatives=[0]
        for start in range(1,36,3):
            if len(x)==cap:
                break
            fresh=[start,start+1,(start+2)%36]
            m=min(5,len(representatives))
            scripts=tables[law][str(m)]
            pool=list(candidates(m))
            template=scripts['first']
            for j in range(2):
                word=[]
                for t in template:
                    r,v=divmod(t,16)
                    slot=fresh[r-6] if r>=6 else representatives[r]
                    word.append(16*slot+v)
                groups={}
                for option in pool:
                    groups.setdefault(total(law,template,option),[]).append(option)
                work['scripts']+=1
                work['simulations']+=len(pool)
                work['simulated_tokens']+=len(pool)*len(template)
                work['comparisons']+=len(groups)
                price=sample(word,step=j,known=m,law=law,scale=scale,
                             candidates=len(pool),forecast=sorted(groups))
                target=sign*(price-y[0])
                picked=min(groups,key=lambda b:(abs(target-scale*b),b))
                pool=groups[picked]
                if j==0:
                    template=scripts['after'][str(picked)]
            if len(pool)!=1:
                raise ValueError('separation')
            for channel,g in zip(fresh,pool[0]):
                if channel:
                    if g==len(representatives):
                        representatives.append(channel)
                    labels.append(g)
        for w in [HIGH,[],HIGH,HIGH]:
            if len(x)<cap:
                sample(w,reference=True)
    work['records']=sum(map(len,x))
    work['actions']=work['records']+2*cap
    work['field_settings']=2*work['records']
    return dict(x=x,y=y,events=events,work=work),law,labels


def probe(ask):
    return path(ask,32)[0]


def balanced(labels):
    left=[6]*6
    result=[]
    for k in labels:
        if left[k]>0:
            left[k]-=1
            result.append(k)
        else:
            result.append(None)
    fill=iter(i for i,n in enumerate(left) for _ in range(n))
    return [next(fill) if k is None else k for k in result+[None]*(36-len(result))]


def cost(x,y,k):
    bits=[sum(1+2*abs(t%16-k).bit_length() for t in w) for w in x]
    a=sum(bits)/len(bits)
    b=sum(y)/len(y)
    sign=1 if y[0]>=0 else -1
    scale=(sum((u-a)*(v-b) for u,v in zip(bits,y))+sign)/(sum((u-a)**2 for u in bits)+1)
    return sum(((v-b)-scale*(u-a))**2 for u,v in zip(bits,y))+(scale-sign)**2


def fit(x,y):
    if len(x)!=len(y) or len(x) not in (16,32):
        raise ValueError('prefix')
    records=iter(zip(x,y))
    def replay(w):
        prior,price=next(records)
        if w!=prior:
            raise ValueError('unexpected schedule')
        return price
    data,law,labels=path(replay,len(x))
    work=data['work']
    level=0
    if law=='static':
        level=min(range(16),key=lambda k:cost(x,y,k))
        law='Level' if level else ('Raw' if y[0]>=0 else 'Reverse')
        labels=[]
        work['static_fits']=16
        work['static_tokens']=16*work['records']
    work['replayed']=work.pop('blocks')
    work['groups_estimated']=len(labels)
    return law,balanced(labels),level,work


if __name__=='__main__':
    print(json.dumps(validate(),sort_keys=True))
