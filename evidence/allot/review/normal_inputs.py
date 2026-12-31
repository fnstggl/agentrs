"""Reconstruct archived small-catalog observations and direct tally features."""
from collections import Counter
from hashlib import sha256
from itertools import groupby,product,permutations
import gzip
import io
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

NAMES=('ids','prob','questions','answers')
RULES=[[1,1,1,0,1],[1,1,2,1,2]]
FLAGS=np.array(list(product((0,1),repeat=3)),dtype=int)


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(v):
    return sha256(v).hexdigest()


def plain(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def design(index):
    r=Random(6252301+index)
    x=[[[],[]],[[0],[0]]]
    if index%10:
        for _ in range(22):
            same=[r.randrange(256)]*6
            types=r.sample(range(256),3)
            lengths=r.sample((1,2,3),3)
            different=sum(([v]*h for v,h in zip(types,lengths)),[])
            x.append([same,different] if r.getrandbits(1) else [different,same])
        x.extend([[r.randrange(256)]*6,[r.randrange(256)]*6] for _ in range(8))
        return 'weights',x
    catalog=[r.sample(range(256),k) for k in (3,4)]
    x.extend([[i]*3,[j]*3] for i,j in product(*catalog))
    x.extend([[r.choice(side) for _ in range(r.randint(1,6))] for side in catalog] for _ in range(18))
    return 'cell',x


def projection(r):
    selected=r.sample(range(8),r.randrange(2,7))
    axis=[0]*8
    for j in selected:
        axis[j]=r.choice((-1,1))*r.randrange(1,65)
    # Signed byte scores calculated by removing each lowest set bit.
    tab=[-sum(axis)]
    for item in range(1,256):
        bit=item&-item
        tab.append(tab[item-bit]+2*axis[bit.bit_length()-1])
    return len(selected),tab


def total(law,word,a,b):
    req,slots=word
    if law==1:
        at=0
        for t in slots:
            if at<len(req) and b[t]>=a[req[at]]:
                at+=1
        return at
    # Longest ordered assignment by a full row update.
    before=[0]*(1+len(slots))
    for r in req:
        row=[0]
        for j,t in enumerate(slots):
            row.append(max(row[-1],before[j+1],before[j]+int(a[r]<=b[t])))
        before=row
    return before[-1]


def recorded(index):
    label,x=design(index)
    r=Random(index+3820501)
    da,a=projection(r)
    db,b=projection(r)
    law=r.choice((1,0))
    sign=r.choice((-1,1))
    offset,scale=r.uniform(6,10),r.uniform(2,3)
    meter=Random(5320601+index)
    counts=[total(law,q,a,b) for q in x]
    y=[sign*(offset+scale*c)+meter.gauss(0,.18) for c in counts]
    return [label,x,y],(law,sign,da,db,counts)


def stored(folder,receipt,path,blob,field):
    check(receipt['sha']==digest(blob) and len(blob)==receipt['size'],'archive digest '+str(path))
    if folder:
        meta,payload=(folder/path).read_bytes().split(b'\n',1)
        check(meta==plain(receipt),'metadata')
        if field=='practice':
            check(len(payload)==receipt['local'],'compressed size')
            payload=gzip.decompress(payload)
        check(payload==blob,'local bytes')


def table(column,lengths):
    # Flexible accepts the weighted sum. A blocked Queue stops at the
    # first failure if slots are identical. Repeated requests remove blocking.
    fractions=FLAGS[:,:len(lengths)]
    simple=fractions@lengths
    queue=np.cumprod(fractions,axis=1)@lengths if column else simple
    return np.stack((simple,queue))


def grid(rule,mask):
    before=[0]*9
    for line in zip(*mask):
        after=[0]
        for j,b in enumerate(line):
            inputs=(b,before[j]!=before[j+1],after[j]!=before[j],before[j]==j)
            step=sum(w*v for w,v in zip(rule[:4],inputs))>=rule[4]
            after.append(before[j]+int(step))
        before=after
    return before[8]


def verify_rules(root):
    discovery=json.loads((root/'discovery.json').read_bytes())
    for level in (100,1000,10000):
        check(discovery['results'][str(level)]['trained']['rules']==RULES,'induced rules')
    checks=0
    for column in (False,True):
        for sizes in [(1,),*permutations((1,2,3))]:
            targets=table(column,sizes)
            n=sum(sizes)
            for i,bits in enumerate(FLAGS):
                values=np.repeat(bits[:len(sizes)],sizes)
                mask=np.zeros((8,n),int)
                mask[:n]=values[:,None] if column else values[None,:]
                for j,rule in enumerate(RULES):
                    check(grid(rule,mask)==targets[j,i],'padded recurrence')
                    checks+=1
    return checks


def comparisons(x):
    ids=[]; tables=[]
    for req,slots in x[1:24]:
        col=len(set(slots))==1
        check(col or len(set(req))==1,'fixed side')
        chunks=[(255-i+256*j,sum(1 for _ in v)) for (i,j),v in groupby(zip(req,slots))]
        codes,sizes=zip(*chunks)
        check(len(set(codes))==len(codes) and sorted(sizes) in ([1],[1,2,3]),'comparison runs')
        ids.append(list(codes)+[codes[-1]]*(3-len(codes)))
        tables.append(table(col,sizes))
    q=[]
    for a,b in x[24:]:
        check(len(a)==len(b)==6 and len(set(a))==len(set(b))==1,'future homogeneity')
        q.append(255-a[0]+256*b[0])
    return ids,tables,q


def rates(values):
    s=np.linspace(2.,3.,101)
    choices=np.clip(np.rint((values[:,None,:]-values[:,None,:1])/s[None,:,None]),0.,6.)
    choices[:,:,1]=np.minimum(1.,choices[:,:,1])
    errors=values[:,None,:]-choices*s[None,:,None]
    best=np.argmin(np.var(errors,axis=-1),axis=1)
    units=choices[np.arange(len(best)),best]
    slope=[]
    offset=[]
    for counts,y in zip(units,values):
        x=counts-counts.mean()
        b=(x@(y-y.mean())+.25)/(x@x+.1)
        offset.append(y.mean()-counts.mean()*b)
        slope.append(max(2.,min(3.,b)))
    return np.array(offset),np.array(slope),units


def encode(rows):
    ids,tables,q=map(np.asarray,zip(*(comparisons(x) for _,x,y in rows)))
    y=np.asarray([r[-1] for r in rows])
    oriented=np.where(y[:,:1]>=0,1.,-1.)*y[:,:24]
    a,b,units=rates(oriented)
    errors=oriented[:,1:,None,None]-a[:,None,None,None]-b[:,None,None,None]*tables
    likelihood=np.exp(np.maximum(-48.,-.5*(errors/.28)**2))
    votes=np.zeros((len(rows),2))
    for step in range(23):
        votes+=np.log(likelihood[:,step].mean(-1))
    winner=(votes[:,1]>votes[:,0]).astype(int)
    selected=likelihood[np.arange(len(rows)),:,winner]
    probabilities=selected/selected.sum(-1,keepdims=True)
    answers=np.abs(y[:,24:])-np.abs(y[:,:1])>6
    arrays=(ids.astype(np.int32),probabilities.astype(np.float32),q.astype(np.int32),answers.astype(np.float32))
    return arrays,winner,units,int((votes[:,1]==votes[:,0]).sum())


def block_summary(prefix,encoded,worlds,s):
    (ids,prob,q,y),winner,units,ties=encoded
    first=np.asarray([v[0] for v in worlds])
    truth=np.asarray([v[-1] for v in worlds])
    check(np.allclose(prob.sum(-1),1.,atol=1.e-6),'normalization')
    check(np.array_equal(y*6,truth[:,24:]),'measured future bits')
    expected=np.all(ids[:,0]==255)
    check(expected and np.all(np.ptp(prob[:,0].reshape(-1,2,4),axis=2)==0),'opening aliases')
    c=s[prefix]
    c.update(weight_rows=len(ids),estimated_queue=int(winner.sum()),true_queue=int(first.sum()),
             rule_correct=int((winner==first).sum()),score_ties=ties,price_cells=units.size,
             price_count_errors=int((truth[:,:24]!=units).sum()),paid_positive=int(y.sum()),
             reserved=y.size,informative_inputs=len(ids)*(22*3+1))
    for item,questions in zip(ids,q):
        used=set(item.ravel())
        c['reserved_repeated_in_support']+=sum(v in used for v in questions)
        c['duplicate_reserved']+=len(questions)-len(set(questions))
    for law,sign,da,db,_ in worlds:
        c['request_axes_'+str(da)]+=1
        c['slot_axes_'+str(db)]+=1
        c['negative']+=sign==-1


def load(root,folder=None):
    paid=json.loads((root/'practice.json').read_bytes())
    features=json.loads((root/'features.json').read_bytes())
    check([x['start'] for x in paid]==list(range(0,10500,100)),'practice blocks')
    check([x['start'] for x in features]==list(range(0,10500,500)),'feature blocks')
    stats={'train':Counter(),'held':Counter()}
    results=[]
    for info in features:
        start=info['start']
        key='train' if start<10000 else 'held'
        rows=[]; worlds=[]
        for i in range(start,start+500,100):
            receipt=paid[i//100]
            data=[recorded(j) for j in range(i,i+100)]
            block=[item for item,_ in data]
            stored(folder,receipt,Path('practice')/f'{i}.gz',plain(block),'practice')
            actions=sum(len(a)+len(b)+1 for _,x,y in block for a,b in x)
            check(actions==receipt['actions'],'action charges')
            stats[key].update(episodes=100,cell_rows=10,readings=3200,resets=3200,actions=actions)
            for item,truth in data:
                if item[0]=='weights':
                    rows.append(item)
                    worlds.append(truth)
        result=encode(rows)
        block_summary(key,result,worlds,stats)
        out=io.BytesIO()
        np.savez_compressed(out,**dict(zip(NAMES,result[0])))
        stored(folder,info,Path('prices')/f'{start}.npz',out.getvalue(),'feature')
        results.append(result[0])
    arrays=tuple(np.concatenate(col) for col in zip(*results))
    identities={k:digest(v.tobytes()) for k,v in zip(NAMES,arrays)}
    summary=dict(practice=digest(plain(paid)),features=digest(plain(features)),arrays=identities,
                 usage=stats,rule_checks=verify_rules(root),
                 recorded_practice_cpu=sum(e['cost']['cpu'] for e in paid),
                 recorded_feature_cpu=sum(e['cost']['cpu'] for e in features))
    return summary,arrays


if __name__=='__main__':
    print(plain(load(*map(Path,sys.argv[1:]))[0]).decode())
