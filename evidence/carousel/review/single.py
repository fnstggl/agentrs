"""Single-command information buyer. No installation keys or hidden inputs."""
from hashlib import sha256
from itertools import product
import json
from math import prod
import numpy as np

NAMES=('Keep','Code','Direct','Yield','Dwell')
COLUMN_COUNT=729
PRIOR_COUNT=COLUMN_COUNT**7


def seal(v):
    if not isinstance(v,bytes):
        v=json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return sha256(v).hexdigest()


def pulses():
    """All nonempty binary patterns on one active command. Remove exact aliases."""
    cols=np.array(list(product((-1,0,1),repeat=6)),dtype='i2')
    start=np.broadcast_to(2*np.arange(6),(len(cols),6))
    masks=[]
    measurements=[]
    sites=np.arange(13)
    for ticks in product((0,1),repeat=5):
        if not any(ticks):
            continue
        positions=[]
        for mode in (0,1,2):
            here=start
            held=np.zeros_like(here,dtype=bool)
            for time in ticks:
                after=(here+time*cols*(~held))%13
                if mode:
                    same=(after[:,:,None]==after[:,None,:]).sum(2)>1
                    if mode==2:
                        held=same&~held
                    else:
                        after=np.where(same,here,after)
                here=after
            hits=((here[None]-sites[:,None,None])%13<4).sum(axis=2)
            positions.append(hits)
        measurements.append(np.stack(positions,axis=1))
        masks.extend([list(ticks)+[int(p)] for p in sites])
    allrows=np.vstack(measurements).astype('u1')
    keep=np.unique(allrows.reshape(len(allrows),-1),axis=0,return_index=True)[1]
    keep.sort()
    data=np.ascontiguousarray(allrows[keep].transpose(1,2,0))
    return [masks[i] for i in keep],data


def census(arr):
    rows,tests=arr.shape
    return np.bincount((arr+7*np.arange(tests)[None]).ravel(),minlength=7*tests).reshape(tests,7)


def score(counts,hist,constant,offset,compatible):
    # Structural prior weight one per mode. A consistent control has fixed
    # display while each structural display has prior probability 1/7.
    mass=[7*PRIOR_COUNT*int(offset==j and compatible) for j in range(2)]
    mass.extend(prod(map(int,row)) for row in counts)
    normal=sum(mass)
    if normal==0:
        raise ValueError('no compatible hypotheses')
    weights=[w/normal for w in mass]
    p=np.zeros_like(hist[0],dtype=float)
    if mass[0]+mass[1]:
        p+=np.eye(7)[constant]*(weights[0]+weights[1])
    for law in range(3):
        if mass[law+2]:
            p+=hist[law]*(weights[law+2]/counts[law])[:,None,None]
    h=-(p*np.log2(np.where(p>0,p,1.))).sum(-1)
    return np.rint(h*1.e10).astype('i8'),p,mass


def buyer(ask):
    probes,bank=pulses()
    x=[]
    y=[]
    events=[]
    def pay(word,rec):
        rec.update(order=len(x),prefix=seal([x,y,word]))
        events.append(rec)
        v=int(ask(word[:]))
        if not 0<=v<7:
            raise ValueError('display')
        x.append(word)
        y.append(v)
        return v

    offset=(pay([0]*6,dict(opening=True))-2)%7
    if pay([0]*5+[9],dict(opening=True))!=(offset+1)%7:
        raise ValueError('opening mismatch')

    q=len(probes)
    # The first and last column IDs are all -1 and +1 respectively.
    fixed=bank[0,[728,0,728,0,728,0,364]]
    support=np.ones((3,7,COLUMN_COUNT),dtype=bool)
    hist=np.repeat(np.stack([census(t) for t in bank])[:,None],7,axis=1)
    compatible=True
    seen=np.zeros((7,q),bool)
    totals=3*COLUMN_COUNT
    for _ in range(30):
        sizes=support.sum(2)
        ranks,p,mass=score(sizes,hist,fixed,offset,compatible)
        ranks[seen]=-1
        pos=int(ranks.argmax())
        column,key=divmod(pos,q)
        seen[column,key]=True
        mask=probes[key]
        word=[a*(column+1) for a in mask[:5]]+[mask[5]]
        planned=dict(column=column+1,probe=key,entropy_units=int(ranks[column,key]),
                     ties=int((ranks==ranks[column,key]).sum()),
                     sizes=sizes.tolist(),mass=mass,display=np.roll(p[column,key],offset).tolist(),
                     order_scores=seal(ranks.astype('<i8').tobytes()))
        reply=(pay(word,planned)-offset)%7
        compatible=compatible and int(fixed[column,key])==reply
        support[:,column]&=(bank[:,:,key]==reply)
        for a in range(3):
            active=bank[a,support[a,column]]
            hist[a,column]=census(active)
            totals+=len(active)
    sizes=support.sum(2)
    post=[7*PRIOR_COUNT*int(offset==j and compatible) for j in range(2)]
    post.extend(prod(map(int,row)) for row in sizes)
    if not sum(post):
        raise ValueError('final observation incompatible')
    return dict(x=x,y=y,events=events,work=dict(
        bank=seal(bank.tobytes()),readings=32,orders=32,actions=256,commands=160,sensors=32,
        bases=COLUMN_COUNT*3*31,ticks=5*COLUMN_COUNT*3*31,
        candidates=q,eligible_scores=30*7*q-435,total_scores=30*7*q,
        histogram_cells=totals*q,order=list(NAMES),final_mass=post,final_sizes=sizes.tolist(),
        support=seal(support.tobytes())))
