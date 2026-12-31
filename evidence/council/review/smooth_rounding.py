"""Integer adjudication of the three differing rounded tensors."""
from collections import Counter
from fractions import Fraction
from math import prod
from pathlib import Path
import sys
import numpy as np
import torch
from council import network,smooth
from council.review import practice_read as p
if __package__:
    from . import smoothing_paths as paths
else:
    import smoothing_paths as paths


def word_terms(x,obs,policy):
    # Integer unnormalized weights, omitting a shared factor of 600^-8.
    states=[(x[0],1,())]
    for t,observed in enumerate(obs):
        now=x[t+1]
        previous=x[t]
        successors=[]
        for holder,mass,keys in states:
            opponents={holder,previous} if policy else {holder}
            opponents.discard(now)
            yes=(0 if not now or now==holder else 4 if 0 in opponents
                 else 2 if len(opponents)==1 else 3)
            hits=((now,holder,observed),) if previous==holder else (
              (now,holder,observed+2),(now,previous,observed+4))
            for actual,amount in enumerate((4-yes,yes)):
                if amount:
                    weight=mass*amount*(137 if actual==observed else 13)
                    successors.append((now if actual else holder,weight,keys+hits))
        states=successors
    terms=Counter()
    total=0
    for _,mass,keys in states:
        total+=mass
        for key in keys:
            terms[key]+=mass
    return total,terms


def exact(x,y):
    flip=p.invert(y)
    denominator=0
    table=Counter()
    for policy in (0,1):
        rec=[word_terms(w,[v^flip for v in row],policy) for w,row in zip(x,y,strict=True)]
        overall=prod(v for v,_ in rec)
        denominator+=overall
        for amount,features in rec:
            ratio=overall//amount
            for key,num in features.items():
                table[key]+=ratio*num
    return {key:Fraction(v,denominator) for key,v in table.items()}


def checked(v):
    # Verify correct rounding using distances to both adjacent float32 values.
    near=np.float32(float(v))
    dist=abs(v-Fraction(float(near)))
    for d in (-np.inf,np.inf):
        step=np.nextafter(near,np.float32(d))
        rival=abs(v-Fraction(float(step)))
        p.check(dist<rival or (dist==rival and not int(near.view('u4'))%2),'nearest')
    return near


def audit(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tape=p.archive(folder/'tapes-climb.json.gz')
    weights=p.archive(folder/'smoothed.json.gz')
    init=p.archive(folder/'theta.json.gz')
    result=[]
    for row in tape:
        if row['k']!='Appeal' or row['g'] not in (375500,375505,375507):
            continue
        h=row['g']-375500
        x,y=row['x'],row['y']
        p.check(p.digest([x,y])==row['sha'],'tape')
        full=exact(x,y)
        rounded=np.zeros((25,25,6),dtype=np.float32)
        for idx,v in full.items():
            rounded[idx]=checked(v)
        independent=paths.observations([x],[y])[0][0,0]
        p.check(np.array_equal(rounded,independent.astype(np.float32)),'exact match')
        native=smooth.soft([x],[y])[0].numpy()
        changes=np.argwhere(rounded!=native)
        p.check(np.array_equal(rounded>0,native>0),'support')
        controls=[init[h]['models'][0]]+[r for r in weights[h]['models'] if r['feature']=='soft']
        checks={}
        for snapshot in controls:
            model=network.load(snapshot['theta'])
            with torch.no_grad():
                a,b=model(torch.from_numpy(native[None]))
                c,d=model(torch.from_numpy(rounded[None]))
            r=lambda v:np.rint(np.tanh(v.numpy().astype(float)/2)*1000).astype(np.int32)
            checks[snapshot['variant']]=dict(same_logits=bool(torch.equal(a,c)),same_route=bool(torch.equal(b,d)),
                changed_margins=int((r(a)!=r(c)).sum()),changed_sign=bool((b>0)!=(d>0)))
        result.append(dict(g=row['g'],sha=row['sha'],forecasts=checks,
                           changed=[[int(i),int(j),int(t),float(native[i,j,t]),float(rounded[i,j,t])]
                                    for i,j,t in changes]))
    p.check(len(result)==3,'all rounding cases')
    return result


if __name__=='__main__':
    print(p.canonical(audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path('council'))).decode())
