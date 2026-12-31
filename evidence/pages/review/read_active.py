"""Active menu and selection reconstruction with the independent exchange kernel."""
from collections import Counter
import argparse
from pathlib import Path
import json
import numpy as np
if __package__:
    from .read_world import HERE,OPEN,archive,require,sha
    from .read_tape import pair,verify
    from .read_pool import rebuild,collapse,outputs
else:
    from read_world import HERE,OPEN,archive,require,sha
    from read_tape import pair,verify
    from read_pool import rebuild,collapse,outputs


def menu(r):
    x=r.integers(224,size=(48,6)).tolist()
    special=[]
    for j in range(96):
        z=r.choice(28,size=6,replace=False).tolist()
        x.append([8*v+7*(k%2) for k,v in enumerate(z)])
        if j<32:
            special.append(pair(*z[:2]))
    return np.array(x+special,'i8')


def run(root):
    stats=Counter()
    refs=[]
    ties=[]
    for t in archive(root,'buy-active'):
        verify(t,'active')
        r=np.random.default_rng(33088)
        a,b,c,d=r.choice(28,size=4,replace=False).tolist()
        require(t['x'][:4]==OPEN+[pair(a,b),pair(c,d)])
        require(all(e['forecast']==[.5]*6 for e in t['events'][:4]))
        require(len(t['work'])==7)
        for n,w in zip(range(4,32,4),t['work'],strict=True):
            bank,cost,flip,bill=rebuild(t['x'][:n],t['y'][:n],24,640,0,33087,True)
            indices,sign,weights=collapse(bank,cost,flip,2.)
            p=.75*weights+.25/len(indices)
            x=menu(r)
            z=outputs(bank[indices],x)^sign[:,None,None]
            word=np.packbits(z,axis=2)[:,:,0]
            i,j=np.triu_indices(len(p),1)
            disagree=word[i]!=word[j]
            bill.update(step=n,members=indices,flip=sign.tolist(),menu=sha(x.tobytes()),
                        predictions=sha(word.tobytes()),comparisons=len(i)*len(x),
                        forecast_ticks=z.size+6*n*len(indices))
            require(w==bill)
            masses=p[i]*p[j]
            # Compute using counts of the opposite outcome, independent summation.
            probability=1-(.05+.9*(p@(1-z).reshape(len(p),-1))).reshape(len(x),6)
            entropy=-(probability*np.log(probability)+(1-probability)*np.log(1-probability)).sum(1)
            used=[]
            for k in range(n,n+4):
                event=t['events'][k]
                pos=event['index']
                require(0<=pos<len(x)and pos not in used and t['x'][k]==x[pos].tolist())
                require(np.max(np.abs(event['forecast']-probability[pos]))<1.e-13)
                value=entropy+5*(masses@disagree)
                value[used]=-np.inf
                require(abs(event['gain']-entropy[pos])<1.e-12)
                require(abs(event['utility']-value[pos])<1.e-12 and value.max()-value[pos]<1.e-12)
                exact=.05+.9*np.einsum('i,ijk->jk',p,z)
                part=-(exact*np.log(exact)+(1-exact)*np.log(1-exact)).sum(1)
                order=part+5*(masses@disagree)
                order[used]=-np.inf
                require(event['forecast']==exact[pos].tolist()and event['gain']==part[pos])
                require(int(order.argmax())==pos and order[pos]==event['utility'])
                if int(value.argmax())!=pos:
                    ties.append([t['g'],t['k'],k,pos,int(value.argmax()),float(value.max()-value[pos])])
                masses[disagree[:,pos]]*=.05
                used.append(pos)
                stats['choices']+=1
                stats['ties']+=int(np.count_nonzero(order==order[pos])>1)
            stats['menus']+=1
            stats['trials']+=bill['rates'][0]
            stats['accepted']+=bill['rates'][4]
            stats['members']+=len(p)
        refs.append([t['sha'],sha(t['events']),sha(t['work'])])
    return dict(stats=stats,digest=sha(refs),sensitive=ties)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(run(p.parse_args().root),sort_keys=True,indent=2))
