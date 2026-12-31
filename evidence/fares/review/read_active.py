"""Check every Active menu and forecast before receiving the next batch."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,OPEN,archive,require,sha
    from .read_tape import verify
    from .read_pool import rebuild,posterior,outputs
else:
    from read_world import HERE,OPEN,archive,require,sha
    from read_tape import verify
    from read_pool import rebuild,posterior,outputs


def menu(g):
    rows=g.integers(96,size=(48,8)).tolist()
    instructions=[('abcdcdee',[4,1]*4,36),('abcbdbdb',[2]*8,36),
                  ('abcadbca',[1,2,1,1,1,1,2,1],36),('abcabcde',[1,1,1,2,1,1,2,2],36),
                  ('abcabdca',[1,1,2,1,1,1,1,1],48)]
    for pattern,delay,repeat in instructions:
        for _ in range(repeat):
            route=dict(zip('abcde',g.permutation(24)[:5],strict=True))
            rows.append([4*route[c]+j-1 for c,j in zip(pattern,delay,strict=True)])
    return np.asarray(rows,'u1')


def audit(root):
    stats=Counter()
    entries=[]
    for t in archive(root,'buy-active'):
        verify(t,'active')
        x,y=t['x'],t['y']
        require(x[:3]==OPEN+[[1]*8] and len(t['work'])==8)
        for k in range(3):
            require(t['events'][k]['forecast']==(-8 if sum(y[:k])<0 else 8))
        rng=np.random.default_rng(63188)
        for n,work in zip([3,*range(4,32,4)],t['work'],strict=True):
            m,e,log=rebuild(x[:n],y[:n],24,640,0,63187,True)
            idx,p=posterior(m,e,1.25)
            p=.75*p+.25/len(p)
            words=menu(rng)
            bills=outputs(m[idx],words)
            i,j=np.triu_indices(len(p),1)
            split=bills[i]!=bills[j]
            log.update(step=n,members=idx,mass=p.tolist(),menu=sha(words.tobytes()),
                      predictions=sha(bills.tobytes()),comparisons=split.size,forecast_ticks=8*bills.size)
            require(log==work,'committee')
            mass=np.zeros((len(words),9))
            for price,w in zip(bills,p,strict=True):mass[np.arange(len(price)),price]+=w
            require(np.max(abs(mass.sum(1)-1))<1.e-12)
            prob=.0125+.8875*mass
            entropy=-(prob*np.log(prob)).sum(1)
            weight=p[i]*p[j]
            require(np.max(abs(2*(weight@split)-(1-(mass*mass).sum(1))))<1.e-12)
            chosen=[]
            for k in range(n,n+(1 if n==3 else 4)):
                gain=entropy+5*(weight@split)
                gain[chosen]=-np.inf
                pick=int(gain.argmax())
                z=t['events'][k]
                require(z['index']==pick and x[k]==words[pick].tolist())
                require(z['magnitude']==prob[pick].tolist() and z['gain']==entropy[pick] and z['utility']==gain[pick])
                require(z['forecast']==int(prob[pick].argmax())*(-1 if min(y[:n])<0 else 1))
                stats['ties']+=int(np.count_nonzero(gain==gain[pick])>1)
                weight[split[:,pick]]*=.05
                chosen.append(pick)
            stats['choices']+=len(chosen)
            stats['menus']+=1
            stats['trials']+=log['rates'][0]
            stats['comparisons']+=log['comparisons']
            stats['forecast_ticks']+=log['forecast_ticks']
            stats['recorded_ticks']+=log['ticks']
            stats['excess_ticks']+=48*8*n
        entries.append([t['sha'],sha(t['work']),sha(t['events'])])
    return dict(stats=stats,digest=sha(entries))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
