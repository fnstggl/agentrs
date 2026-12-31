"""Read paid tapes, fixed schedule decisions and diagnostic comparisons."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import FIRST,HERE,KINDS,OPEN,archive,clean,displayed,eligible,labels,noise,require,scalar,sha,world
else:
    from read_world import FIRST,HERE,KINDS,OPEN,archive,clean,displayed,eligible,labels,noise,require,scalar,sha,world


FIXED=('plain','pairs','star')
PRICES=dict(moves=832,resets=32,routes=256,delays=256,commits=256,reads=32,replies=32,extra_moves=0)


def fixed(g,b):
    seed=[61211,FIXED.index(b),g-FIRST]
    r=np.random.default_rng(seed)
    if b=='plain':return OPEN+r.integers(96,size=(30,8)).tolist(),seed
    instructions={
        'pairs':('abcdcdee',[4,1]*4),
        'star': ('abcbdbdb',[2]*8),
        'wide': ('abcabcde',[1,1,1,2,1,1,2,2]),
        'dense':('abcadbca',[1,2,1,1,1,1,2,1])}
    rows=OPEN+[[1]*8]
    for j in range(29):
        label='pairs'if b=='pairs'else ('star','wide','star','dense')[j%4]
        keys=dict(zip('abcde',r.permutation(24).tolist()[:5],strict=True))
        pattern,d=instructions[label]
        rows.append([4*keys[k]+h-1 for k,h in zip(pattern,d,strict=True)])
    return rows,seed


def legal(t):
    x,y=t['x'],t['y']
    require(type(x)is type(y)is list and x[:2]==OPEN)
    require(len(x)==len(y)==len(t['events'])==32)
    for w in x:
        require(type(w)is list and len(w)==8 and all(type(v)is int and 0<=v<96 for v in w))
    require(all(type(j)is int and abs(j)<=8 for j in y))
    require(t['sha']==sha([x,y]))
    seals=[sha([x[:i],y[:i],w])for i,w in enumerate(x)]
    require(t['seals']==seals)
    for i,e in enumerate(t['events']):
        require(type(e['n'])is int and e['n']==i and e['before']==seals[i]and 'forecast'in e)
    require(all(type(t[k])is int and t[k]==v for k,v in PRICES.items()))
    require(eligible(t['cost'])is t['ok'])
    eligible(t['replay'])


def fixed_events(t):
    balance=np.r_[0,np.cumsum(t['y'])[:-1]]
    return [dict(n=i,before=t['seals'][i],forecast=(-8 if n<0 else 8),balance=int(n))
            for i,n in enumerate(balance)]


def verify(t,b):
    legal(t)
    if b in FIXED:
        require((t['x'],t['stream'])==fixed(t['g'],b),'fixed')
        require(t['events']==fixed_events(t),'forecasts')
    s,f=world(t['g'],t['k'])
    x=t['x']
    z=clean(s,x)
    require(z.tolist()==[scalar(s,w)for w in x])
    require(displayed(t['g'],s,f,x).tolist()==t['y'],'response')
    if s[0]>1 and b in FIXED[1:]:
        require(z[:3].tolist()==[8,4,(4 if s[0]==2 else 1)])
        assignments=labels(s)
        for j,word in enumerate(x[3:],3):
            a,c,d,e=assignments[np.array(word[:4])//4].tolist()
            if b=='pairs':
                require(z[j]==7-int(a==c)-2*int(d==e))
            elif (j-3)%2==0 and s[0]==3:
                p=assignments[word[4]//4]
                require(z[j]==8-int(a==c)-2*int(d==c)-4*int(p==c))
    return s,f


def run(root,b):
    stats=Counter()
    refs=[]
    law=[]
    for t in archive(root,'buy-'+b):
        g,k=t['g'],t['k']
        s,f=verify(t,b)
        clean_y=f*clean(s,t['x'])
        for key in PRICES:stats[key]+=t[key]
        stats['changed']+=int(np.count_nonzero(clean_y!=t['y']))
        stats['eligible']+=int(t['ok'])
        stats['replay_miss']+=int(not eligible(t['replay']))
        stats['zero']+=t['y'].count(0)
        stats['max_cpu']=max(stats['max_cpu'],t['cost']['cpu'])
        stats['max_kib']=max(stats['max_kib'],t['cost']['kib'])
        if b in FIXED:
            stats['forecast_exact']+=sum(ev['forecast']==y for ev,y in zip(t['events'],t['y'],strict=True))
        if k in KINDS[:3]:
            routes=np.asarray(t['x'])//4
            allraw=(routes[None,:,:]!=np.r_[-1,1:24][:,None,None]).sum(2)
            idx=s[1]
            require(np.array_equal(allraw[idx]*f,clean_y))
            for n in (16,32):
                ties=(allraw[:,:n]==allraw[idx,:n]).all(1)
                stats[k+'_clean_peers_'+str(n)]+=int(ties.sum()-1)
        if s[0]>=2:
            other=clean([5-s[0],0,s[2]],t['x'])
            idx=np.flatnonzero(other*f!=clean_y)
            if b=='pairs':require(idx.tolist()==[2])
            law.append([g,k,len(idx[idx<16]),len(idx),int(np.count_nonzero(noise(g)[idx]))])
        refs.append([g,k,t['sha'],sha(t['events']),sha(clean_y.tolist())])
    return dict(stats=stats,digest=sha(refs),law=law)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({b:run(a.root,b)for b in a.buyers},sort_keys=True,indent=2))
