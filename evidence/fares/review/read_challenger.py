"""Cross-check public prior diagnostics and exposed choices, conditional on particle scores."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,archive,clean,labels,require,sha
else:
    from read_world import HERE,archive,clean,labels,require,sha


def controls(x,y):
    routes=np.asarray(x)//4
    table=8-np.count_nonzero(routes[None]==np.r_[-1,1:24][:,None,None],axis=2)
    return np.count_nonzero(table!=np.abs(y),axis=1)


def ranges(x):
    # Extreme cases. Treat each route as isolated, or merge all routes.
    # For Issue count the first point in each greedy interval cover.
    # For Extend each boarding whose own predecessor is too old costs one.
    z=np.asarray(x)
    time=(1+z%4).cumsum(1)
    routes=z//4
    count=[]
    for together in (True,False):
        same=routes[:,:,None]==routes[:,None,:]
        if together:same[:]=True
        delta=time[:,:,None]-time[:,None,:]
        adjacent=same&(delta>0)&(delta<=3)
        extend=(~adjacent.any(2)).sum(1)
        chosen=np.ones_like(time,bool)
        for j in range(1,8):
            chosen[:,j]=~(chosen&adjacent[:,j]).any(1)
        count.append(np.array([chosen.sum(1),extend]))
    return count


def bound(x,y):
    low,high=ranges(x)
    y=np.abs(y)
    require(np.all(low<=high))
    forced=np.count_nonzero((y<low)|(y>high),axis=1)
    direct=controls(x,y)
    structural=.2*np.sum(72.**(-forced))
    simple=.4*72.**(-int(direct[0]))+(.2/23.)*np.sum(72.**(-direct[1:]))
    return direct,forced,structural/(structural+simple)


def walk(origin,trace):
    spec=origin
    spent=1
    benefit=trace[0][1]
    for t,(count,before,j,after) in enumerate(trace):
        require(before==benefit and 0<=j<count and 0<=after<=2097152)
        require(count==(241 if spec[0]>=2 else 24))
        spent+=count
        if after>=before:
            require(t+1==len(trace))
            break
        if j<24:
            spec=[int(j>0),j,[]]
        elif j==240:
            spec=[5-spec[0],0,spec[2]]
        else:
            tag=labels(spec)
            i,k=np.argwhere(np.triu(tag[:,None]!=tag,1))[j-24]
            tag[i],tag[k]=tag[k],tag[i]
            spec=[spec[0],0,sorted(np.flatnonzero(tag==h).tolist()for h in range(4))]
        benefit=after
    else:
        require(len(trace)==6)
    return spec,benefit,spent


def projection(w):
    if not w['samples']:
        require(w['peak_probability']>.99999 and not w['steps']and w['decision_ticks']==0)
        return w['medoid']
    require(w['samples']==2048 and w['risk_denominator']==2097152 and len(w['steps'])==2)
    winner=w['medoid']
    risk=w['medoid_risk']
    total=w['empirical_states']
    require(w['steps'][0][0][1]==risk)
    for s,t in zip([w['medoid'],w['peak']],w['steps'],strict=True):
        model,value,units=walk(s,t)
        total+=units
        if value<risk:winner,risk=model,value
    require(w['projected_risk']==risk and w['decision_ticks']==total*128*28)
    return winner


def candidate(root,b):
    stats=Counter()
    stamps=[]
    for t,row in zip(archive(root,'buy-'+b),archive(root,'alt-'+b),strict=True):
        require(row['sha']==t['sha'])
        for n,tag in ((16,''),(32,'-cold')):
            x,y=t['x'][:n],t['y'][:n]
            r=row['arms']['rival'+tag]
            w=r['work']
            require(w['input']==sha([x,y])==r['prefix'])
            loss,forced,upper=bound(x,y)
            require(w['control_errors']==loss.tolist()and w['forced_at_least']==forced.tolist())
            require(abs(w['structural_upper']-upper)<1.e-12 and w['skip']==(upper<1.e-5))
            require(w['control_ticks']==n*8*24 and w['bound_ticks']==n*8*4 and w['final_ticks']==n*8)
            require(abs(sum(w['mass'])-1)<4.e-12 and w['peak'][0]==np.argmax(w['mass']))
            require(w['states']==24+sum(r['kept']for r in w['runs']))
            require(len(w['runs'])==(0 if w['skip']else 6))
            require(w['support_complete']==(not w['skip']and all(r['dropped']==0 and r['depth']>=23 for r in w['runs'])))
            for j,log in enumerate(w['runs']):
                require(log['mode']==2+j%2 and log['seed']==28103+j+10*n)
                require(log['width']==24576 and sorted(log['order'])==list(range(24)))
                require(log['confirmation_orders']==n*log['kept']and log['completed_keys']==(24-log['depth'])*log['kept'])
                require(log['forced_errors']>=forced[log['mode']-2])
            for arm in ('peak','medoid'):
                v=row['arms'][arm+tag]
                require(v['s']==w[arm]and v['work']==w)
            require(projection(w)==r['s'])
            require(w['peak_errors']==np.count_nonzero(clean(w['peak'],x)!=np.abs(y)))
            require(w['errors']==np.count_nonzero(clean(r['s'],x)!=np.abs(y)))
            require(w['best']<=w['peak_errors']and w['best']<=loss.min())
            stats['fits']+=1
            stats['peak_above_bank_min']+=int(w['peak_errors']>w['best'])
            stats['skipped']+=int(w['skip'])
            stats['complete']+=int(w['support_complete'])
            stats['optimizations']+=int(bool(w['steps']))
            stats['moved']+=int(w['medoid']!=r['s'])
            stamps.append([n,t['sha'],sha(w),r['sha']])
    return dict(stats=stats,digest=sha(stamps))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps({b:candidate(a.root,b)for b in a.buyers},sort_keys=True,indent=2))
