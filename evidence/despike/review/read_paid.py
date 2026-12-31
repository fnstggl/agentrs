"""Check paid scores and exposed accounting at every selected endpoint."""
from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_world import HERE,archive,clean,fit,require,sha
    from .read_active import simple_errors
else:
    from read_world import HERE,archive,clean,fit,require,sha
    from read_active import simple_errors


def check(root,b):
    groups=[archive(root,z+'-'+b)for z in ('buy','base','alt','support')]
    stats=Counter()
    trace=[]
    for t,base,alt,scan in zip(*groups,strict=True):
        require(t['sha']==base['sha']==alt['sha']==scan['sha'])
        for n,end in ((16,''),(32,'-cold')):
            x,y=t['x'][:n],t['y'][:n]
            losses=simple_errors(x,y)
            a=int(losses.argmin())
            best=int(losses[a])
            for source in (base,alt,scan):
                for key,body in source['arms'].items():
                    if key.endswith('-cold')!=bool(end):
                        continue
                    label=key.removesuffix('-cold')
                    s=body['s']
                    w=body['work']
                    sign,cost=fit(clean(s,x),y)
                    loss=cost[sign]
                    if label in ('lag','old'):
                        require(s==[[0 if label=='old'else a]]and w['loss']==losses.tolist())
                        require(w['ticks']==32*4*n)
                    elif label in ('peak','rival'):
                        require(w['best_lag']==a and w['minimum']<=w['selected_error'])
                        require(w['minimum']<=best and w['control_ticks']==32*4*n)
                        require(w['verification_ticks']==4*n*w['survivors'])
                        require(abs(sum(w['masses'])-1.)<1.e-12)
                        if label=='peak':
                            require(w['peak']==s and loss==w['minimum'])
                        else:
                            require(loss==w['selected_error'] and sign==w['sign'])
                    elif label=='scan':
                        require(w['single']==losses.tolist()and w['hits']==4*n-loss)
                        require(w['proposals']==32+sum(r['partitions']+r['edits']for r in w['roots'].values()))
                        require(w['ticks']==4*n*w['proposals'] and w['polarity_scores']==2*w['proposals'])
                        require(w['shortcut']is (best<=int(.05*4*n+3*(.0475*4*n)**.5)))
                        top,bid=best,[[a]]
                        for law in ('Wide','Deep'):
                            if w['shortcut']:continue
                            rootrow=w['roots'][law]
                            require(rootrow['partitions']==(126126 if law=='Wide'else 1401400))
                            for peak in rootrow['peaks']:
                                v=peak['spec']
                                points=[r['hits'] for r in peak['path']]
                                ec=min(fit(clean(v,x),y)[1])
                                require(all(z>p for p,z in zip(points,points[1:])))
                                require(points[-1]==4*n-ec and points[0]<=rootrow['initial'])
                                stats['path_ends']+=1
                                if ec<top: top,bid=ec,v
                        require(s==bid and top==loss)
                    else:
                        forced=label in ('library','random')
                        require(w['stop']is (not forced and best*20<=12*n))
                        require(w['force']==forced and w['lag']==a and w['errors'][0]==best)
                        k=0 if w['stop']else 2*w['chains']
                        require(len(w['errors'])==k+1 and w['rates'][0]==k*w['count'])
                        ticks=4*n*(32+k+w['rates'][0])
                        if forced:
                            j=int(np.argmin([best-6]+w['errors'][1:]))
                            require(loss==w['errors'][j])
                            require((s==[[a]])==(j==0))
                        else:
                            require(w['winner']in w['subset'])
                            ticks+=len(w['subset'])*(4*n+512)
                            if 'minimum'in label:
                                require(loss==min(w['errors'])and s==w['minimum'])
                            else:
                                require(loss==w['errors'][w['winner']])
                        require(w['ticks']==ticks)
                    stats['endpoints']+=1
                    stats['ties']+=int(cost[0]==cost[1])
                    trace.append([t['sha'],key,cost,sign,body['sha']])
    return dict(stats=stats,digest=sha(trace))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps({b:check(a.root,b)for b in a.buyers},sort_keys=True,indent=2))
