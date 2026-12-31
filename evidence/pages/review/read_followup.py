"""Read the Distinct follow-up reach diagnostics and the surviving twin obstruction."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,archive,clean,eligible,require,sha,targets,world
    from .read_pool import collapse,outputs,rebuild,unpack
    from .read_twin import bound,initial
else:
    from read_world import HERE,archive,clean,eligible,require,sha,targets,world
    from read_pool import collapse,outputs,rebuild,unpack
    from read_twin import bound,initial


def audit(root):
    data=archive(root,'buy-distinct')
    base=archive(root,'base-distinct')
    grades=archive(root,'grade-base-distinct')
    alt=archive(root,'alt-distinct')
    saved=archive(root,'reach-distinct')
    prev={}
    stats=Counter()
    pairs=[]
    receipt=[]
    for t,a,b,g,z in zip(data,base,alt,grades,saved,strict=True):
        require(t['sha']==a['sha']==b['sha']==g['sha']==z['sha'])
        index,k=t['g'],t['k']
        spec,reverse=world(index,k)
        stream,gold,_=targets(index,spec,reverse)
        expected=set()
        for mode,label in enumerate(('consensus','whole')):
            for n in (16,32):
                x,y=t['x'][:n],t['y'][:n]
                key=label+('-cold' if n==32 else '')
                expected.add(key)
                row=z['checks'][key]
                eligible(row['cost'])
                w=a['arms'][key]['work']
                m,d,f,c=rebuild(x,y,(48,80)[mode],(1536,3072)[mode],mode,33082+mode,False)
                loc,sign,_=collapse(m,d,f,.8)
                pos=loc.index(w['winner'])
                candidates=m[loc]
                descriptions=[unpack(u)for u in candidates]
                exact=[j for j,s in enumerate(descriptions)if s==spec]
                similar=[j for j,s in enumerate(descriptions)if s[2]==spec[2]]if spec[0]>=2 else exact
                raw=outputs(candidates,np.vstack(stream))[:,:,1:].reshape(len(loc),-1)
                paid=clean(spec,x)
                miss=int(np.count_nonzero(paid!=y))
                hit=np.count_nonzero((raw^sign[:,None])==gold,axis=1)
                low=int(hit[d[loc]==d[loc].min()].max())
                record=dict(bank=c['proposals'],unique=len(loc),loss=d[loc].tolist(),truth=min(miss,6*n-miss),
                            exact=exact,group=similar,index=pos,hits=hit.tolist(),position=sign.tolist(),
                            minimum=low,actual=int(hit[pos]),upper=int(max(hit.max(),gold.size-hit.min())),
                            attainable=int(hit.max()),clean=sha(np.packbits(raw).tobytes()),
                            ticks=int(raw.size+paid.size))
                require(record=={k:v for k,v in row.items()if k!='cost'})
                require(record['actual']==g['arms'][key][str(n)]['hits'])
                receipt.append([t['sha'],key,sha(record)])
                stats['banks']+=1
                stats['members']+=len(loc)
                stats['ticks']+=record['ticks']
                stats['exact']+=int(bool(exact))
                stats['attained']+=int(hit[pos]==hit.max())
        require(set(z['checks'])==expected)
        if k in ('Neighbor','Header'):
            twin={label:v['sha']for r in [a,b]for label,v in r['arms'].items()if not label.endswith('-cold')}
            if k=='Neighbor':
                prev[index]=(t,gold,twin)
            else:
                u,other,pair=prev[index]
                cb=initial(u['y'],t['y'])
                act=initial(u['x'],t['x'])
                common=u['x'][:16]==t['x'][:16] and u['y'][:16]==t['y'][:16]
                upper=2*len(gold)
                if common:
                    require(twin==pair)
                    _,upper=bound(gold,other)
                pairs.append([index,cb,act,upper])
    return dict(stats=stats,digest=sha(receipt),common_or_free=pairs,
                mean_upper=sum(p[-1]for p in pairs)/(2*len(pairs)*5888))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
