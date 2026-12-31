"""Check first divergence and cost of the corrected one-type policy."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
if __package__:
    from . import read_math as m,read_active as a
else:
    import read_math as m,read_active as a
check=m.check


def run(root):
    old,new=(m.read(root,'buy-'+name) for name in ('active','corrected'))
    order,hist,counts=Counter(),Counter(),Counter()
    control=Counter()
    for t,u in zip(old,new,strict=True):
        check(t['k']==u['k'] and t['g']==u['g'],'source')
        j=next((i for i in range(32) if t['x'][i]!=u['x'][i]),32)
        order[str(j+1) if j<32 else 'none']+=1
        check(t['x'][:j]==u['x'][:j] and t['y'][:j]==u['y'][:j],'prefix')
        a0,a1=t['events'],u['events']
        check(all(e['script']==0 for e in a0[2:]),'old direction')
        hist.update(str(e['script']) for e in a1[2:])
        if j<32:
            check(j>=2,'mandatory')
            stats=a.sufficient(t['x'][:j],t['y'][:j])
            _,w=a.posterior(stats,j)
            keys=a.SITES[~np.isin(a.SITES,stats[-1])] if j<15 else a.SITES
            original,corrected=a.estimate(w[keys-1])
            for tape,table in zip((t,u),(original,corrected)):
                k=tape['x'][j][0]//2
                s=tape['events'][j]['script']
                i=np.flatnonzero(keys==k)[0]
                scores=table@np.array([1.,.35,2.])
                check(tape['x'][j]==a.tokens(s,k) and np.max(scores)-scores[s,i]<5e-12,
                       'first choice')
            diff=a1[j]['value']-a0[j]['value']
            counts.update(first_order_changes=1,first_also_changes_site=int(t['x'][j][0]//2!=u['x'][j][0]//2),
                          first_strict_by_1e_9=int(diff>1e-9))
        check(t['moves']==u['moves']==448 and t['fields']==u['fields']==768
              and t['replies']==u['replies']==384,'charges')
        for key in ('candidate_orders','future_checks','polls','branches'):
            check(t['work'][key]==u['work'][key],'work parity')
            control[key]+=t['work'][key]
    return dict(first=order,corrected_scripts=hist,summary=counts,charges_per_schedule=control)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.pack(run(p.parse_args().root)).decode())
