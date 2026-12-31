"""Diagnostic only. Compare original reversible outcomes with preserving exact paid ties."""
from collections import Counter,defaultdict
from math import fsum
import json,time
import numpy as np
if __package__:
    from .check_walk import BUYERS,METHODS,W,P,many,score_losses
else:
    from check_walk import BUYERS,METHODS,W,P,many,score_losses


def main():
    t0=time.process_time()
    counts=Counter()
    per=defaultdict(Counter)
    effects=defaultdict(list)
    examples=[]
    largest=0.
    for b in BUYERS:
        stages=[W.archive(W.HERE,x+'-'+b) for x in ('buy','base','grade-base','walk','grade-walk')]
        for t,base,old,w,grades in zip(*stages,strict=True):
            for cap,tag in ((16,''),(32,'-cold')):
                s=base['arms']['reheat-minimum'+tag]
                if s['s'][0]<2:
                    continue
                x,y=t['x'][:cap],np.array(t['y'][:cap])
                baseline=old['arms']['reheat-minimum'+tag][str(cap)]
                for m in METHODS:
                    a=w['arms'][m+tag]
                    q=grades['arms'][m+tag][str(cap)]
                    pair=np.stack([P.array(z['s']) for z in (s,a)])
                    z=many(pair,x)
                    changed=s['s']!=a['s']
                    equal=np.array_equal(z[0],z[1])
                    loss=score_losses(pair,x,y)
                    delta=loss[0]-loss[1]
                    assigned=a['work']['log'][a['work']['selection']][0]
                    largest=max(largest,abs(assigned-loss[1]))
                    diff=q['q']-baseline['q']
                    if equal:
                        assert delta==0 and q['head']==baseline['head']
                    counts.update(decisions=1,changed=int(changed),paid_tie_change=int(changed and equal),
                                  tie_forecast=int(equal and q['features']!=baseline['features']),
                                  tie_better=int(equal and diff>0),tie_worse=int(equal and diff<0),
                                  improvement=int(delta>1.e-7),strict_worse=int(delta< -1.e-7))
                    per[m].update(changed=int(changed),tie_change=int(changed and equal),
                                  strict=int(delta>1.e-7),tied_changed_forecast=int(equal and q['features']!=baseline['features']))
                    effects[t['k'],cap,m].append((diff,0. if equal else diff))
                    if changed and equal:
                        examples.append((abs(diff),[b,t['g'],t['k'],m,cap,diff]))
    assert all(len(v)==40 for v in effects.values())
    result={f'{k}/{n}/{m}':[100*fsum(a)/40 for a in zip(*v)] for (k,n,m),v in effects.items()}
    print(json.dumps(dict(aggregate=counts,method=per,max_loss_discrepancy=largest,
        largest_tied_changes=[row for _,row in sorted(examples,reverse=True)[:5]],
        difference_from_anchor_pp=result,cpu_seconds=time.process_time()-t0),sort_keys=True,indent=1))


if __name__=='__main__':
    main()
