"""Evaluator only. No access from inference. Attribute failure and display a collision."""
import json
import numpy as np
from . import host, records
from .verify import evaluate_ast, _votes

def inputs(y):
    rows=np.arange(len(y))
    return set(i for i in range(10) if np.any(y!=y[rows^(512>>i)]))

def inspect(rows):
    result={}
    for k in host.GROUPS['structural']:
        for n in (16,32):
            arms=[r for r in rows if r['source']==r['target']==k and r['donor_cap']==n and r['active']]
            assert len(arms)==32
            miss=exact=fit=amb=late=forced=0
            example=None
            for r in arms:
                x,y,_=host.episode(k,r['seed'])
                ids=r['donor_ids']
                t=r['donor']
                z=evaluate_ast(t,x)
                pred=_votes(t,x,ids,y[ids])
                fit+=int(np.array_equal(pred[ids],y[ids]))
                exact+=int(np.array_equal(pred,y))
                drop=sorted(inputs(y)-inputs(z))
                miss+=int(bool(drop))
                # Number of forced errors with a perfect binary head and this representation.
                forced+=sum(int(min(np.bincount(y[z==b],minlength=2))) for b in (0,1))
                # Certify multiple competing explanations with legal but unanswered probes.
                supports=[]
                from itertools import combinations
                for cols in combinations(range(10),4):
                    v=x[ids][:,cols]@np.array([1,2,4,8])
                    if not set(v[y[ids]==0])&set(v[y[ids]==1]): supports.append(cols)
                amb+=int(len(supports)>1)
                if drop and n==16:
                    other=next(a for a in rows if a['seed']==r['seed'] and a['source']==a['target']==k
                              and a['active'] and a['donor_cap']==32)
                    assert other['donor_ids'][:16]==ids
                    later=other['donor_ids'][16:]
                    late+=int(any(pred[j]!=y[j] for j in later))
                    if not example and np.array_equal(pred[ids],y[ids]):
                        i=drop[0]
                        j=next(j for j in range(len(y)) if y[j]!=y[j^(512>>i)])
                        pair=[j,j^(512>>i)]
                        example=dict(seed=r['seed'],active_input=i,program=t,
                            feasible_subsets=len(supports),inputs=x[pair].tolist(),
                            graph_outputs=z[pair].astype(int).tolist(),required=y[pair].tolist(),
                            later_counterexample=next((j for j in later if pred[j]!=y[j]),None))
            result[k+str(n)]=dict(perfect_paid=fit,perfect_all=exact,omitted_dependency=miss,
                feasible_multiple_four_port_subsets=amb,unavoidable_errors=forced,
                total=1024*len(arms),late_paid_disproof_if_missing=late if n==16 else None,example=example)
    for cap in [16,32]:
        for k in host.GROUPS['structural']:
            q=[r for r in rows if r['active'] and r['target']==k and r['donor_cap']==cap and r['source']!=k]
            result[f'wrong_donor_to_{k}{cap}']={a:sum(r['scores'][a] for r in q)/(1016*len(q)) for a in ('live','fresh')}
    return result

if __name__=='__main__':
    print(json.dumps(inspect(records.load()['live']),indent=2))
