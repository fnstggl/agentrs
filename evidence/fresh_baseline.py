"""Conventional baselines for fresh repair study. No practice access."""
from weave_reference import conventional,mixture
from repair_fresh import START_R,worlds,torch,time
from audit_fresh import *


def compare(main):
    start=time.process_time()
    rows=[]
    for i,h in enumerate(main):
        _,targets,_=worlds(START_R,i)
        scores=[]
        for row,(x,y) in zip(h['rows'],targets):
            paid=list(range(8))+[8+j for j in row['repair']['ids']]
            arms=[list(range(8)),paid,list(range(12)),list(range(32))]
            def score(f,idx):
                return float((f(x[idx],y[idx],x[56:])-y[56:]).square().mean())
            scores.append([score(f,j) for j in arms for f in (conventional,mixture)])
        rows.append(scores)
    a=np.array(rows)
    return dict(rows=rows,means=a.mean((0,1)).tolist(),
                columns=[q+'_'+f for q in ('initial','paid','passive12','passive32') for f in ('cv','mixture')],
                above=(a>.1).sum((0,1)).tolist(),cpu=time.process_time()-start)


if __name__=='__main__':
    base=Path(__file__).parent
    d=read(sorted(base.glob('fresh_?.jsonl')))
    check(d,read([base/'repair_practice.jsonl']),read([base/'repair_banks.jsonl']))
    print(json.dumps(compare(d),allow_nan=False))
