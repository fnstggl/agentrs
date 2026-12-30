"""Construct one counterfactual from an archived failure. Access outcome only after freeze."""
from .construct import design
from .diagnostic_test import donors
from .bindings import catalog,bank,table,prune,pick,predict
from .host import prior
from .recipient import digest
from collections import Counter
from pathlib import Path
import json,sys

def prepare(path):
    with open(path) as stream:
        r=next(row for row in map(json.loads,stream) if row.get('seed')==211 and row.get('kind')=='csv')
    return r['paid'][:15],prior(211),[catalog(d) for d in donors()]

def issue(rows,old,models):
    eligible,bill=bank(models,rows,old)
    proposal=design([table(models,a) for a in eligible],[c[2] for c in eligible],12)
    assert list(proposal['word']) not in [w for w,y in rows]
    return dict(prefix=digest(rows),support=eligible,work=bill,offer=proposal)

def evaluate(rows,old,models,commit):
    from .host import service,goals,maps
    from .verify import product_test
    from suffix_lab.grade import grade
    from lab.merge_transducer import learn
    proposal=issue(rows,old,models)
    for z in (proposal,commit):z['offer'].pop('elapsed')
    if digest(proposal)!=digest(commit):raise ValueError('commitment mismatch')
    a=proposal['offer']['word']
    f=service(211,'csv')
    y=f(a)
    extra=[(a,y)]
    d=rows+extra
    cost=Counter()
    kept=prune(models,proposal['support'],extra,cost)
    predicted=[s for s,p in zip(proposal['support'],proposal['offer']['predictions'],strict=True) if tuple(p)==y]
    assert predicted==kept
    cold,bill=bank(models,d[:8]+d[8:][::-1],old)
    assert cold==kept
    backup,b=learn(d,6)
    h,k=pick(models,kept,d,old,backup)
    rival,_=pick(models,cold,d,old,backup)
    W=goals(211)
    scores=grade(dict(held=h,cold=rival,merge=backup),d,W,[f(w) for w in W])
    return dict(word=a,reply=y,live=kept,selected=k,search=cost,cold=bill,graph=h,scores=scores,
                check=product_test('csv',maps(211)[1],h,scores['held']['head']))
if __name__=='__main__':
    args=prepare(sys.argv[1])
    if len(sys.argv)==2:r=issue(*args)
    else:
        with open(sys.argv[2]) as f:r=evaluate(*args,json.load(f))
    print(json.dumps(r,indent=1))
