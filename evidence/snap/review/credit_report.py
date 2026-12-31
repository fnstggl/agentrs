"""Aggregate verified practice histories without preserving model weights."""
from collections import Counter
import gzip,json
import numpy as np
if __package__:
    from . import read_practice as reader
else:
    import read_practice as reader


def report(histories):
    assert len(histories)==8
    paid=Counter()
    audit=Counter()
    groups=[]
    cases=[]
    validation_counts=Counter()
    for h,row in enumerate(histories):
        with gzip.open(reader.ROOT/f'practice-{h}.json.gz') as f:
            source=json.load(f)
        assert row['evidence']==reader.sha(source)
        assert row['training_batches_replayed']==100 and row['last_commit']==source['end']
        paid.update(row['paid'])
        audit.update(row['fit'])
        receipts=source['receipts']
        for k in ('orders','replies','moves','sites','proposals','visits','accepted'):
            validation_counts[k]+=receipts[0]['event'][k]
        check=receipts[100]['validation']
        groups.append([*check['mean'],check['first'],check['best']])
        cases.extend(check['rows'])
    digest=reader.sha([[r['last_commit'],r['evidence']]for r in histories])
    stats=reader.bill([r['price']for r in histories])
    means={str(b):np.mean([r['validated'][str(b)]for r in histories],axis=0).tolist()
           for b in (0,1,10,100)}
    contrasts={}
    for j,name in enumerate(('value','shuffle','first','best'),1):
        delta=[v[0]-v[j] for v in groups]
        contrasts[name]=dict(gaps=delta,mean=float(np.mean(delta)),
                             wins=sum(x>0 for x in delta),losses=sum(x<0 for x in delta))
    return dict(paid=paid,validation_charges=validation_counts,recorded_cost=stats,validated=means,
                final_paired_minus=contrasts,
                different_choices=sum(z['ids'][0]!=z['ids'][1]for z in cases),
                training_ticks=audit['ticks'],positive=audit['positive_weight'],total_mass=audit['weight'],
                shuffled_different=audit['changed_bit'],commitment=digest,
                max_normal_residual=max(r['fit']['normal_residual']for r in histories),
                training_batches_replayed=[r['training_batches_replayed']for r in histories],
                resume_counts=[r['resumes']for r in histories],
                read_seconds=sum(r['read_seconds']for r in histories))


if __name__=='__main__':
    import sys
    if sys.argv[1:]:
        assert len(sys.argv)==9
        data=[]
        for name in sys.argv[1:]:
            with open(name) as f:
                data.append(json.load(f))
    else:
        data=[json.loads(json.dumps(reader.audit(h,100)))for h in range(8)]
    print(json.dumps(report(data),sort_keys=True,indent=1))
