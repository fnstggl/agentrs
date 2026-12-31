"""Compare every practice and pilot prefix to the hidden-path enumerator."""
import argparse
import numpy as np
from collections import Counter
from pathlib import Path
from council import smooth,network
from council.review import council_numpy as independent
from council.review import practice_read as p
if __package__:
    from . import exception_read as paired,smoothing_paths as paths
else:
    import exception_read as paired,smoothing_paths as paths

BUYERS=('blind','climb','triples','rival')
STAGES=(4,8,12,16)


def compare(rows,size,caps):
    x,y=zip(*rows)
    x=np.asarray(x,dtype=np.int64)[:,:max(caps)]
    y=np.asarray(y,dtype=np.int64)[:,:max(caps)]
    pure,posterior=paths.chunks(x,y,size,caps)
    test=Counter()
    for level,expected in zip(caps,pure):
        actual=smooth.soft(x[:,:level],y[:,:level],size).numpy()
        roundtrip=expected.astype(np.float32)
        p.check(actual.shape==expected.shape and np.isfinite(actual).all(),'tensor')
        raw=float(np.max(abs(expected-actual)))
        diff=float(np.max(abs(roundtrip-actual)))
        p.check(max(raw,diff)<1.e-5,'posterior features')
        test['max_raw']=max(test['max_raw'],raw)
        test['max_rounded']=max(test['max_rounded'],diff)
        test['changed_cells']+=int((actual!=roundtrip).sum())
        test['changed_views']+=int((actual!=roundtrip).any(axis=(1,2,3)).sum())
        test['views']+=len(x)
        test['cells']+=expected.size
    test['words']=len(x)*max(caps)
    test['path_weights']=512*test['words']
    if size==13:
        # Pair and disposition tests are disjoint from the purchased prefix.
        original=independent.features(rows)
        for length,ref in zip(caps,original,strict=True):
            m=network.counts(x[:,:length],y[:,:length],size).numpy()
            p.check(np.array_equal(m,ref),'hard features')
            test['hard_views']+=len(rows)
        for ref,emitted in zip(independent.targets(rows),network.tests(*zip(*rows)),strict=True):
            p.check(np.array_equal(ref.astype(emitted.numpy().dtype),emitted.numpy()),'labels')
        test['duel_targets']=14*len(rows)
        test['policy_targets']=6*len(rows)
    test['below_one_percent']=int((posterior<.01).sum())
    test['above_ninety_nine']=int((posterior>.99).sum())
    return test


def merge(total,entry):
    for k,v in entry.items():
        if k.startswith('max_'):
            total[k]=max(total[k],v)
        else:
            total[k]+=v


def pilot(folder,buyer):
    tape=p.archive(folder/f'tapes-{buyer}.json.gz')
    keys=[(g,k) for g in range(375500,375508) for k in ('Keep','Invert','Route','Leader','Appeal')]
    p.check([(r['g'],r['k']) for r in tape]==keys,'membership')
    rows=[]
    for t in tape:
        x,y=t['x'],t['y']
        p.check(p.digest([x,y])==t['sha'] and len(x)==len(y)==32 and x[:2]==p.START,'purchase')
        rows.append([x,y])
    return dict(sha=p.digest(tape),test=compare(rows,25,STAGES+(32,)))


def audit(folder):
    test={b:pilot(folder,b) for b in BUYERS}
    books=paired.ledgers(folder)
    counts=[Counter(),Counter()]
    for h in range(8):
        train,_=paired.section(h,0,books)
        validate,_=paired.section(h,1,books)
        for j,summary in enumerate(counts):
            rows=train[j]+validate[j]
            merge(summary,compare(rows,13,STAGES))
    return dict(purchases=test,columns=dict(practice=counts[0],exceptions=counts[1]),
                commitment=[p.digest(b) for b in books])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path('council'))
    opt=parser.parse_args()
    print(p.canonical(audit(opt.source)).decode())
