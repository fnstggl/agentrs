"""Post hoc paired contrasts on already measured practice suffixes only."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

if __package__:
    from . import training_audit as a
else:
    import training_audit as a


def final(arm,receipt,train,held,cache):
    if cache:
        snap=torch.load(cache/arm/'3000.pt',map_location='cpu',weights_only=True)
        a.check(snap['arm']==arm and snap['step']==3000,'arm or step')
        p=snap['model']
    else:
        p=a.initial()
        moments=a.adam(p)
        for step in range(1,3001):
            a.step_update(p,moments,train,step,arm)
    a.check(a.signature(p)==receipt['hash'],'final weights')
    x,y=held
    with torch.no_grad():
        coef=a.forward(p,a.statistics(x,y,14))
        q=np.rint(coef.numpy()*32).astype(np.int64)
    score=np.einsum('bnm,bm->bn',x[:,14:].numpy().astype(np.int64),q)
    predictions=score>0
    a.check(a.digest(predictions.astype('u1').tobytes())==receipt['votes'],'rounded votes')
    return predictions


def summarize(rows,seen,labels,ordinary,shuffled):
    out=defaultdict(Counter)
    episodes=Counter()
    for i,row in enumerate(rows):
        rule,_=a.paid(i+20000,row)
        key='seen' if rule in seen else 'new'
        length=str(len(rule))
        groups=('all',key,'clauses_'+length,key+'_'+length)
        h=set(row[0][:14])
        change=0
        for j,mask in enumerate(row[0][14:]):
            good=int(ordinary[i,j]==labels[i,j])
            base=int(shuffled[i,j]==labels[i,j])
            change+=good-base
            for name in (*groups,'repeat_mask' if mask in h else 'other_mask'):
                out[name].update(reports=1,targets=int(labels[i,j]),true_hits=good,
                                 shuffle_hits=base,gained=good*(1-base),lost=base*(1-good))
        episodes['improved' if change>0 else 'worse' if change<0 else 'equal']+=1
    return dict(reports=out,episodes=episodes)


def run(root,cache=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit=json.loads(Path(__file__).with_name('training_audit.json').read_bytes())
    train,trows,t=a.dataset(root,'practice')
    held,hrows,h=a.dataset(root,'practice-check')
    a.check(audit['split']['train']['tape']==t and audit['split']['held']['tape']==h,'tapes')
    votes=[final(k,audit[k]['checks']['3000'],train,held,cache) for k in ('true','shuffle')]
    seen={a.paid(i,row)[0] for i,row in enumerate(trows)}
    return summarize(hrows,seen,held[1][:,14:].numpy(),*votes)


if __name__=='__main__':
    print(a.canonical(run(*map(Path,sys.argv[1:]))).decode())
