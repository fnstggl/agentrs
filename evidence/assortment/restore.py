"""Recover local checkpoints on a clean checkout. Read-only verification when present."""
import sys,json,gzip
from pathlib import Path
from . import train
from .records import digest,canonical,commit_once,require,path


def rebuild(h,root=None):
    receipt=json.loads(gzip.decompress(path('trained-'+str(h)).read_bytes()))
    parent=receipt['tape']
    state=None
    last=0
    for j,c in zip(train.STOPS,receipt['costs'],strict=True):
        p=train.savepoint(h,j) if root is None else Path(root)/str(h)/(str(j)+'.json')
        if p.exists():
            data=json.loads(p.read_bytes())
            state=train.decode(data['weights'])
            raw=train.encode(state)
            require(data['weights']==raw,'encoded weights')
            events=data['events']
            valid=data['validation']
        else:
            if not last:
                state=train.initialize(h)
            if 'rows' not in locals():
                rows,check=train.setup(h)
                require(digest(canonical(rows))==receipt['tape'],'practice history')
            events,valid=train.fit_chunk(h,rows,check,state,last,j)
            raw=train.encode(state)
        require(events==receipt['updates'][last:j] and
                valid==receipt['validation'].get(str(20*j),{}),'reconstructed trajectory')
        # These are the recorded source costs required to rebuild the original seal.
        # Current verification costs are separate.
        chunk=dict(h=h,step=j,parent=parent,events=events,validation=valid,
                   cost=c,weights=raw,seal=digest(canonical(raw)))
        if not j:
            chunk['setup']=receipt['setup']
        p.parent.mkdir(parents=True,exist_ok=True)
        commit_once(p,canonical(chunk))
        parent=digest(p.read_bytes())
        last=j
    require(parent==receipt['end'],'final checkpoint')
    return parent


if __name__=='__main__':
    for h in range(8):
        print(h,rebuild(h),flush=True)
