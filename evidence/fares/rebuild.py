"""Regenerate private parameters from paid public practice, never from test scores."""
from copy import deepcopy
import gzip,json,sys
import torch
from . import train,tutor
from .records import require,path


def stored(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def original(h,shuffle):
    expected=stored(train.trace(shuffle,h))
    model,a,b=train.blank(h)
    start=0
    for i,r in enumerate(expected['history']):
        stop=r['n']
        if train.checkpoint(h,shuffle,stop).exists():
            model,z=train.restore(h,shuffle,stop)
            a,b=z['ma'],z['sq']
            require([s['rows']for s in z['history']]==
                    [s['rows']for s in expected['history'][:i+1]],'old training provenance')
        else:
            rows=train.segment(model,a,b,h,shuffle,start,stop)
            require(rows==r['rows'] and train.fingerprint(model.parameters())==r['sha'],
                    'paid trajectory')
            # Archived learner metadata. The last write was measured after serialization.
            history=deepcopy(expected['history'][:i+1])
            for field in ('load','write','storage','restart_init'):
                history[-1].pop(field,None)
            train.dump(model,a,b,h,shuffle,stop,history)
        require(train.fingerprint(model.parameters())==r['sha'],'first prior')
        start=stop
    return model


def rebuild(h):
    prior=original(h,False)
    original(h,True)
    expected=stored(path('choices-'+str(h)))
    require(train.fingerprint(prior.parameters())==expected['prior'],'teacher')
    model=tutor.reset(h)
    a=[torch.zeros_like(p)for p in model.parameters()]
    b=[torch.zeros_like(p)for p in model.parameters()]
    start=0
    for r in expected['history']:
        stop=r['n']
        if tutor.location(h,stop).exists():
            model,z=tutor.restore(h,stop)
            a,b=z['a'],z['b']
        else:
            rows=tutor.section(h,prior,model,a,b,start,stop)
            require(rows==r['rows']and train.fingerprint(model.parameters())==r['sha'],
                    'question trajectory')
            tutor.store(h,stop,model,a,b)
        require(train.fingerprint(model.parameters())==r['sha'],'policy')
        start=stop
    print('verified',h,flush=True)


if __name__=='__main__':
    for h in map(int,sys.argv[1:]) if len(sys.argv)>1 else range(8):
        rebuild(h)
