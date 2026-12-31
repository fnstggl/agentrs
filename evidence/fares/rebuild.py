"""Regenerate private parameters from paid public practice, never from test scores."""
import gzip,json,sys
import torch
from . import train,tutor
from .records import require,path


def stored(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def timings(d):
    return {key:d[key]for key in ('cpu','wall','kib')}if d else None


def history_entry(r,rows):
    # Preserve insertion order and shared keys of the original serialized state.
    data=dict(n=r['n'],sha=r['sha'],cost=timings(r['cost']),rows=rows,
              episodes=r['episodes'],orders=r['orders'],moves=r['moves'])
    if 'init'in r:
        data.update(init=timings(r['init']))
    return data


def original(h,shuffle):
    expected=stored(train.trace(shuffle,h))
    model,a,b=train.blank(h)
    start=0
    history=[]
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
            # Preserve archived timing fields. Do not claim them as rebuild costs.
            history.append(history_entry(r,rows))
            train.dump(model,a,b,h,shuffle,stop,history)
        if not history or history[-1]['n']!=stop:
            history.append(history_entry(r,[{sys.intern(k):v for k,v in raw.items()}
                                             for raw in r['rows']]))
        if 'load'in r:
            model,z=train.restore(h,shuffle,stop)
            a,b,history=z['ma'],z['sq'],z['history']
            history[-1].update(load=timings(r['load']),restart_init=timings(r['restart_init']),
                               write=None,storage=r['storage'])
        else:
            history[-1].update(storage=r['storage'],write=timings(r['write']))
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
