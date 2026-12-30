"""Unregistered pilot, separate development seeds."""
from .worlds.workflow import device,catalog
from .workflow import session,Prior,memory
from .stream_crosscheck import count
from test_stream_edit import trace
from time import process_time_ns
import json,sys

def practice(h,start):
    book=catalog(h)[0]
    for i in range(36):
        b,t,_=device(start+i,'practice',book)
        yield b,[((3,x),trace(t,(3,x))) for x in range(4)]

def trial(seed,kind,h,priors):
    b,t,words=device(seed,kind,catalog(h)[int(kind=='foreign')])
    ask=lambda w:trace(t,w)
    first=[(w,ask(w)) for w in words]
    o={}
    for arm in ['live','cut','random','uniform','independent']:
        p=priors.get(arm,priors['joint'])
        r=session(b,first,ask,p,seed,arm)
        r['score']=count(r['graph'],r['data'],t)
        o[arm]=r
    return dict(seed=seed,kind=kind,results=o)

if __name__=='__main__':
    h=965
    c=memory(practice(h,48000000))
    priors={k:Prior(c,k) for k in ('joint','uniform','independent')}
    for i in range(6):
        for k in ('loop','branch','foreign','keep','relabel'):
            print(json.dumps(trial(48001000+i,k,h,priors),separators=(',',':')),flush=True)
