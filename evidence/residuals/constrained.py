"""Post-hoc independent, grammar-free reconstruction on the frozen logs."""
import json
from pathlib import Path
from time import process_time
from .check import samples,answer
from .proof import compare
from lab.merge_transducer import compile_table,check
from lab.constrained_merge import compact as learn

def read(d):
    seed,w=d['seed'],d['weights']
    base=list(samples(seed,w,32,24))
    live=list(base)
    for i,p in enumerate(d['probes'],12):
        if p:
            x=p[0]+base[i][0][len(p[0]):]
            live[i]=(x,answer(x,w))
    r=dict(seed=seed,w=w)
    for arm,data in (('passive',base[:16]),('live',live[:16]),('full',live)):
        start=process_time()
        t,c=learn(data,8)
        duration=process_time()-start
        witness=compare(compile_table(t),w)[0] if t else 'cap'
        r[arm]=dict(states=len(t) if t else 0,cpu=duration,bill=dict(c),witness=witness)
    return r

if __name__=='__main__':
    for s in Path('residuals/main.jsonl').read_text().splitlines():
        print(json.dumps(read(json.loads(s)),separators=(',',':')),flush=True)
