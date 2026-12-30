"""Offline diagnostic. Only previously charged words can be used in solve."""
import sys,json,base64,lzma,time,subprocess
from pathlib import Path
from .complete import solve
from .exhaust import compare
from lab.graph import Program

def rows():
    raw=Path('residual_lab/states.xz.b64').read_bytes()
    return list(map(json.loads,lzma.decompress(base64.b64decode(raw)).splitlines()))

def relabel(raw,head):
    spec=json.loads(raw)
    spec['nodes'].append(['gather',spec['out'],head])
    spec['out']=len(spec['nodes'])-1
    return Program(spec).dump()

def fit(paid,raw):
    vm=Program.load(raw)
    count=[[0,0],[0,0]]
    for w,y in paid:count[vm.run(w)[-1]][y]+=1
    return [int(b>a) for a,b in count]

def run():
    for q in rows():
        out=dict(n=q['n'],seed=q['seed'])
        for n in ['16','32']:
            start=time.process_time()
            paid=q[n]['paid']
            raw,b=solve(paid)
            sec=time.process_time()-start
            rev,_=solve(list(reversed(paid)))
            assert raw==rev
            if n=='16':lock=raw
            row=out[n]=dict(cpu=sec,bill=b,graph=json.loads(raw) if raw else None,previous=q[n]['verdict'])
            for k,p in [('new',raw),('locked',lock)]:
                if not p:
                    row[k]=None
                    continue
                head=fit(paid,p)
                final=relabel(p,head)
                w=compare(final,q['edges'],q['responses'])
                row[k]=dict(head=head,miss=w)
        print(json.dumps(out,separators=(',',':')),flush=True)
if __name__=='__main__':run()
