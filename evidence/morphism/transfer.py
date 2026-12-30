"""Recipient binding with no donor graph, readout, optimizer, labels or scores."""
import base64
import json
import lzma
import sys
from random import Random
from time import process_time,monotonic
from lab.graph import check
from lab.worlds.patchbay import device
from lab.patch_port import abstract,wrong,bind
from lab.field_panel import KINDS
from lab.fieldgate import words,quality
from lab.export import compile_table
from lab.refit import geometry
from word_agent import deploy_from_arrays
from work.route import canonical,digest,commit_once
from .probes import begin,expand,conventional
from .screen import fit
from .diagnose import read
from .teach import TMP,ROOT,GROUPS,load

TAPES=Random(876129).sample(range(3000000,4000000),128)


def send(h):
    codes={}
    for donor,archived in zip(read(f'probe-{h}-active'),read(f'panel-{h}'),strict=True):
        i,k=donor['case'],donor['kind']
        check([h,i,k]==[archived[j] for j in ('group','case','kind')])
        script=donor['bills']['live']['choice']['script']
        n=len(archived['base']['graph'])
        codes[i,k]=abstract(n,script)
    check(len(codes)==64)
    return codes


def receive(base,paid,net,letters):
    t=process_time()
    prefix,path=begin(base,paid,net)
    slate=expand(base,paid,path)
    costs=dict(start=prefix,slate=slate[2],steps=sum(x[1] for x in prefix)+slate[2]['steps'],
               cpu=process_time()-t)
    graphs={}
    routes={}
    for arm,code in letters.items():
        t=process_time()
        graphs[arm],r=bind(base,slate,path['compatible'],code)
        routes[arm]=dict(r,cpu=process_time()-t)
    check(graphs['intact']==graphs['restored'])
    other,costs['enumerate']=conventional(base,paid)
    graphs.update(other)
    return graphs,costs,routes


def experiment(h,i,k,net,codes):
    t,w=process_time(),monotonic()
    key=8713000+100*h+i
    tape=TAPES[16*h+i]
    base,hidden=device(key,k)
    host=deploy_from_arrays(hidden['graph'],hidden['labels'])
    paid=[(u,host(u)) for u in words(tape,5,8)+words(tape,6,4)]
    other='compound' if k=='nested' else 'nested'
    intact=codes[i,k]
    interventions=dict(intact=intact,deleted=None,wrong=wrong(intact),restored=bytes.fromhex(intact.hex()),
                       misleading=codes[i,other],other=codes[(i+1)%16,k])
    gs,bill,routes=receive(base,paid,net,interventions)
    out={}
    for name,g in gs.items():
        model=fit(g,paid)
        q,exact=quality(model,hidden)
        raw=compile_table(g,model['labels']).dump()
        out[name]=dict(head=model['labels'],hash=digest(geometry(model).encode()),
                       vm=digest(raw.encode()),size=len(raw),correct=round(q*4**9),exact=exact)
    check(out['intact']==out['restored'])
    return dict(group=h,case=i,kind=k,key=key,tape=tape,paid=paid,base=base,routes=routes,
               bill=bill,graphs=gs,results=out,cpu=process_time()-t,wall=monotonic()-w)


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    archive=[]
    for h in GROUPS if save else map(int,sys.argv[1:]):
        check(h in GROUPS)
        p=TMP/f'transfer-{h}.jsonl'
        if not save and not p.exists():
            codes=send(h)
            net=load(h)
            data=[experiment(h,i,k,net,codes) for i in range(16) for k in KINDS]
            commit_once(p,b''.join(canonical(d)+b'\n' for d in data))
        rows=p.read_bytes()
        check(len(rows.splitlines())==64)
        archive.append(rows)
        print(h,flush=True)
    if save:
        commit_once(ROOT/'transfer.xz.b64',base64.b64encode(lzma.compress(b''.join(archive)))+b'\n')
