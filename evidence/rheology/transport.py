"""Cold rebinding test. The donor wire format has no trained coefficients or outputs."""
from random import Random
import json
import resource
import sys
from time import process_time,monotonic
import numpy as np
from lab.graph import check
from lab.path_memory import STATIC,quantize,compile_graph,design
from lab.path_search import data
from lab.path_baseline import fit_sparse,choose,vector,fit
from work.route import canonical,digest,commit_once
from .host import system,menu,anchors,reading,goals,GROUPS
from .challenge import child,archive,records
from .pilot import reference,TMP
from .study import score
from . import inverse,binary

KINDS=('snap','slide')


def send(spec):
    # All instructions apart from the unit gains are implicit in the
    # published grammar. No learned ranking order on this channel.
    return canonical(sorted(i for i,g in quantize(spec) if i<STATIC))


def wrong(raw):
    return canonical(sorted((i+197)%468 if i<468 else 468+(i-468+43)%100 for i in json.loads(raw)))


def receive(raw):
    ids=json.loads(raw)
    check(type(ids) is list and all(type(i) is int and 0<=i<STATIC for i in ids)
          and len(ids)<=16 and sorted(set(ids))==ids and canonical(ids)==raw)
    return ids


def bind(raw,rows,guard=False):
    ids=receive(raw)
    prior=np.ones(STATIC)
    prior[ids]=3.
    x,y=data(rows)
    def solve(a,b,enabled):
        return fit_sparse(a,b,scale=True,reg=.00001,prior=prior if enabled else None)
    errors=[]
    enabled=True
    if guard:
        for j in range(2,len(y)):
            keep=np.arange(len(y))!=j
            errors.append([float(abs(x[j]@vector(solve(x[keep],y[keep],u))-y[j]))
                           for u in (False,True)])
        enabled=bool(np.sum(errors,axis=0)[1]<np.sum(errors,axis=0)[0])
    return solve(x,y,enabled),dict(choose=enabled,errors=errors,
               words=x.size+(13 if guard else 1)*48*len(x),bytes=len(raw))


def apparatus(h,k,adverse):
    rng=Random(647529+h+100*adverse)
    calibration=rng.sample(range(75),75)
    parts,_=system(h if not adverse else 5400+h,k)
    law=([(c,a,b,rng.randint(1,8)) for c,a,b,_ in parts],1)
    return law,calibration


def remote(law,labels,h):
    # Only the device sees the law. A common public adapter maps each
    # renamed sensor code to its physical settings on all arms.
    def query(word):
        decoded=[[labels.index(s)%25,1+labels.index(s)//25] for s in word]
        return reading(law,decoded)
    def issue(word):
        wire=[labels[x+25*(p-1)] for x,p in word]
        return wire,query(wire)
    channel=list(map(issue,anchors()))
    rows=[[w,v] for w,(_,v) in zip(anchors(),channel)]
    trace=[]
    for options in menu(631000+h)[:6]:
        x,y=data(rows)
        values,votes,candidates=choose(x,y,design(options))
        i=int(values.argmax())
        trace.append(dict(i=i,pred=votes[:,i].tolist(),candidate=candidates[0],value=float(values[i])))
        wire,v=issue(options[i])
        rows.append([options[i],v])
        channel.append((wire,v))
    return rows,channel,trace


def compare(h,k,adverse,packets):
    t,w,c=process_time(),monotonic(),child()
    law,labels=apparatus(h,k,adverse)
    paid,channel,trace=remote(law,labels,h)
    specs,bill,graphs={},{},{}
    for version,packet in packets.items():
        for op in ('intact','delete','wrong','restore','guard','guard_wrong'):
            raw=(b'[]' if op=='delete' else wrong(packet) if op.endswith('wrong') else packet)
            key=version+'_'+op
            tick=process_time()
            spec,info=bind(raw,paid,op.startswith('guard'))
            specs[key]=spec
            bill[key]=dict(info,cpu=process_time()-tick,wire=raw.decode())
    for key in ('none','integer','binary','nnls','separate'):
        tick=process_time()
        if key in ('integer','binary'):
            spec,info=inverse.fit(paid,search=binary.snap_search if key=='binary' else None)
        elif key=='none':
            spec,info=bind(b'[]',paid)
        else:
            x,y=data(paid)
            spec=fit(x,y,key)
            info=dict(words=x.size+4*48*len(x))
        specs[key]=spec
        bill[key]=dict(info,cpu=process_time()-tick)
    specs['reference']=reference(law)
    for key,spec in specs.items():
        graphs[key]=compile_graph(spec)
    results=score(graphs,paid,goals(881200+h+100*adverse),law)
    check(results['score']['reference']==128)
    for name in packets:
        check(results['outputs'][name+'_restore']==results['outputs'][name+'_intact'])
        check(results['outputs'][name+'_delete']==results['outputs']['none'])
    investigation=sum((n+48)*569+3*48*(n+1) for n in range(2,8))
    check(all(v['words']+investigation<=10000000 for v in bill.values()))
    return dict(group=h,kind=k,adverse=adverse,paid=paid,trace=trace,channel=channel,labels=labels,
             charge=14*len(paid),acquisition=investigation,bill=bill,specs=specs,results=results,
             cpu=process_time()-t,child=child()-c,wall=monotonic()-w,peak=resource.getrusage(0).ru_maxrss)


def run(groups,save=False):
    donors={}
    for name,source in (('live','study-live'),('conditional','compress')):
        for r in records(source):
            donors.setdefault((r['group'],r['kind']),{})[name]=send(r['specs'][name])
    out=[]
    for h in groups:
        for k in KINDS:
            for adverse in (0,1):
                f=TMP/f'transport-{h}-{k}-{adverse}.json'
                if not f.exists() and not save:
                    commit_once(f,canonical(compare(h,k,adverse,donors[h,k])))
                r=json.loads(f.read_bytes())
                check((h,k,adverse)==(r['group'],r['kind'],r['adverse']))
                print(h,k,adverse,r['results']['score']['conditional_intact'],flush=True)
                out.append(r)
    if save:
        archive('transport',out)


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    run(GROUPS if save else list(map(int,sys.argv[1:])),save)
