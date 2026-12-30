"""Paired hidden unloading transitions and early access to the same information."""
import json
from time import process_time,monotonic
import resource
import sys
from lab.graph import check
from lab.path_memory import compile_graph
from lab.path_conditional import compress
from lab.path_search import data
from work.route import canonical,commit_once,digest
from .pilot import TMP,reference
from .host import anchors,system,reading,goals,GROUPS
from .challenge import archive,child
from .teach import load
from .study import alter,propose,score,LATE
from . import binary,inverse

DYNAMIC=('snap','slide')


def devices(h,k):
    parts,_=system(400+h-20,k)
    span=7 if k=='snap' else 11
    return [(parts,0),([(c,a,span-b,w) for c,a,b,w in parts],0)]


def schedule(early):
    initial=anchors()
    up=[[[0,1]]*5+[[x,p]] for x,p in (
        (4,1),(6,1),(8,1),(10,1),(12,1),(14,1),(16,1),(18,1),
        (20,1),(22,1),(12,2),(16,2),(20,2),(24,3))]
    down=[[[0,1]]*4+[[24,1],[x,p]] for x,p in (
        (1,1),(3,1),(5,1),(7,1),(9,1),(11,1),(13,1),(15,1),
        (17,1),(19,1),(21,1),(0,2),(4,2),(8,2),(12,2),(16,3))]
    if early:
        return initial+[w for pair in zip(up,down[::2]+down[1::2]) for w in pair]+[down[13],down[15]]
    return initial+up+down


def revise(paid,model,key):
    rows=alter(paid,key)
    x,y=data(rows)
    p=model.infer(x,y)
    return compress(x,y,p),dict(input=digest(canonical(rows)),posterior=digest(p.tobytes()),
            words=x.size+569*128+52*(len(rows)+128))


def measure(h,k,twin,early,model):
    t,w,c=process_time(),monotonic(),child()
    laws=devices(h,k)
    law=laws[twin]
    tests=goals(9400+h)
    paid=[[word,reading(law,word)] for word in schedule(early)]
    first=next((j for j,(word,v) in enumerate(paid,1) if reading(laws[1-twin],word)!=v),None)
    check(early or not first or first>16)
    caps,specs,bills,graphs={},{},{},{}
    for n in (16,32):
        base=paid[:n]
        s=str(n)
        suffix='' if n==16 else '32'
        for key in ('conditional','integer','binary','pooled','separate',*(LATE if n==32 else ())):
            tick=process_time()
            if key in ('integer','binary'):
                spec,bill=inverse.fit(base,search=(binary.snap_search if key=='binary' else None))
            elif key in ('separate','pooled'):
                spec,bill,_=propose(base,key,{'live':model},None)
            else:
                spec,bill=revise(base,model,key)
            bills[key+suffix]=dict(bill,cpu=process_time()-tick)
            check(bill['words']<=10000000)
            specs[key+suffix]=spec
            graphs[key+suffix]=compile_graph(spec)
        if n==16:
            specs['reference']=reference(law)
            graphs['reference']=compile_graph(specs['reference'])
        caps[s]=score(graphs,base,tests,law)
        check(caps[s]['score']['reference']==128)
    check(all(v[0]==caps['32']['outputs'][j][0] for j,v in caps['16']['outputs'].items()))
    return dict(group=h,kind=k,twin=twin,early=early,paid=paid,charge=14*len(paid),first=first,
         caps=caps,bills=bills,specs=specs,cpu=process_time()-t,child=child()-c,
         wall=monotonic()-w,peak=resource.getrusage(0).ru_maxrss)


def file(h,k,i,j):
    return TMP/f'late-{h}-{k}-{i}-{j}.json'


def run(groups,save):
    out=[]
    for h in groups:
        check(h in GROUPS)
        model=None if save else load(h)
        for k in DYNAMIC:
            for i in (0,1):
                for j in (0,1):
                    f=file(h,k,i,j)
                    if not f.exists() and not save:
                        commit_once(f,canonical(measure(h,k,i,j,model)))
                    r=json.loads(f.read_bytes())
                    check((h,k,i,j)==(r['group'],r['kind'],r['twin'],r['early']))
                    print(h,k,i,j,r['first'],flush=True)
                    out.append(r)
            a,b,u,v=out[-4:]
            check(a['paid'][:16]==u['paid'][:16])
            for name in a['caps']['16']['outputs']:
                if name!='reference':
                    check(a['caps']['16']['outputs'][name]==u['caps']['16']['outputs'][name])
            for left,right in ((a,b),(u,v)):
                check(sorted(left['paid'])==sorted(right['paid']))
    if save:
        archive('late',out)


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    run(GROUPS if save else list(map(int,sys.argv[1:])),save)
