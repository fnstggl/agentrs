"""Compare family-conditioned projections on the identical primary tapes."""
import json
from time import process_time,monotonic
import resource
import sys
import numpy as np

from lab.graph import check
from lab.path_memory import compile_graph
from lab.path_baseline import vector
from lab.path_search import data,bind
from lab.path_conditional import compress
from work.route import canonical,digest,commit_once
from .study import models,propose,score,path,alter,PREFIX
from .pilot import TMP
from .challenge import child,archive
from .host import GROUPS,KINDS,goals,system

METHODS=('conditional','measured','uniform','exchange',
         'reverse_order','analytic','disabled','shuffle','flat',*PREFIX)


def compare(r,bundle):
    t,w,c=process_time(),monotonic(),child()
    h,k=r['group'],r['kind']
    paid=r['paid']
    specs,graphs,costs,caps={},{},{},{}
    for n in (16,32):
        prior=paid[:n]
        s=str(n)
        suffix='' if n==16 else s
        for method in METHODS:
            begin=process_time()
            key='live' if method in METHODS[:4] else method
            orig,stats,p=propose(prior,key,bundle,None)
            check(canonical(orig)==canonical(r['specs'][key+suffix]))
            check(stats['posterior']==r['bill'][key+suffix]['posterior'])
            x,y=data(alter(prior,key))
            z=compress(x,y,p,method)
            tag=method+suffix
            specs[tag]=z
            graphs[tag]=compile_graph(z)
            words=stats['words']+x.size+128*569+(128+n)*(
                  48+(3*(468*16+48) if method=='exchange' else 0))
            check(words*2+r['trace'][n-3]['cost']<=10000000)
            costs[tag]=dict(words=words,posterior=stats['posterior'],cpu=process_time()-begin,
                   snap=[float(p[:468].sum()),float(vector(orig)[:468].sum()),float(vector(z)[:468].sum())])
        if n==16:
            target=bind(specs['conditional'])
            for name in ('cut','sham'):
                graphs[name]=compile_graph(specs['conditional'],name,target)
            graphs['restore']=compile_graph(specs['conditional'])
        res=score(graphs,prior,goals(h),system(h,k))
        check(res['gold']==r['caps'][s]['gold'])
        check(res['outputs']['restore']==res['outputs']['conditional'])
        check(res['outputs']['sham'][1:4]==res['outputs']['conditional'][1:4])
        caps[s]=res
    check(all(v[0]==caps['32']['outputs'][j][0] for j,v in caps['16']['outputs'].items()))
    return dict(group=h,kind=k,paid=digest(canonical(paid)),specs=specs,costs=costs,caps=caps,
           target=target,child=child()-c,cpu=process_time()-t,wall=monotonic()-w,
           peak=resource.getrusage(0).ru_maxrss)


def run(groups):
    for h in groups:
        check(h in GROUPS)
        bundle=models(h)
        for k in KINDS:
            f=TMP/f'compress-{h}-{k}.json'
            r=json.loads(path(h,k,'live').read_bytes())
            if not f.exists():
                commit_once(f,canonical(compare(r,bundle)))
            a=json.loads(f.read_bytes())
            check(a['paid']==digest(canonical(r['paid'])))
            print(h,k,[a['caps'][s]['score']['conditional'] for s in ('16','32')],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive('compress',[json.loads((TMP/f'compress-{h}-{k}.json').read_bytes())
                            for h in GROUPS for k in KINDS])
    else:
        run(list(map(int,sys.argv[1:])))
