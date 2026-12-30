"""Second intervention. Does learned search order improve useful discrete recovery?"""
import json
import resource
import sys
from time import process_time,monotonic
import numpy as np

from lab.graph import check
from lab.path_baseline import admissible
from lab.path_memory import compile_graph
from lab.path_search import bind,data
from lab.path_conditional import compress
from lab.path_worlds import predict
from work.route import commit_once,digest,canonical
from .challenge import records,child,archive
from .study import propose,score,alter,models
from .host import goals,system,GROUPS,KINDS
from .pilot import TMP
from . import binary

RIVALS=('learned','ordered','quick','quick_ordered','reverse_order','zero','analytic','flat','shuffle')


def hypotheses(x,y,p,arm):
    matrix=x[:,:468].astype(int)
    meter=np.rint(y*1000).astype(int)
    budget=9000 if arm.startswith('quick') else 90000
    info=dict(words=len(x)*57,limit=budget)
    if admissible(x,y)=='static':
        return None,dict(info,method='static')
    if arm in ('ordered','quick_ordered'):
        order=np.arange(468)
    else:
        # Process least-supported signatures first since zero is tried first.
        _,sets=binary.blocks(matrix)
        ranked=sorted(sets,key=lambda a:-p[a].sum())
        order=np.array([i for ids in ranked for i in ids])
    total,n,profiles,groups=binary.enumerate_profiles(
             matrix[:,order],meter,budget=budget,profile_limit=2048)
    groups=[tuple(sorted(int(order[i]) for i in g)) for g in groups]
    population=sorted((tuple(sorted((groups[i],q) for i,q in choice)),mass)
                         for den,choice,mass in profiles)
    info.update(branches=n,capped=total is None,worlds=sum(m for _,m in population),
           profiles=len(population),population=digest(canonical(population)),
           order=digest(canonical(order.tolist())),method='physical' if population else 'conditional')
    info['words']+=n*len(x)
    if not population:
        return None,info
    choices,stats=predict(population,groups,matrix,meter)
    info['words']+=stats.pop('words')
    return choices,dict(info,**stats)


def solve(r,bundle):
    start,wall,c=process_time(),monotonic(),child()
    h,k=r['group'],r['kind']
    specs,graphs,costs,caps={},{},{},{}
    for n in (16,32):
        prefix=r['paid'][:n]
        s=str(n)
        suffix='' if n==16 else s
        for arm in RIVALS:
            tick=process_time()
            key='live' if arm in RIVALS[:4] else arm
            _,bill,p=propose(prefix,key,bundle,None)
            check(bill['posterior']==r['bill'][key+suffix]['posterior'])
            x,y=data(alter(prefix,key))
            options,stats=hypotheses(x,y,p,arm)
            if options is None:
                answer=compress(x,y,p)
                options=dict.fromkeys(('best','pool','mean','random'),answer)
            check(stats['words']<=4000000)
            stats['words']+=bill['words']+x.size+128*569+52*(n+128)
            costs[arm+suffix]=dict(stats,cpu=process_time()-tick,posterior=bill['posterior'])
            for rank,spec in options.items():
                if arm!='learned' and rank!='best':
                    continue
                tag=(arm if rank=='best' else rank)+suffix
                specs[tag]=spec
                graphs[tag]=compile_graph(spec)
        if n==16:
            target=bind(specs['learned'])
            for name in ('cut','sham'):
                graphs[name]=compile_graph(specs['learned'],name,target)
            graphs['restore']=compile_graph(specs['learned'])
        else:
            check(all(costs[a]['words']+costs[a+'32']['words']+r['trace'][-1]['cost']<=10000000
                      for a in RIVALS))
        result=score(graphs,prefix,goals(h),system(h,k))
        check(result['gold']==r['caps'][s]['gold'])
        check(result['outputs']['restore']==result['outputs']['learned'])
        check(result['outputs']['sham'][1:4]==result['outputs']['learned'][1:4])
        caps[s]=result
    check(all(v[0]==caps['32']['outputs'][j][0] for j,v in caps['16']['outputs'].items()))
    return dict(group=h,kind=k,specs=specs,costs=costs,caps=caps,target=target,
         paid=digest(canonical(r['paid'])),cpu=process_time()-start,wall=monotonic()-wall,
         child=child()-c,peak=resource.getrusage(0).ru_maxrss)


def run(groups,save):
    rows={(r['group'],r['kind']):r for r in records('study-live')}
    out=[]
    for h in groups:
        b=None if save else models(h)
        for k in KINDS:
            f=TMP/f'posterior-{h}-{k}.json'
            if not save and not f.exists():
                commit_once(f,canonical(solve(rows[h,k],b)))
            r=json.loads(f.read_bytes())
            check((h,k)==(r['group'],r['kind']))
            check(r['paid']==digest(canonical(rows[h,k]['paid'])))
            print(h,k,r['caps']['16']['score']['learned'],r['caps']['32']['score']['learned'],flush=True)
            out.append(r)
    if save:
        archive('posterior',out)


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    run(GROUPS if save else list(map(int,sys.argv[1:])),save)
