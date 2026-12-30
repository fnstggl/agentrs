"""Storage and inference service on the active transcript. Separate from G2."""
import base64
import json
import lzma
from random import Random
import resource
import sys
from time import process_time_ns,monotonic_ns
import numpy as np
from lab import patch_space,witness
from lab.graph import check,Program
from lab.export import compile_table
from lab.fieldgate import words
from lab.patch_search import search,signature
from word_agent import deploy_from_arrays
from lab.worlds.patchbay import device
from work.route import canonical,digest,commit_once
from .screen import fit
from .diagnose import read
from .probes import export
from .public_filter import restrict
from .teach import load,ROOT,TMP,GROUPS

METHODS=['carry','memo','erase','cold','greedy','witness','public']
CAPS=[8,12,16,32]


def public(base,paid,bank,old):
    cost=sum(len(w) for w,y in paid)
    if patch_space.base_fit(base,paid) is not None:
        return base['graph'],None,cost,dict(shortcut=True)
    if bank is None:
        space=patch_space.candidates(base)
        bank,c=patch_space.screen(base,space,paid)
        bank,bill=restrict(base,bank)
        cost+=c+bill.get('pair_edges',0)+bill.get('refinement_edges',0)
        stats=dict(total=len(space),filter=bill)
    else:
        before=len(bank)
        bank,c=patch_space.screen(base,bank,paid[old:])
        cost+=c
        stats=dict(total=before)
    graphs,report,_=patch_space.solve(base,paid,bank,stats['total'])
    stats['ranking']=report
    return graphs['main'],bank,cost+report['ranking_steps'],stats


def service(base,h,requests,method,stream):
    t,w=process_time_ns(),monotonic_ns()
    net=load(h) if method in ('carry','memo','erase','cold') else None
    loaded=process_time_ns()-t
    model_bytes=sum(p.numel()*p.element_size() for p in net.parameters()) if net else 0
    previous=0
    cache=None
    memory=[]
    memo={}
    priors=()
    out=[]
    steps=0
    for rows,probes in requests:
        n=len(rows)
        detail=[]
        if method=='public':
            g,cache,delta,counters=public(base,rows,cache,previous)
            steps+=delta
            stored=0 if cache is None else cache.nbytes
            detail.append(counters)
        elif method=='witness':
            g,solutions,stats=witness.solve(base,rows,priors,limit=15000)
            priors=solutions
            stored=len(canonical(priors))
            steps+=stats['steps']
            detail.append(stats)
        else:
            times=[n] if method in ('cold','greedy') or stream=='final' else [
                q for q in (8,10,12,13,14,15,16,32) if previous<q<=n]
            old=previous
            stored=0
            for j in times:
                if method=='memo':
                    key=canonical(rows[:old])
                    memory=memo.get(key,[])
                g,entry=search(base,rows[:j],net,'greedy' if method=='greedy' else 'learned',
                               memory=memory)
                steps+=entry['steps']
                if method=='carry':
                    memory=entry['memory']
                    stored=len(canonical(memory))
                elif method=='memo':
                    key=canonical(rows[:j])
                    memo={key:entry['memory']}
                    stored=len(key)+len(canonical(entry['memory']))
                    memory=[]
                detail.append([j,entry['tested'],entry['rejected'],entry['steps'],entry['best']])
                old=j
            if method!='greedy':
                result,info=export(base,rows,entry)
                steps+=info['steps']
                detail.append([info['expansion']['tested'],info['choice']['unique'],info['steps']])
                g=result['primary']
        model=fit(g,rows)
        raw=compile_table(g,model['labels']).dump()
        vm=Program.load(raw)
        answers=[vm.run(list(x)+[0])[-1] for x in probes]
        steps+=sum(len(x) for x,y in rows)+sum(len(x)+1 for x in probes)
        code=canonical([rows,probes])
        encoded=len(raw)+len(canonical(answers))+len(code)
        stored+=len(canonical(rows))
        elapsed=process_time_ns()-t
        out.append(dict(n=n,steps=steps,stored=stored,bytes=encoded,cpu=elapsed,
                        wall=monotonic_ns()-w,vm=digest(raw.encode()),answers=answers,work=detail,
                        paid=digest(code),miss=elapsed>2*10**9 or steps>10**7 or stored>10**6))
        previous=n
    return dict(load=loaded,model=model_bytes,outputs=out)


def one(row,active):
    h,i,k=[row[key] for key in ('group','case','kind')]
    base,hidden=device(row['key'],k)
    host=deploy_from_arrays(hidden['graph'],hidden['labels'])
    paid=row['paid'][:12]+active['purchase']['rows']+row['paid'][16:]
    check(signature(paid)==active['paid'])
    questions=words(row['tape']+18000000,9,64)
    streams={}
    for name,caps in [('multi',CAPS),('final',[32])]:
        order=METHODS.copy()
        Random(str((h,i,name))+'/order').shuffle(order)
        def requests():
            for cap in caps:
                j=16*CAPS.index(cap)
                yield paid[:cap],questions[j:j+16]
        result={m:service(base,h,requests(),m,name) for m in order}
        for j,(prefix,tests) in enumerate(requests()):
            truth=[host(x)[-1] for x in tests]
            for run in result.values():
                rec=run['outputs'][j]
                rec['correct']=0 if rec['miss'] else sum(x==y for x,y in zip(rec['answers'],truth,strict=True))
            a,b=[result[m]['outputs'][j] for m in ('carry','memo')]
            check(a['answers']==b['answers'] and a['vm']==b['vm'] and a['steps']==b['steps'])
            if name=='multi' and len(prefix) in (16,32):
                arm='live' if len(prefix)==16 else 'reopen'
                check(a['vm']==active['results'][str(len(prefix))][arm]['vm'])
        streams[name]=dict(order=order,result=result)
    return dict(group=h,case=i,kind=k,runs=streams,peak=resource.getrusage(0).ru_maxrss)


def run(h):
    check(h in GROUPS)
    allrows=[]
    for panel,active in zip(read(f'panel-{h}'),read(f'probe-{h}-active'),strict=True):
        tmp=TMP/f"service-{h}-{panel['case']}-{panel['kind']}.json"
        if not tmp.exists():
            commit_once(tmp,canonical(one(panel,active)))
        row=json.loads(tmp.read_bytes())
        check(all(row[z]==panel[z] for z in ('group','case','kind')))
        allrows.append(canonical(row)+b'\n')
    commit_once(ROOT/f'service-{h}.xz.b64',base64.b64encode(lzma.compress(b''.join(allrows)))+b'\n')
    print(h,flush=True)


if __name__=='__main__':
    for h in map(int,sys.argv[1:]):
        run(h)
