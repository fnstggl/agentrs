"""Four changed purchases with immutable, matched pre-purchase histories."""
import base64
from collections import Counter
import json
import lzma
import resource
import sys
from time import process_time,monotonic
import numpy as np
from lab import patch_space,witness
from lab.graph import check
from lab.worlds.patchbay import device
from lab.fieldgate import words
from lab.patch_complete import propose
from lab.patch_probe import ask_next,terminal,encode
from lab.patch_editor import Programs,Tasks,measure,checked
from lab.patch_search import search,signature
from word_agent import deploy_from_arrays
from work.route import canonical,digest,commit_once
from .public_filter import restrict
from .panel import networks,library,interventions,compact,grade,conventional,ARMS,cold
from .teach import TMP,ROOT,GROUPS
from .diagnose import read


def begin(base,paid,net):
    memory=[]
    costs=[]
    for n in (8,10,12):
        _,entry=search(base,paid[:n],net,memory=memory)
        costs.append([signature(entry),entry['steps']])
        memory=entry['memory']
    return costs,entry


def expand(base,paid,current):
    bank,paths,head,bill,f=propose(base,current,paid)
    return bank,head,dict(bill,slate=signature(paths)),paths,f


def conventional_slate(base,paid,last):
    stats=dict(steps=sum(len(w) for w,v in paid))
    if patch_space.base_fit(base,paid) is not None:
        bank=Programs.start(base)
        cache=None
        stats.update(compatible=True)
    else:
        if last is None:
            full=patch_space.candidates(base)
            ok,cost=patch_space.screen(base,full,paid)
            cache,d=restrict(base,ok)
            stats.update(tried=len(full),filtered=d)
            cost+=d.get('pair_edges',0)+d.get('refinement_edges',0)
        else:
            cache,cost=patch_space.screen(base,last,paid[-1:])
            stats.update(tried=len(last))
        check(len(cache)>0)
        represent=np.unique(cache,axis=0)
        table=represent[:,:-1].astype(np.int16).reshape(len(represent),-1,4)
        n=len(base['graph'])
        lights=np.empty((len(table),n+1),np.int16)
        lights[:,:n]=base['labels']
        lights[:,n]=np.where(represent[:,-1]<4,represent[:,-1].astype(np.int16),-2)
        count=n+(lights[:,n]>=0).astype(np.int16)
        bank=Programs(table,lights,count,np.zeros_like(table,bool))
        stats.update(compatible=False,survived=len(cache),distinct=len(table),
                     slate=digest(represent.tobytes()))
        stats['steps']+=cost
    task=Tasks.pack(paid)
    stats['steps']+=len(bank.count)*task.x.size
    head=measure(bank,task).head
    return bank,head,stats,cache


def purchase(base,prefix,ask,tape,net):
    check(len(prefix)==12)
    paid=list(prefix)
    log=[]
    cache=None
    start=[] if net is None else None
    if net is not None:
        start,current=begin(base,paid,net)
    steps=sum(r[1] for r in start)
    for turn in range(4):
        if net is not None:
            bank,head,info,_,_=expand(base,paid,current)
            compatible=current['compatible']
        else:
            bank,head,info,cache=conventional_slate(base,paid,cache)
            compatible=info['compatible']
        exp=ask_next(bank,head,paid,735191*tape+turn,compatible)
        steps+=info['steps']+sum(exp['cost'].values())
        entry=dict(info=info,forecast=exp,prefix=signature(paid))
        # Bind the partition and proposal set before the host responds.
        entry['commitment']=signature(entry)
        w=exp['word']
        y=list(ask(w))
        entry['match']=exp['reply'].count(encode(y))
        paid.append([w,y])
        if net is not None:
            _,current=search(base,paid,net,memory=current['memory'])
            steps+=current['steps']
            entry['updated']=compact(current)
        log.append(entry)
    return dict(prefix=start,events=log,steps=steps,rows=paid[12:])


def retrace(base,paid,net,old):
    costs,entry=begin(base,paid,net)
    steps=sum(c[1] for c in costs)
    if old:
        caps=(14,16)
    else:
        caps=(13,14,15,16)
    out=[]
    for n in caps:
        _,entry=search(base,paid[:n],net,memory=entry['memory'])
        out.append(signature(entry))
        steps+=entry['steps']
    return entry,dict(start=costs,suffix=out,steps=steps)


def export(base,paid,entry):
    bank,head,info,paths,f=expand(base,paid,entry)
    i,chosen=terminal(bank,head,entry['compatible'])
    j=int(f[:,18].argmax())
    check(bank.graph(i)==checked(base,paths[i])['graph'])
    return dict(primary=bank.graph(i),table=bank.graph(j),seed=bank.graph(0)),dict(
        expansion=info,choice=chosen,table=j,script=paths[i],
        steps=info['steps']+sum(chosen['cost'].values()))


def evaluate(base,paid,nets,hidden,buyer,proof):
    # All selection procedures see the same ordered observations.
    t=process_time()
    model=nets['delayed']
    live,work=retrace(base,paid[:16],model,False)
    if buyer=='active':
        check(work['start']==proof['prefix'])
        check(work['suffix']==[e['updated']['signature'] for e in proof['events']])
    output,info=export(base,paid[:16],live)
    graphs=dict(live=output['primary'],table=output['table'],seed=output['seed'],
                start=base['graph'],**interventions(base,info['script']))
    bills=dict(live=dict(work=work,choice=info,cpu=process_time()-t,steps=work['steps']+info['steps']))
    if buyer=='original':
        t=process_time()
        before,trace=retrace(base,paid[:16],model,True)
        prev,z=export(base,paid[:16],before)
        graphs.update({k+'_stride2':v for k,v in prev.items()})
        bills['stride2']=dict(cpu=process_time()-t,work=trace,choice=z,steps=trace['steps']+z['steps'])
    for name in ('zero','shuffle'):
        t=process_time()
        alt,trace=retrace(base,paid[:16],nets[name],False)
        ablated,z=export(base,paid[:16],alt)
        graphs[name+'_sequential']=ablated['primary']
        bills[name+'_sequential']=dict(cpu=process_time()-t,work=trace,choice=z,steps=trace['steps']+z['steps'])
    if buyer=='active':
        t=process_time()
        identity,audit=retrace(base,paid[:16],model,False)
        again,v=export(base,paid[:16],identity)
        check(v==info and audit==work and again==output)
        graphs['identity']=again['primary']
        bills['identity']=dict(cpu=process_time()-t,steps=work['steps']+info['steps'])
    results={}
    for n in (16,32):
        rows=paid[:n]
        end='' if n==16 else '32'
        def add(key,g,info):
            graphs[key+end]=g
            bills[key+end]=dict(info,cpu=process_time()-tick)
        # Original acquisition has already paid and recorded all cold
        # comparisons. Re-score just the new rule and the original seed.
        if buyer!='original':
            for arm in ARMS:
                tick=process_time()
                g,c=cold(base,rows,nets,arm)
                add(arm,g,compact(c))
                if arm=='wide':
                    tick=process_time()
                    alt,z=export(base,rows,c)
                    add('wide_vote',alt['primary'],z)
                    graphs['wide_table'+end]=alt['table']
            tick=process_time()
            add('library',*library(base,rows))
            tick=process_time()
            g,_,counts=witness.solve(base,rows,limit=15000)
            add('witness',g,counts)
            rivals,bills['enumerate'+end]=conventional(base,rows)
            graphs.update({arm+end:g for arm,g in rivals.items()})
            if n==32:
                for label,observed in (('reopen',rows),('repeat',rows[:16]*2),('omit',rows[:24])):
                    tick=process_time()
                    g,c=search(base,observed,model,memory=live['memory'])
                    alt,z=export(base,observed,c)
                    graphs[label]=alt['primary']
                    graphs[label+'_seed']=g
                    bills[label]=dict(search=compact(c),choice=z,steps=c['steps']+z['steps'],
                                      cpu=process_time()-tick)
        graphs['reference']=hidden['graph']
        tick=process_time()
        results[str(n)]=grade(graphs,rows,hidden)
        bills['grade'+str(n)]=dict(cpu=process_time()-tick)
    for name,r in results['16'].items():
        check(r['hash']==results['32'][name]['hash'])
    return dict(bills=bills,graphs=graphs,results=results)


def experiment(row,nets,buyer):
    tick,wall=process_time(),monotonic()
    h,i,k=(row[key] for key in ('group','case','kind'))
    base,hidden=device(row['key'],k)
    check(base==row['base'])
    tape=row['tape']
    ask=deploy_from_arrays(hidden['graph'],hidden['labels'])
    prefix=row['paid'][:12]
    check(all(list(ask(w))==list(y) for w,y in prefix))
    extended=buyer!='original'
    if extended:
        net={'active':nets['delayed'],'zero':nets['zero'],'public':None}[buyer]
        t=process_time()
        proof=purchase(base,prefix,ask,tape,net)
        cpu=process_time()-t
        audit=None
        if buyer=='active':
            t=process_time()
            stream=iter(proof['rows'])
            def replay(w):
                u,y=next(stream)
                check(w==u)
                return y
            duplicate=purchase(base,prefix,replay,tape,net)
            audit=dict(cpu=process_time()-t,signature=signature(duplicate))
            check(duplicate==proof)
        paid=prefix+proof['rows']
        check(len({tuple(w) for w,_ in paid[8:]})==8)
        paid.extend([[list(w),list(ask(w))] for w in words(tape,7,16)])
        check(paid[16:]==row['paid'][16:])
    else:
        proof=cpu=audit=None
        paid=row['paid']
    check(len(paid)==32 and sum(len(w) for w,y in paid)==200)
    result=evaluate(base,paid,nets,hidden,buyer,proof)
    if not extended:
        check(result['graphs']['seed_stride2']==row['graphs']['live'])
    if buyer in ('active','original'):
        for j,(sha,_) in enumerate(result['bills']['live']['work']['start']):
            archived={a:b for a,b in row['path'][j].items() if a not in ('graph','forecasts')}
            check(signature(archived)==sha)
    return dict(group=h,case=i,kind=k,buyer=buyer,paid=signature(paid),purchase=proof,
                buying_cpu=cpu,audit=audit,**result,cpu=process_time()-tick,wall=monotonic()-wall,
                peak=resource.getrusage(0).ru_maxrss)


BUYERS=('original','active','zero','public')


def casefile(h,i,k,b):
    return TMP/f'probe-{h}-{i}-{k}-{b}.json'


def run(h,archive):
    check(h in GROUPS)
    nets=None if archive else networks(h)
    data={b:[] for b in BUYERS}
    for row in read('panel-'+str(h)):
        i,k=row['case'],row['kind']
        for b in BUYERS:
            f=casefile(h,i,k,b)
            if not archive and not f.exists():
                commit_once(f,canonical(experiment(row,nets,b)))
            unit=json.loads(f.read_bytes())
            check((h,i,k,b)==tuple(unit[j] for j in ('group','case','kind','buyer')))
            if archive:
                data[b].append(canonical(unit)+b'\n')
        if k=='relabel':
            print(h,i,flush=True)
    if archive:
        for b,v in data.items():
            check(len(v)==64)
            commit_once(ROOT/f'probe-{h}-{b}.xz.b64',base64.b64encode(lzma.compress(b''.join(v)))+b'\n')


if __name__=='__main__':
    archive=sys.argv[1]=='archive'
    for h in GROUPS if archive else map(int,sys.argv[1:]):
        run(h,archive)
