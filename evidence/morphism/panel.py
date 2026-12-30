"""Larger-board development panel. No kind, seed or target graph enters the editor."""
import base64
import json
import lzma
import sys
import resource
from time import process_time,monotonic
from random import Random
from copy import deepcopy
import numpy as np
from lab.graph import check
from lab import dialogue,witness,patch_space
from lab.worlds.patchbay import device
from lab.patch_search import search
from lab.patch_editor import checked
from lab.field_panel import KINDS
from lab.fieldgate import words,quality
from lab.export import compile_table
from lab.retain import pool
from lab.refit import geometry
from word_agent import deploy_from_arrays
from work.route import canonical,digest,commit_once
from .screen import fit,run
from .public_filter import restrict
from .teach import TMP,ROOT,GROUPS,load

TAPES=Random(491367).sample(range(2000000,3000000),128)
ARMS=('cold','wide','reverse','edges','random','greedy','immediate','shuffle','zero','hundred','thousand')


def networks(h):
    return dict(delayed=load(h),immediate=load(h,'immediate'),shuffle=load(h,'shuffle'),
          zero=load(h,n=0),hundred=load(h,n=100),thousand=load(h,n=1000))


def library(base,paid):
    n=len(base['graph'])
    tables=pool(base)[:,:n]
    ix=np.arange(len(tables))
    tally=np.zeros((len(tables),n,4),np.int16)
    for word,v in paid:
        s=np.zeros(len(tables),int)
        tally[ix,s,v[0]]+=1
        for a,y in zip(word,v[1:]):
            s=tables[ix,s,a]
            tally[ix,s,y]+=1
    hits=tally.max(2).sum(1)
    return tables[hits.argmax()].tolist(),dict(steps=len(tables)*sum(len(w) for w,y in paid),
                         tested=len(tables),ties=int((hits==hits.max()).sum()))


def operate(base,paid,model):
    memory=[]
    log=[]
    for n in (8,10,12,14,16):
        current,entry=search(base,paid[:n],model,memory=memory)
        check(current==checked(base,entry['selected'])['graph'])
        memory=entry['memory']
        entry['graph']=current
        if n<16:
            predictor=fit(current,paid[:n])
            entry['forecasts']=[run(predictor,w) for w,_ in paid[n:n+2]]
        log.append(entry)
    return log


def interventions(base,edits):
    z=checked(base,edits)['graph']
    cut=deepcopy(z)
    if edits:
        u,a=edits[0][1:3]
        cut[u][a]=base['graph'][u][a]
    order=list(range(len(z)))
    order[1:3]=[2,1]
    sham=[[order[v] for v in z[i]] for i in order]
    restored=checked(base,edits)['graph']
    return dict(cut=cut,sham=sham,restore=restored)


def cold(base,paid,models,k):
    mode=k if k in ('random','edges','greedy') else 'learned'
    return search(base,paid[::-1] if k=='reverse' else paid,models.get(k,models['delayed']),
                  mode,width=40 if k=='wide' else 8)


def compact(record):
    return dict(signature=digest(canonical(record)),**{k:v for k,v in record.items() if k!='levels'})


def conventional(base,paid):
    t=process_time()
    if patch_space.base_fit(base,paid) is not None:
        return dict.fromkeys(('broad','first','filtered','filtered_first'),base['graph']),dict(
                cpu=process_time()-t,base=True,steps=sum(len(w) for w,_ in paid))
    full=patch_space.candidates(base)
    bank,cost=patch_space.screen(base,full,paid)
    broad,info,_=patch_space.solve(base,paid,bank,len(full))
    cut,charge=restrict(base,bank)
    filtered,info2,_=patch_space.solve(base,paid,cut,len(full))
    return dict(broad=broad['main'],first=broad['first'],filtered=filtered['main'],
          filtered_first=filtered['first']),dict(cpu=process_time()-t,base=False,
          filter=charge,broad=info,filtered=info2,steps=cost)


def grade(gs,paid,hidden):
    result={}
    for name,g in gs.items():
        model=fit(g,paid)
        raw=compile_table(g,model['labels']).dump()
        q,all_words=quality(model,hidden)
        result[name]=dict(hash=digest(geometry(model).encode()),vm=digest(raw.encode()),
               size=len(raw),labels=model['labels'],correct=round(q*4**9),exact=all_words)
    for name in ('identity','restore'):
        check(result[name]==result['live'])
    check(result['sham']['correct']==result['live']['correct'] and
          result['sham']['exact']==result['live']['exact'])
    return result


def experiment(h,i,k,models):
    tic,wall=process_time(),monotonic()
    seed=967600+100*h+i
    tape=TAPES[h*16+i]
    base,hidden=device(seed,k)
    ask=deploy_from_arrays(hidden['graph'],hidden['labels'])
    initial=[(w,ask(w)) for w in words(tape,5,8)]
    buyer,paid=dialogue.session(base,initial,ask,tape,[0]*7,'fixed')
    paid.extend((w,ask(w)) for w in words(tape,7,16))
    check(len(paid)==32 and sum(len(w) for w,v in paid)==200)
    model=models['delayed']
    begin=process_time()
    path=operate(base,paid[:16],model)
    elapsed=process_time()-begin
    begin=process_time()
    again=operate(base,paid[:16],load(h))
    audit=dict(cpu=process_time()-begin,digest=digest(canonical(again)))
    check(audit['digest']==digest(canonical(path)))
    last=path[-1]
    gs=dict(live=last['graph'],identity=again[-1]['graph'],start=base['graph'],
            **interventions(base,last['selected']))
    bills=dict(live=dict(cpu=elapsed,steps=sum(x['steps'] for x in path)))
    results={}
    for n in (16,32):
        suffix='' if n==16 else '32'
        subset=paid[:n]
        for arm in ARMS:
            begin=process_time()
            gs[arm+suffix],info=cold(base,subset,models,arm)
            bills[arm+suffix]=dict(compact(info),cpu=process_time()-begin)
        begin=process_time()
        gs['library'+suffix],stats=library(base,subset)
        bills['library'+suffix]=dict(stats,cpu=process_time()-begin)
        begin=process_time()
        g,_,stats=witness.solve(base,subset,limit=15000)
        bills['witness'+suffix]=dict(stats,cpu=process_time()-begin)
        gs['witness'+suffix]=g
        proposals,bills['enumerate'+suffix]=conventional(base,subset)
        gs.update({label+suffix:graph for label,graph in proposals.items()})
        if n==16:
            gs['buyer']=buyer['graph']
        else:
            for tag,data in (('reopen',paid),('repeat',paid[:16]*2),('suppress',paid[:24])):
                begin=process_time()
                gs[tag],record=search(base,data,model,memory=last['memory'])
                bills[tag]=dict(compact(record),cpu=process_time()-begin)
        gs['reference']=hidden['graph']
        results[str(n)]=grade(gs,subset,hidden)
    for arm,row in results['16'].items():
        check(row['hash']==results['32'][arm]['hash'])
    return dict(group=h,case=i,key=seed,tape=tape,kind=k,base=base,paid=paid,buyer=buyer,
           path=path,audit=audit,graphs=gs,bills=bills,results=results,cpu=process_time()-tic,
           wall=monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)


def path(h,i,k):
    return TMP/f'panel-{h}-{i}-{k}.json'


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    for h in GROUPS if save else map(int,sys.argv[1:]):
        check(h in GROUPS)
        nets=None if save else networks(h)
        data=[]
        for i in range(16):
            for k in KINDS:
                f=path(h,i,k)
                if not save and not f.exists():
                    commit_once(f,canonical(experiment(h,i,k,nets)))
                row=json.loads(f.read_bytes())
                check((h,i,k)==(row['group'],row['case'],row['kind']))
                data.append(canonical(row)+b'\n')
            print(h,i,flush=True)
        if save:
            commit_once(ROOT/f'panel-{h}.xz.b64',base64.b64encode(lzma.compress(b''.join(data)))+b'\n')
