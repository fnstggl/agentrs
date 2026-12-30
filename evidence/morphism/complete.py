"""A new edit after apparent agreement, selected from practice utility."""
import base64
import copy
import json
import lzma
from time import process_time,monotonic
import sys
import numpy as np
import torch
from torch import nn
from lab.graph import check
from lab.patch_complete import propose
from lab.patch_search import search
from lab.patch_editor import Tasks,utility,checked
from lab.patch_space import split
from lab.worlds.patchbay import device
from lab.fieldgate import quality
from lab.refit import geometry
from work.route import canonical,digest,commit_once
from work.teach import hash_model
from .screen import fit
from .diagnose import read
from .practice import experience,GROUPS
from .teach import ROOT,TMP,load


def data(h):
    counts=[]
    x,y=[],[]
    steps=0
    for j in range(1000):
        base,paid,future=experience(h,j)
        subset=paid[:(8,12,16)[j%3]]
        _,path=search(base,subset,None,'greedy')
        bank,scripts,head,bill,f=propose(base,path,subset)
        truth=utility(bank,head,Tasks.pack(future))
        counts.append(len(f))
        steps+=path['steps']+bill['steps']+bank.count.size*32*9
        x.append(f)
        y.append(truth)
    return x,y,counts,steps


def train(h):
    t=process_time()
    x,y,counts,steps=data(h)
    elapsed=process_time()-t
    stats=dict(h=h,count=sum(counts),vary=sum(i>1 for i in counts),steps=steps,gather=elapsed,
          features=digest(np.vstack(x).tobytes()),goals=digest(np.concatenate(y).tobytes()))
    nets={}
    for challenge in ('learned','shuffled'):
        torch.manual_seed(369615+h)
        net=nn.Sequential(nn.Linear(22,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        opt=torch.optim.AdamW(net.parameters(),lr=.003)
        metrics=[]
        for epoch in range(8):
            for i in range(0,len(x),25):
                f=torch.from_numpy(np.vstack(x[i:i+25]))
                outcomes=y[i:i+25]
                z=np.concatenate(outcomes if challenge=='learned' else
                                [np.roll(a,1) for a in outcomes])
                sizes=counts[i:i+25]
                ix=torch.from_numpy(np.repeat(np.arange(len(sizes)),sizes))
                size=torch.tensor(sizes,dtype=torch.float32)
                def center(v):
                    mean=torch.zeros(len(size)).index_add(0,ix,v)/size
                    return v-mean[ix]
                opt.zero_grad()
                pred=net(f).flatten()
                label=torch.tensor(z,dtype=torch.float32)
                error=center(pred)-center(label)
                loss=((error**2+.1*(pred-label)**2)/size[ix]).sum()/len(size)
                loss.backward()
                opt.step()
                metrics.append(float(loss.detach()))
        nets[challenge]=net.eval()
        stats[challenge]=dict(hash=hash_model(net),loss=np.mean(metrics).item())
    stats['cpu']=process_time()-t
    return nets,stats


def slate(base,paid,prior,models):
    bank,paths,head,bill,features=propose(base,prior,paid)
    with torch.no_grad():
        scores={k:net(torch.from_numpy(features)).flatten().numpy() for k,net in models.items()}
    scores['vote']=features[:,18]
    scores['random']=np.random.default_rng(99813).random(len(paths))
    indices={k:int(v.argmax()) for k,v in scores.items()}
    indices['seed']=0
    indices['earlier_only']=int(scores['learned'][:bill['seed']].argmax())
    selected={}
    for key,i in indices.items():
        graph=checked(base,paths[i])['graph']
        check(graph==bank.graph(i))
        selected[key]=graph
    info=dict(bill=bill,indices=indices,selected={k:paths[i] for k,i in indices.items()},
               features=digest(features.tobytes()),slate=digest(canonical(paths)),
               scores={k:digest(np.array(v,dtype='<f8').tobytes()) for k,v in scores.items()})
    return selected,info,(bank,head)


def coverage(target,allcand):
    bank,head=allcand
    if bank.table.shape[1]<len(target['graph']):
        return []
    return [j for j,n in enumerate(bank.count) if n>=len(target['graph']) and
            split(dict(graph=bank.graph(j),labels=head[j,:n].tolist()),target) is None]


def compare(r,nets):
    t=process_time()
    base=r['base']
    paid=r['paid']
    graphs={}
    caps,proposals,candidates={},{},{}
    for n in (16,32):
        suffix='' if n==16 else '32'
        prefix=paid[:n]
        for key,entry in (('live',r['path'][-1] if n==16 else r['bills']['reopen']),
                           ('cold',r['bills']['wide'+suffix])):
            start=process_time()
            result,info,allcand=slate(base,prefix,entry,nets)
            tag=key+suffix
            proposals[tag]=dict(info,cpu=process_time()-start)
            candidates[tag]=allcand
            for arm,g in result.items():
                graphs[tag+'_'+arm]=g
    # No hidden graph exists in the candidate-generation call.
    target=device(r['key'],r['kind'])[1]
    hits={tag:coverage(target,c) for tag,c in candidates.items()}
    for n in (16,32):
        outputs={}
        cache={}
        for tag,g in graphs.items():
            if n==16 and '32' in tag:
                continue
            code=digest(geometry(dict(graph=g)).encode())
            if code not in cache:
                model=fit(g,paid[:n])
                v,e=quality(model,target)
                cache[code]=dict(hash=code,head=model['labels'],correct=round(v*4**9),exact=e)
            outputs[tag]=cache[code]
        for tag,original in [('live_seed','live'),('cold_seed','wide')]:
            check(outputs[tag]['correct']==r['results'][str(n)][original]['correct'])
            check(outputs[tag]['hash']==r['results'][str(n)][original]['hash'])
        caps[str(n)]=outputs
    return dict(group=r['group'],case=r['case'],kind=r['kind'],paid=digest(canonical(paid)),
              proposals=proposals,hits=hits,caps=caps,cpu=process_time()-t)


def run(h):
    path=TMP/f'complete-{h}.json'
    if not path.exists():
        start=monotonic()
        nets,stats=train(h)
        cases=[compare(r,nets) for r in read('panel-'+str(h))]
        commit_once(path,canonical(dict(stats=stats,cases=cases,wall=monotonic()-start)))
    print(h,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        data=b''.join((TMP/f'complete-{h}.json').read_bytes()+b'\n' for h in GROUPS)
        commit_once(ROOT/'complete.xz.b64',base64.b64encode(lzma.compress(data))+b'\n')
    else:
        for h in map(int,sys.argv[1:]):
            check(h in GROUPS)
            run(h)
