"""Read-only reconstruction from measured practice, excluding the simulator and learner."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
import torch

from aliases.review import training_audit as a

LABELS=('practice','practice-check')
FIELDS=('v','advantages','k','pred','reply')
POSITIONS=torch.arange(10)
PAIRS=[(POSITIONS-d)%10 for d in (1,5)]


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def condition(root,train,cache):
    receipt=a.unpack(root,'train-true')[0]['checks']['3000']
    if cache:
        saved=torch.load(cache/'true'/'3000.pt',map_location='cpu',weights_only=True)
        a.check(saved['arm']=='true' and saved['step']==3000,'condition snapshot')
        p=saved['model']
    else:
        p=a.initial()
        m=a.adam(p)
        for step in range(1,3001):
            a.step_update(p,m,train,step,'true')
    a.check(a.signature(p)==receipt['hash'],'condition identity')
    return p


def usage(rows):
    count=Counter()
    for i,(masks,bits) in enumerate(rows):
        n=(4,8,12)[i//6%3]
        a.check(len(masks)==30 and len(bits)==32 and n+10<=22,'paid extent')
        candidate=masks[n:n+10]
        count['support_'+str(n)]+=1
        count['used_support']+=n
        count['unused_after_openings']+=22-(n+10)
        count['candidate_repeats']+=10-len(set(candidate))
        count['episodes_repeating_candidate']+=len(set(candidate))<10
        count['candidate_already_in_support']+=sum(m in masks[:n] for m in candidate)
        count['future_in_candidates']+=sum(m in candidate for m in masks[-8:])
        count['future_in_support']+=sum(m in masks[:n] for m in masks[-8:])
        for j in range(10):
            count['same_companion_mask']+=candidate[j-1]==candidate[j-5]
            count['same_as_candidate_mask']+=sum(candidate[h]==candidate[j] for h in (j-1,j-5))
    for key,multiple in dict(openings=2,choices=10,future=8,paid=32,ordered_pairs=20,
                               distinct_unordered_pairs=15,writer_inputs=41,
                               brier_predictions=320).items():
        count[key]=multiple*len(rows)
    return count


def predict(coeff,questions):
    return torch.sigmoid(torch.bmm(coeff,questions.transpose(1,2)))*.875+.0625


def measurements(basis,answers,n):
    flags=basis[:,:n]
    sum0=flags.sum(1)
    sum1=(flags*(2*answers[:,:n]-1).unsqueeze(-1)).sum(1)
    return torch.stack((sum0,sum1),-1)


def read(p,totals,k):
    scale=torch.tensor(k,dtype=torch.float32).sqrt()
    values=a.forward(p,totals.reshape(-1,79,2)/scale)
    return values.reshape(*totals.shape[:-2],79)


def descriptors(masks,k,current,positive,negative):
    probability=(current*masks).sum(-1).sigmoid()*.875+.0625
    size=masks[:,:,1:13].mean(-1)
    out=[size,probability,probability*(1-probability),torch.full_like(size,k/30.)]
    for coeff in (current,positive,negative,positive-negative):
        out.append(coeff[:,:,0])
        for block in (slice(1,13),slice(13,79)):
            part=coeff[:,:,block]
            out.extend(((part*masks[:,:,block]).sum(-1),part.sum(-1),
                        torch.sqrt((part*part).sum(-1)),part.abs().max(-1).values))
    for branch in (positive,negative):
        change=branch-current
        out.extend(((change*change).sum(-1),(current*change).sum(-1)))
    return torch.stack(out,dim=-1),probability


@torch.no_grad()
def branches(p,basis,answers,n):
    choices=basis[:,n:n+10]
    totals=measurements(basis,answers,n)
    base=read(p,totals,n).unsqueeze(1).expand(-1,10,-1)
    possible=[]
    for sign in (1,-1):
        hypothetical=torch.stack((choices,sign*choices),-1)
        possible.append(read(p,totals.unsqueeze(1)+hypothetical,n+1))
    v,prior=descriptors(choices,n,base,*possible)
    reply=answers[:,n:n+10]
    actual=torch.where(reply.unsqueeze(2)==1,possible[0],possible[1])
    def risk(coeff):
        differences=predict(coeff,basis[:,22:])-answers[:,None,22:]
        return (differences*differences).mean(2)
    after=risk(actual)
    immediate=risk(base)-after
    gain=[]
    for partner in PAIRS:
        # The reference branch gets the same measured companion on its own.
        unweighted=choices+choices[:,partner]
        signed=choices*(2*reply[:,:,None]-1)+choices[:,partner]*(2*reply[:,partner,None]-1)
        both=read(p,totals[:,None]+torch.stack((unweighted,signed),-1),n+2)
        gain.append(after[:,partner]-risk(both))
    delayed=torch.stack(gain).mean(0)
    return dict(v=v,advantages=torch.stack((immediate,delayed),-1),pred=prior,reply=reply)


def audit_cache(path,expected,receipt):
    def load(filename):
        with np.load(filename,allow_pickle=False) as z:
            return dict(z)
    a.check(path.stat().st_size==receipt['bytes'],'cache bytes')
    joined=load(path)
    a.check(set(joined)==set(FIELDS)|{'cpu','wall'},'cache fields')
    for key in FIELDS:
        a.check(np.array_equal(joined[key],expected[key].numpy()),'cache '+key)
    for key in ('cpu','wall'):
        costs=joined[key]
        a.check(np.all(costs>0) and float(costs.sum())==receipt[key],'recorded cost')
    for i in range(0,len(joined['k']),100):
        chunk=load(path.with_suffix('')/f'{i}.npz')
        a.check(set(chunk)==set(joined),'chunk fields')
        for key in joined:
            wanted=joined[key][i:i+100] if key in FIELDS else joined[key][i//100:i//100+1]
            a.check(np.array_equal(chunk[key],wanted),'chunk '+key)


def reconstruct(p,dataset,name,root,cache):
    (x,y),rows,identity=dataset
    bound=json.loads((root/('credit-'+name+'.json')).read_bytes())
    a.check(len(rows)==bound['episodes'] and a.signature(p)==bound['weights'],'provenance')
    n=torch.tensor([(4,8,12)[i//6%3] for i in range(len(rows))])
    outputs={'k':n}
    for start in range(0,len(rows),100):
        for k in (4,8,12):
            indices=torch.where(n[start:start+100]==k)[0]+start
            values=branches(p,x[indices],y[indices],k)
            for field,value in values.items():
                if field not in outputs:
                    outputs[field]=torch.empty((len(rows),*value.shape[1:]))
                outputs[field][indices]=value
    hashes={key:a.digest(z.numpy().tobytes()) for key,z in outputs.items()}
    for key in FIELDS:
        a.check(hashes[key]==bound['hashes'][key],name+' '+key+' hash')
    if cache:
        audit_cache(cache/'credit'/(name+'.npz'),outputs,bound)
    summary=dict(tape=identity,hashes=hashes,condition=a.signature(p),counts=usage(rows),
                 stored_cpu=bound['cpu'],stored_wall=bound['wall'],stored_peak_kib=bound['peak'])
    return summary,(outputs['v'],outputs['advantages'])


def all_data(root,cache=None):
    train,held=(a.dataset(root,k) for k in LABELS)
    a.check((len(train[1]),len(held[1]))==(10000,500),'split')
    p=condition(root,train[0],cache)
    results={}
    data=[]
    for name,ds in zip(LABELS,(train,held)):
        results[name],vectors=reconstruct(p,ds,name,root,cache)
        data.append(vectors)
    return results,data


if __name__=='__main__':
    configure()
    print(a.canonical(all_data(*map(Path,sys.argv[1:]))[0]).decode())
