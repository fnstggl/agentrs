"""Verify every six-action trajectory from paid words and frozen tensors."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys

import torch
import torch.nn.functional as F
from runoff.review import check_flows as c,practice_check as pc,writer_infer as win
from runoff.review.writer_check import panels

check=c.check
BUYERS=('delayed','short','blind','scramble','entropy')
BASE=Path(c.__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def state(root,stage,mode,n,record):
    path=root/stage
    saved=torch.load(path,map_location='cpu',weights_only=True)
    check(saved['count']==n and saved['mode']==mode and record['count']==n,'checkpoint identity')
    check(saved['sha']==record['sha']==win.object_sha([saved['net'],saved['opt']]),'training state')
    check(record['weights']==win.object_sha(saved['net']),'frozen parameters')
    return saved['net']


def models(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    record=read(BASE/'real.json')['training'][-1]['save']
    writer=state(root,'training/real/10000.pt','real',10000,record)
    policies={}
    report=read(BASE/'credit.json')['arms']
    check(set(report)=={'live','blind','scramble'},'credit arms')
    for tag in sorted(report):
        arm=report[tag]
        params=state(root,'credit/'+tag+'.pt',tag,9000,arm['save'])
        check(arm['epochs']==40 and arm['updates']==3600 and len(arm['steps'])==40 and
              arm['width']==(6 if tag=='blind' else 27) and
              arm['parameters']==sum(v.numel() for v in params.values()),'credit structure')
        policies[tag]=params
    return writer,policies


def design():
    words=pc.plan()
    check(words==read(BASE/'practice.json')['x'] and len(set(map(tuple,words)))==32,'offered words')
    endpoints=torch.tensor([[v//18 for v in w[:2]] for w in words[10:]],dtype=torch.long)
    table=torch.from_numpy(panels(words)[0].astype('f'))
    return words,endpoints,table


def visible_pattern(ends,paid):
    n=len(paid)
    a,b=ends.T
    visit=torch.zeros((n,8))
    for j,(u,v) in enumerate(ends.tolist()):
        visit[:,u]+=paid[:,j]
        visit[:,v]+=paid[:,j]
    va,vb=visit[:,a],visit[:,b]
    return torch.stack([paid.sum(dim=1,keepdim=True).expand_as(va)/6,
                        va/4,vb/4,paid.float(),((va+vb)==0).float(),(va-vb).abs()/4],dim=-1)


def features(belief,ends,solo,paid,expect):
    logit,storage,_,delay,gain=belief
    m=logit.exp()
    a,b=ends.T
    blind=visible_pattern(ends,paid)
    q=m.clone()
    q.diagonal(dim1=1,dim2=2).zero_()
    shared=q+q.transpose(1,2)
    pair=shared[:,a,b]
    spread=pair*(1-pair)
    conf=torch.mean(torch.amax(torch.softmax(storage,-1),-1),-1)
    entropy=-(shared*torch.log(torch.maximum(shared,torch.tensor(1e-8)))).sum(-1)
    flow=[q[:,a,b],q[:,b,a],pair,spread,delay.sigmoid()[:,None].expand_as(pair),
          (gain.abs()-1)[:,None].expand_as(pair),(expect[:,10:]/gain[:,None]-25)/10,
          conf[:,a,b],conf[:,b,a]]
    for field in ((solo/gain[:,None]-35)/6,q.sum(-1),q.sum(1),entropy,shared.amax(-1),
                  m.diagonal(dim1=1,dim2=2)):
        flow.extend((field[:,a],field[:,b]))
    return torch.cat((blind,torch.stack(flow,dim=2)),dim=2)


def predict(weights,inputs):
    v=inputs
    for j in (0,2,4):
        k='scorer.'+str(j)
        v=F.linear(v,weights[k+'.weight'],weights[k+'.bias'])
        if j<4:
            v=F.silu(v)
    return v/10


def event(writer,policies,inputs,x,y,policy):
    # x and y contain only what has already been paid.
    words,endpoints,table=inputs
    count=len(x)
    check(10<=count<16 and count==len(y) and x[:10]==words[:10],'prefix')
    taken=[words[10:].index(w) for w in x[10:]]
    check(len(set(taken))==len(taken),'repeated action')
    covered=torch.tensor([[i in taken for i in range(22)]])
    state=win.forward(writer,x,y)
    stamp=c.sha(b''.join(v.numpy().tobytes() for v in state))
    expected=win.estimate(state,table)
    raw=features(state,endpoints,torch.tensor([y[2:10]]),covered,torch.tensor([expected]))
    if policy=='blind':
        value=predict(policies['blind'],visible_pattern(endpoints,covered))[0,:,1]
    elif policy=='entropy':
        value=raw[0,:,9]
    else:
        arm='scramble' if policy=='scramble' else 'live'
        value=predict(policies[arm],raw)[0,:,0 if policy=='short' else 1]
    check(torch.isfinite(value).all(),'finite scores')
    utility=value.tolist()
    chosen=max([i for i in range(22) if i not in taken],key=utility.__getitem__)
    return dict(at=count,index=chosen,limit=32-count,prefix=c.sha([x,y]),state=stamp,
                values=utility,expected=expected[10:]),raw[0,:,8].tolist()


def verify(record,key,writer,policies,setup,tally):
    words,_,_=setup
    g,law,buyer=key
    x,y=record['x'],record['y']
    check(x[:10]==words[:10] and len(x)==len(y)==32 and len(record['events'])==6,'length')
    check(c.bill(x)==record['bill'],'price')
    check(x[16:]==[w for w in words if w not in x[:16]],'forced suffix')
    order=[]
    sq=[]
    for n,observed in enumerate(record['events'],10):
        info,mass=event(writer,policies,setup,x[:n],y[:n],buyer)
        for name in ('at','index','limit','prefix','state','values','expected'):
            check(c.canonical(info[name])==c.canonical(observed[name]),'event '+name)
        check(c.canonical(info)==c.canonical(observed),'unknown event field')
        chosen=info['index']
        active=[i for i in range(22) if i not in order]
        check(x[n]==words[10+chosen] and chosen in active,'action')
        order.append(chosen)
        v=info['values']
        tally.update(decisions=1,forced_negative=int(v[chosen]<0),offered=len(active),
                     ties=int(sum(v[j]==v[chosen] for j in active)>1),
                     mass_above_one=sum(mass[j]>1 for j in active))
        sq.append((info['expected'][chosen]-y[n])**2)
    # Evaluation-side check only after reconstructing the actions.
    model,gain=c.draw(g,law)
    check(c.canonical(y)==c.canonical(c.measurements(model,gain,g,x)),'measured replies')
    tally.update(record['bill'])
    return tuple(order),sum(sq)


@torch.no_grad()
def run(folder,root):
    writer,policies=models(root)
    setup=design()
    charges={k:Counter() for k in BUYERS}
    orders={k:[] for k in BUYERS}
    errors=Counter()
    commitments=[]
    common={}
    for i,(buyer,g,k) in enumerate(product(BUYERS,range(83100,83116),c.KINDS)):
        key=[g,k,buyer]
        receipt=read(folder/f'{i:03}.paid')
        row=receipt['data']
        check(receipt['ix']==key and receipt['sha']==c.sha(row),'purchase record')
        check(min(receipt['cpu'],receipt['wall'])>=0 and receipt['peak']>0,'resource fields')
        check(common.setdefault((g,k),row['y'][:10])==row['y'][:10],'opening noise by index')
        order,err=verify(row,key,writer,policies,setup,charges[buyer])
        orders[buyer].append(order)
        errors[buyer]+=err
        commitments.append(receipt['sha'])
    check(len(set(orders['blind']))==1,'blind reply dependence')
    for buyer in BUYERS:
        charges[buyer]['ordered_sequences']=len(set(orders[buyer]))
        charges[buyer]['distinct_sets']=len({frozenset(q) for q in orders[buyer]})
        charges[buyer]['mean_squared_error']=round(errors[buyer]/480,9)
    return dict(archive=c.sha(commitments),charges=charges,action_digest=c.sha(orders),
                blind=orders['blind'][0],belief_rows=len(commitments)*6,logged_per_field=len(commitments)*6*22)


if __name__=='__main__':
    state_root=Path(sys.argv[2]) if len(sys.argv)>2 else Path('work/.cache/runoff')
    paid=Path(sys.argv[1]) if len(sys.argv)>1 else state_root/'buyers'
    print(c.canonical(run(paid,state_root)).decode())
