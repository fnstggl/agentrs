"""Read every practice block, reconstruct investments and replay each selector."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import math
import gzip
import json
import numpy as np
import torch
from torch import nn
if __package__:
    from . import returns_review as r
else:
    import returns_review as r


def fee(v):
    r.expect(set(v)=={'cpu','wall','kib'} and all(math.isfinite(q) and q>=0 for q in v.values())
             and type(v['kib']) is int and v['kib']>0,'telemetry')


def read(path,manifest):
    with np.load(path,allow_pickle=False) as f:
        r.expect(sorted(f.files)==sorted(['info',*r.SHAPES]),'files')
        info=json.loads(f['info'].tobytes())
        data={k:f[k] for k in r.SHAPES}
    r.expect(sorted(info['seals'])==sorted(data),'seal entries')
    for name,v in data.items():
        r.expect((v.shape,v.dtype.name)==r.SHAPES[name] and r.sha(v)==info['seals'][name],'array seal')
    # The local files may be independently regenerated, with different timings.
    for k,v in info.items():
        if k in ('load','buy','fit'):
            fee(v)
            fee(manifest[k])
        else:
            r.expect(manifest[k]==v,('block metadata',k))
    return data


def inspect(root,g,i,prior,report,stat):
    d=read(root/'returns'/str(g)/f'{i}.npz',report)
    h,weights=prior
    r.expect(report['prior']==h and (report['group'],report['block'])==(g,i),'prior ancestry')
    r.expect(report['charge']==dict(orders=3200,resets=3200,tokens=25600,fields=76800,
                 replies=25600,requests=3200,actions=32000),'price')
    x=r.schedule(g,i)
    y=r.answers(x,g,i)
    r.expect(np.array_equal(x,d['inputs']) and np.array_equal(y,d['replies']),'paid')
    with torch.no_grad():
        raw=r.frozen(weights,x[:,:16],y[:,:16])
    r.expect(np.array_equal(raw,d['weights']),('source',g,i,int(np.sum(raw!=d['weights']))))
    idx,feat,loss=r.evaluate(raw,x,y,stat)
    mask=idx==np.arange(72)
    counts=mask.sum(1)
    r.expect(np.array_equal(d['mask'],mask) and report['viable']==counts.tolist(),'earliest token')
    r.expect(np.all(mask[:,0]) and np.all(mask[np.arange(100)[:,None],idx]),'representatives')
    de=np.abs(feat-d['features'])
    dl=np.abs(loss-d['loss'])
    r.expect(np.all(de<=5e-7),('feature',g,i,float(de.max()),np.unique(np.where(de>5e-7)[2])))
    r.expect(np.all(dl<=3e-13),('paid loss',g,i,float(dl.max())))
    logged=d['loss']
    r.expect(np.array_equal(logged,logged[np.arange(100)[:,None],idx]),'duplicate loss')
    first=logged[:,0]
    taken=np.where(mask[:,:,None],logged,np.inf)
    best=taken.mean(2).argmin(1)
    r.expect(best.tolist()==report['best'] and np.array_equal(best,logged.mean(2).argmin(1)),'unmasked tie')
    r.expect(report['mean']==first.mean(0).tolist() and
             report['floor']==taken.min(1).mean(0).tolist(),'block statistics')
    stat['max_feature_delta']=max(float(de.max()),stat['max_feature_delta'])
    stat['max_return_delta']=max(float(dl.max()),stat['max_return_delta'])
    stat.update(cases=100,features=int(np.sum(de>0)),unique=int(mask.sum()),
        duplicates=int((~mask).sum()),negative_anchors=int((raw[:,8,0,0]<0).sum()),
        masked_best=int((~mask[np.arange(100),best]).sum()),
        split_floor=int(np.sum(taken.argmin(1)[:,0]!=taken.argmin(1)[:,1])),
        perturbed_minimum=int(np.sum(best!=np.where(mask,loss.mean(2),np.inf).argmin(1))))
    for k in np.unique(counts):
        stat['size_'+str(k)]+=int((counts==k).sum())
    return d['features'],d['mask'],d['loss']


def load_data(root,g,manifests,prior,stats):
    blocks=[inspect(root,g,i,prior,h,stats['train' if i<20 else 'held']) for i,h in enumerate(manifests)]
    x,m,loss=[np.concatenate(it) for it in zip(*blocks,strict=True)]
    # Fit normalization on all kept alternatives from training only.
    used=x[:2000][m[:2000]].astype('f8')
    mu=used.mean(axis=0).astype('f4')
    sd=np.clip(used.std(axis=0),.001,None).astype('f4')
    n=np.clip((x-mu)/sd,-8,8)
    return n,m,loss,mu,sd


def labels(mode,mask,loss):
    costs=loss[:,:,0] if mode=='early' else (loss[:,:,0]+loss[:,:,1])*.5
    vals=costs[:,0,None]-costs
    if mode=='misplaced':
        for row,use in zip(vals,mask,strict=True):
            valid=np.flatnonzero(use)
            row[valid]=row[np.r_[valid[-1],valid[:-1]]]
    return (vals*100).astype('f4')


def assessment(pred,mask,held):
    c=held.mean(axis=2)
    picks=[]
    for score,v in zip(pred,mask,strict=True):
        picks.append(int(max(np.flatnonzero(v),key=score.__getitem__)))
    chosen=c[np.arange(len(c)),picks]
    lo=np.array([min(x[m]) for x,m in zip(c,mask,strict=True)])
    ref=c[:,0]
    d=dict(choices=picks,ceiling=lo.tolist(),error=chosen.tolist(),first=ref.tolist(),
           best=int(np.sum(chosen==lo)),regret=float(np.mean(chosen-lo)),correct=int(np.sum(chosen<ref)),
           worse=int(np.sum(chosen>ref)),seal=r.sha(pred))
    return d,dict(regret=d['regret'],best=d['best'],improved=d['correct'],worse=d['worse'],
           baseline=float(ref.mean()),selected=float(chosen.mean()),ceiling=float(lo.mean()),
           invalid_unmasked=int(np.sum(~mask[np.arange(len(mask)),pred.argmax(axis=1)])),
           retained_zero=int(np.sum(np.array(picks)==0)))


def tensors(model):
    return {name:v.detach().numpy() for name,v in model.named_parameters()}


def replay(root,g,data,mode,record):
    x,mask,l,mu,sd=data
    z=labels(mode,mask[:2000],l[:2000])
    r.expect(r.sha(z)==record['practice'] and r.sha(mu.tobytes()+sd.tobytes())==record['scaling'],
             'training target or scaler')
    torch.manual_seed(10019+g)
    net=nn.Sequential(nn.Linear(67,48),nn.SiLU(),nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))
    r.expect(r.digest(tensors(net))==record['start'],'initial parameters')
    optimizer=torch.optim.Adam(net.parameters(),lr=.003)
    X=torch.from_numpy(x)
    Y=torch.from_numpy(z)
    M=torch.from_numpy(mask)
    seeds=np.random.default_rng([85215,g])
    j=0
    for epoch in range(8):
        order=seeds.permutation(len(z))
        for indexes in np.split(order,20):
            # Each physical device contributes equally irrespective of its mask size.
            optimizer.zero_grad(set_to_none=True)
            valid=M[indexes]
            d=net(X[indexes])[:,:,0]-Y[indexes]
            err=(d.pow(2)*valid).sum(-1)/valid.sum(-1)
            avg=err.mean()
            avg.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=True)
            r.expect([avg.item(),norm.item()]==record['steps'][j],('optimizer',g,mode,j))
            optimizer.step()
            j+=1
    model=tensors(net)
    r.expect(j==len(record['steps'])==160 and r.digest(model)==record['net'],'learned state')
    model.update(mu=mu,sd=sd)
    with np.load(root/'ranking'/f'{g}-{mode}.npz',allow_pickle=False) as saved:
        r.expect(set(saved.files)==set(model) and all(saved[k].dtype==v.dtype and
                 saved[k].shape==v.shape and saved[k].tobytes()==v.tobytes() for k,v in model.items()),
                 'selector bytes')
    with torch.no_grad():
        logits=net(X[2000:])[:,:,0].numpy()
    expected,brief=assessment(logits,mask[2000:],l[2000:])
    r.expect(expected==record['held'],'held readback')
    return brief


def paired(ranking,numbers):
    rows={}
    for g in numbers:
        m=ranking[g]['methods']
        def pair(k):
            a,b=(m[name]['held'] for name in ('both',k))
            error=np.asarray(b['error'])-np.asarray(a['error'])
            return dict(other_minus_both=float(error.mean()),improved=int(np.sum(error>0)),
                        worse=int(np.sum(error<0)),changed=int(np.sum(np.array(b['choices'])!=a['choices'])))
        peak=max([v['cost']['kib'] for v in m.values()]+[ranking[g]['load']['kib']])
        rows[g]=dict(peak_kib=peak,within_512=peak<=524288,early=pair('early'),misplaced=pair('misplaced'))
    return rows


def run(base,root,numbers):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    def load(name):
        with gzip.open(base/(name+'.json.gz')) as f:
            return json.load(f)
    history=load('training-live')
    blocks=load('returns')
    ranking=load('ranking')
    r.expect(len(history)==len(blocks)==len(ranking)==8 and all(len(v)==22 for v in blocks),'coverage')
    methods=('both','early','misplaced')
    stats=defaultdict(Counter)
    fees=defaultdict(list)
    report={}
    for g in numbers:
        prior=r.load_prior(root,g,history)
        for info in blocks[g]:
            for k in ('load','buy','fit'):
                if k!='load' or info[k] not in fees[k]:
                    fees[k].append(info[k])
        data=load_data(root,g,blocks[g],prior,stats)
        local=json.loads((root/'ranking'/f'{g}.json').read_bytes())
        log=ranking[g]
        r.expect(local['group']==g==log['group'] and set(local['methods'])==set(log['methods'])==set(methods),
                 'selector group')
        fee(log['load'])
        fee(local['load'])
        fees['assemble'].append(log['load'])
        report[g]={}
        for mode in methods:
            d=log['methods'][mode]
            fee(d['cost'])
            fee(local['methods'][mode]['cost'])
            fees['learn'].append(d['cost'])
            r.expect({k:v for k,v in d.items() if k!='cost'}==
                     {k:v for k,v in local['methods'][mode].items() if k!='cost'},'selector records')
            report[g][mode]=replay(root,g,data,mode,d)
    summary={}
    for mode in methods:
        a=[report[g][mode] for g in numbers]
        summary[mode]={k:sum(v[k] for v in a) if type(a[0][k]) is int else
                       math.fsum(v[k] for v in a)/len(a) for k in a[0]}
    clocks={key:dict(n=len(f),cpu=math.fsum(d['cpu'] for d in f),
                  maximum=max(d['cpu'] for d in f),peak_kib=max(d['kib'] for d in f))
            for key,f in fees.items()}
    return dict(blocks=r.sha(blocks),ranking=r.sha(ranking),counters=stats,
                selector=summary,details=r.sha(report),time=clocks,paired=paired(ranking,numbers))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--cache',type=Path,default=Path('work/.cache/gauge'))
    ap.add_argument('--groups',type=int,nargs='+',default=range(8))
    args=ap.parse_args()
    print(json.dumps(run(args.source,args.cache,args.groups),sort_keys=True,separators=(',',':')))
