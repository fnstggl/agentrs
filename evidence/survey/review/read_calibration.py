"""Independent calibration check with frozen live weights and retained paid arrays."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import torch
if __package__:
    from . import survey_math as a,read_survey as u,waypoint_forward as f
else:
    import survey_math as a,read_survey as u,waypoint_forward as f


RANGES=(1,2,4,9,16,36,288)
OFFSETS=[(r,c) for i in range(1,13) for r,c in ((i,0),(0,i))]+[(1,-1),(1,1)]
BANDS=np.digitize([r*r+c*c for r,c in OFFSETS],RANGES,right=True)
COORD=np.arange(576)
OTHER=np.array([24*((COORD//24+r)%24)+(COORD+c)%24 for r,c in OFFSETS])


def anchors(x,logits):
    # Torch supplies the recorded tanh arithmetic. Quantization and the
    # decision to retain actual input values are separate integer operations.
    val=torch.tanh(torch.from_numpy(logits*.5)).numpy()
    score=(np.sign(val)*np.ceil(30*np.abs(val))).astype(np.int16)
    score[x!=0]=31*x[x!=0]
    return score


def pairs(vals,targets):
    # Compare from each lower address to the positive displacement. Include
    # both directions at half-period, just as on the training torus.
    n=len(vals)
    z=vals.reshape(n,576).astype(np.int16)
    b=targets.reshape(n,576)
    z[np.abs(z)==31]=0
    agreement=b[:,OTHER]*b[:,None,:]
    opposed=-z[:,OTHER]*z[:,None,:]
    index=BANDS[None,:,None]*1802+opposed
    out=[]
    for perm in [np.arange(n),(np.arange(n)-1)%n]:
        rel=agreement[perm]
        good=(opposed>0)&(rel!=0)
        rank=index[good]+901*(rel[good]<0)
        out.append(np.bincount(rank,minlength=7*1802).reshape(7,2,901))
    return np.stack(out)


def errors(counts):
    # Prefix disagreements and suffix agreements for each threshold.
    equals=counts[:,0]
    differs=counts[:,1]
    upper=np.cumsum(equals[:,::-1],1)[:,::-1]-equals
    return upper+np.cumsum(differs,1)


def solution(counts):
    risk=errors(counts)
    return dict(tau=risk.argmin(1).tolist(),errors=risk.min(1).tolist(),zero=risk[:,0].tolist(),
                n=counts.sum((1,2)).tolist())


def calibration(root):
    source=json.loads(gzip.decompress((root/'calibration.json.gz').read_bytes()))
    a.check([r['g'] for r in source]==list(range(8)),'groups')
    for record in source:
        h=np.array(record['counts'])
        a.check(h.shape==(2,7,2,901) and h.dtype.kind=='i' and np.all(h>=0) and not h[:,:, :,0].any(),'histogram')
        a.check(solution(h[0])==record['live'] and solution(h[1])==record['shifted'] and
                solution(h[0].sum(axis=0,keepdims=True))==record['pooled'],'threshold')
        a.check(record['new_actions']==0,'no new data')
        u.cost(record['load'])
    return source


def replay(root,directory):
    data=calibration(root)
    train=json.loads(gzip.decompress((root/'training-live.json.gz').read_bytes()))
    sizes=Counter()
    for group,record in enumerate(data):
        meta=train[group]
        a.check(meta['group']==group and meta['hashes']['10000']==record['weight'],'weight')
        net=f.weights(directory,group,'live',record['weight'])
        counts=np.zeros((2,7,2,901),np.int64)
        a.check([z['block'] for z in record['steps']]==list(range(0,100,5)),'calibration blocks')
        for s in record['steps']:
            i=s['block']
            u.cost(s['cost'])
            episode=meta['records'][i]['experience']
            with np.load(directory/f'paid-{group}'/f'{i}.npz',allow_pickle=False) as source:
                x,y=source['a'],source['b']
            a.check(x.shape==y.shape==(100,24,24) and x.dtype==y.dtype==np.int8,'data')
            a.check(a.sha(x.tobytes())==episode['inputs']==s['input'] and
                    a.sha(y.tobytes())==episode['future']==s['target'],'practice digests')
            a.check(np.max(np.abs(x)+np.abs(y))==1 and np.all(np.any(y!=0,axis=(1,2))),'mask')
            a.check(episode['price']==a.fees(3200),'practice charges')
            raw=f.forward(net,x)
            a.check(a.sha(raw.tobytes())==s['scores'],'logits')
            counts+=pairs(anchors(x,raw),y)
            sizes.update(blocks=1,installations=100,paid_orders_reused=3200)
        a.check(counts.tolist()==record['counts'],'pairs')
        sizes['live_pairs']+=int(counts[0].sum())
        sizes['rotated_pairs']+=int(counts[1].sum())
        sizes['live_zero_errors']+=sum(record['live']['zero'])
        sizes['live_errors']+=sum(record['live']['errors'])
    return dict(calibration=a.sha(data),counts=sizes,extra_orders=0,
                live=[v['live']['tau'] for v in data],rotated=[v['shifted']['tau'] for v in data],
                pooled=[v['pooled']['tau'][0] for v in data])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--weights',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(a.canonical(replay(args.root,args.weights)).decode())
