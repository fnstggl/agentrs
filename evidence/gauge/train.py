"""One independent inducible updater per history. Recover from a completed paid block."""
from io import BytesIO
import sys,json
import numpy as np
import torch
from work.route import atomic
from .records import require,CACHE,measure,digest,pack,canonical,path,commit_once
from .practice import batch
from .induce import Inducer,loss

LEVELS=(0,100,1000,10000)
ROOT=CACHE/'prior'
ARMS=('live','shift','repeat')


def model(g,width=48,steps=2):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(292810+g)
    return Inducer(width,steps)


def checksum(net):
    a={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    return a,digest(b''.join(k.encode()+a[k].tobytes() for k in sorted(a)))


def save(net,loc,n):
    z,h=checksum(net)
    data=BytesIO()
    np.savez(data,**z)
    commit_once(loc/f'{n}.npz',data.getvalue())
    commit_once(loc/f'{n}.sha',h.encode())
    return h


def load(g,arm,n):
    net=model(g)
    d=ROOT/f'{arm}-{g}'
    with np.load(d/f'{n}.npz',allow_pickle=False) as data:
        net.load_state_dict({k:torch.from_numpy(v) for k,v in data.items()})
    h=checksum(net)[1]
    require(h==(d/f'{n}.sha').read_text(),'parameters')
    return net.eval(),h


def paid(g,i):
    d=ROOT/f'paid-{g}'
    d.mkdir(parents=True,exist_ok=True)
    p=d/f'{i}.npz'
    if not p.exists():
        (x,y,receipt),c=measure(batch,g,i)
        stream=BytesIO()
        blob=canonical(dict(receipt,cost=c))
        np.savez(stream,x=x,y=y,info=np.frombuffer(blob,np.uint8))
        commit_once(p,stream.getvalue())
    with np.load(p,allow_pickle=False) as values:
        x,y,d=values['x'],values['y'],json.loads(values['info'].tobytes())
    require(d['orders']==digest(x.tobytes()) and d['replies']==digest(y.tobytes())
            and d['index']==i,'practice')
    return torch.from_numpy(x).long(),torch.from_numpy(y),d


def step(net,opt,g,i,arm):
    x,y,info=paid(g,0 if arm=='repeat' else i)
    ind=np.random.default_rng([27741,g,i])
    views=ind.choice([4,8,16,16,16,24],4).tolist()
    metrics=[]
    # Score each new world at 16 before updating on this block.
    with torch.no_grad():
        val=loss(net,x,y,16)
        before=[float(q) for q in val[:2]]
    for n,ix in zip(views,ind.permutation(len(y)).reshape(4,-1)):
        opt.zero_grad(set_to_none=True)
        ce,mse,_=loss(net,x[ix],y[ix],n,shift=arm=='shift')
        ce.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        metrics.append(dict(n=n,loss=ce.item(),mse=mse.item(),gradient=norm.item()))
    return dict(step=i,pre=before,scores=metrics,exposure=info,weight=checksum(net)[1])


def run(g,arm,limit=100,tag=''):
    require(arm in ARMS and 1<=limit<=100,'practice range')
    loc=ROOT/f'{arm}{tag}-{g}'
    loc.mkdir(parents=True,exist_ok=True)
    p=loc/'progress.pt'
    net=model(g)
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    records,snapshots=[],{}
    if p.exists():
        st=torch.load(p,weights_only=True,map_location='cpu')
        require(st['arm']==arm and st['group']==g,'resume')
        net.load_state_dict(st['net'])
        opt.load_state_dict(st['opt'])
        records=st['records']
        snapshots=st['snapshots']
        require(len(records)<=limit and records[-1]['weight']==checksum(net)[1],'progress')
    while len(records)<limit:
        i=len(records)
        if i==0:
            snapshots['0']=save(net,loc,0)
        item,fee=measure(step,net,opt,g,i,arm)
        records.append(dict(item,cost=fee))
        if len(records)*100 in LEVELS:
            n=len(records)*100
            snapshots[str(n)]=save(net,loc,n)
            print(g,arm,n,item['pre'],round(fee['cpu'],3),flush=True)
        buf=BytesIO()
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),arm=arm,group=g,
                   records=records,snapshots=snapshots),buf)
        atomic(p,buf.getvalue())
    return records


def collect(arm):
    rows=[]
    for g in range(8):
        d=torch.load(ROOT/f'{arm}-{g}'/'progress.pt',weights_only=True,map_location='cpu')
        require(len(d['records'])==100 and d['arm']==arm and d['group']==g,'coverage')
        for n in LEVELS:
            require(load(g,arm,n)[1]==d['snapshots'][str(n)],'history')
        rows.append(dict(group=g,arm=arm,records=d['records'],hashes=d['snapshots']))
    commit_once(path('training-'+arm),pack(rows))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect(sys.argv[2])
    else:
        for g in map(int,sys.argv[3:]):
            run(g,sys.argv[1],int(sys.argv[2]))
