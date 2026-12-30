"""One pass through public four-mask practice. Save resumable optimizer state."""
from pathlib import Path
import io,json,time,resource
import numpy as np
import torch
from lab.credit_map import init,predict,tensor
from lab.graph import check
from work.route import atomic,commit_once,digest,canonical

SNAPS=(0,5,50,500)


def key(net):
    return digest(b''.join(p.detach().numpy().astype('<f4').tobytes()
                           for p in net.parameters()))


def load_batch(data,i,expected):
    raw=(data/f'{i}.json').read_bytes()
    check(digest(raw)==expected)
    example=json.loads(raw)
    c=np.array(example['rows'],dtype=float)
    flip=c[:,0,0]>0
    c[flip]=8-c[flip]
    return example['questions'],example['future'],c[:,0],c[:,1]


def objective(net,batch,shuffle=False):
    q,test,y,future=batch
    target=tensor(np.roll(future,10,axis=0) if shuffle else future)
    return torch.stack([torch.square(predict(net,q[:n],y[:,:n],test)-target).mean()
                        for n in (16,32)])


def serialize(value):
    f=io.BytesIO()
    torch.save(value,f)
    return f.getvalue()


def train(data,out,mode,until=500):
    out.mkdir(parents=True,exist_ok=True)
    names=json.loads((data/'index').read_bytes())
    files=['aggregate/'+n+'.py' for n in ['train','practice_data','plant']]+[
        'lab/credit_map.py','lab/mixture.py','aggregate/intervention.md']
    commit_once(out/'lock',canonical([mode,digest(canonical(names)),
                    {f:digest(Path(f).read_bytes()) for f in files}]))
    net=init(mode)
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    current=out/'current.pt'
    log=[]
    if current.exists():
        saved=torch.load(current,weights_only=True)
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['opt'])
        log=saved['log']
        check(not log or log[-1]['key']==key(net))
    def snapshot():
        n=len(log)
        if n in SNAPS:
            p=out/f'{n}.pt'
            if not p.exists():
                commit_once(p,serialize(net.state_dict()))
            alt=init(mode)
            alt.load_state_dict(torch.load(p,weights_only=True))
            check(key(net)==key(alt))
            print(mode,20*n,key(net),None if not n else log[-1]['loss'],flush=True)
    snapshot()
    for i in range(len(log),until):
        start=time.process_time()
        wall=time.monotonic()
        opt.zero_grad(set_to_none=True)
        b=load_batch(data,i,names[i])
        loss=objective(net,b,mode=='shuffled')
        loss.mean().backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        log.append(dict(key=key(net),loss=loss.detach().tolist(),grad=float(norm),step=i,
                        cpu=time.process_time()-start,wall=time.monotonic()-wall,
                        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if (i+1)%5==0 or i+1==until:
            atomic(current,serialize(dict(net=net.state_dict(),opt=opt.state_dict(),log=log)))
        snapshot()
    if len(log)==500:
        commit_once(out/'run.json',canonical(log))


if __name__=='__main__':
    import sys
    train(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],*map(int,sys.argv[4:]))
