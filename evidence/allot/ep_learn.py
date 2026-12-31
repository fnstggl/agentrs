"""Train the moment update by the log probability of eight separate responses."""
import sys
from io import BytesIO
import torch
from torch.nn import functional as f
from lab.allot_ep import Sites,price_logits
from .train import batches,token
from .collect import CACHE,ROOT,measure
from work.route import require,commit_once,canonical,digest


def create():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(67707)
    return Sites()


def evaluate(net,batch,steps,adjust):
    z,p,q,y = batch
    with torch.no_grad():
        logits = price_logits(net,z,p,q,steps,adjust)
        return dict(loss=float(f.binary_cross_entropy_with_logits(logits,y.double())),
                    right=int(((logits>=0)==y.bool()).sum()),
                    total=y.numel(),brier=float((logits.sigmoid()-y).square().mean()))


def epoch(net,opt,batch,i):
    gen = torch.Generator().manual_seed(8171+i)
    indices = torch.randperm(len(batch[0]),generator=gen)
    losses,hashes = [],[]
    for ids in indices.split(90):
        z,p,q,y = [u[ids] for u in batch]
        opt.zero_grad(set_to_none=True)
        logits = price_logits(net,z,p,q)
        loss = f.binary_cross_entropy_with_logits(logits,y.double())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        hashes.append(token(net))
    return dict(losses=losses,steps=hashes,order=digest(indices.numpy().tobytes()))


def filename(arm,n,i):
    return CACHE/'ep'/f'{arm}-{n}-{i}.pt'


def read(net,p):
    state = torch.load(p,map_location='cpu',weights_only=True)
    net.load_state_dict(state['net'])
    require(state['report']['steps'][-1]==token(net),'digest')
    return state


def restore(arm,n):
    model = create()
    if arm!='analytic':
        read(model,filename(arm,n,6))
    return model.eval()


def run(arm,n,limit=6):
    require(n in (100,1000,10000) and arm in ('trained','rotate') and 1<=limit<=6,'split')
    net = create()
    initial = token(net)
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    material = batches(0,n,arm=='rotate')
    rows = []
    for i in range(1,limit+1):
        path = filename(arm,n,i)
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            report,c = measure(epoch,net,opt,material,i)
            f = BytesIO()
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),report=report,cost=c),f)
            commit_once(path,f.getvalue())
        state = read(net,path)
        opt.load_state_dict(state['opt'])
        rows.append(dict(**state['report'],cost=state['cost'],bytes=path.stat().st_size))
    if limit<6:
        return
    valid = batches(10000,10500,False)
    grades = {label:evaluate(net,valid,j,use) for label,j,use in
              [('trained',6,True),('base',6,False),('extended',48,False)]}
    print(arm,n,sum(r['cost']['cpu'] for r in rows),grades,flush=True)
    out = dict(n=n,arm=arm,epochs=rows,init=initial,final=token(net),validation=grades,
               params=sum(p.numel() for p in net.parameters()))
    commit_once(ROOT/f'ep-{arm}-{n}.json',canonical(out)+b'\n')


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 6)
