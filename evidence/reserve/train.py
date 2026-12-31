"""Step-limited practice and exact per-epoch resumption. No test inputs or oracle."""
import sys
from io import BytesIO
import gzip
import json
import numpy as np
import torch
from .records import CACHE,digest,canonical,require,commit_once,measure,path,pack
from .features import lesson
from .network import Forecast,loss,outputs

MODES = {'real':2,'scrambled':2,'local':0}
REPORT = (0,1,4,8,12)
STORE = CACHE/'train'


def batches(h,held=False):
    records = json.loads(gzip.decompress(path('practice-'+str(h)).read_bytes()))
    ref = records[int(held)]
    ids = range(1000,1064) if held else range(1000)
    rows = []
    for i in ids:
        item = json.loads((CACHE/'practice'/str(h)/f'{i}.json').read_bytes())
        require((item['h'],item['i'])==(h,i),'wrong trajectory')
        rows.append(item['paid'])
    require(digest(canonical(rows))==ref['sha'],'practice changed')
    return tuple(torch.from_numpy(z) for z in lesson(rows))


def parameters(net):
    return digest(b''.join(k.encode()+v.numpy().tobytes() for k,v in net.state_dict().items()))


def checkpoint(h,m,epoch):
    return STORE/str(h)/m/f'{epoch}.pt'


def restore(h,m,epoch):
    rec = torch.load(checkpoint(h,m,epoch),weights_only=True,map_location='cpu')
    require((rec['h'],rec['mode'],rec['epoch'])==(h,m,epoch),'checkpoint')
    return rec


def fitted(h,m,epoch):
    model = Forecast()
    row = restore(h,m,epoch)
    model.load_state_dict(row['state'])
    require(parameters(model)==row['sha'],'parameter digest')
    return model.eval()


def initial(h):
    torch.manual_seed(852400+h)
    model = Forecast()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003)
    return model,optimizer


def step(h,m,epoch,net,opt,row):
    idx = np.random.default_rng(853400+h)
    for _ in range(epoch):
        order = idx.permutation(1000)
    train_loss = []
    for b in order.reshape(-1,40):
        batch = tuple(v[b] for v in row)
        opt.zero_grad(set_to_none=True)
        value = loss(net,batch,MODES[m])
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        train_loss.append([float(value.detach()),float(norm)])
    return dict(order=digest(order.tobytes()),updates=train_loss)


def save(h,m,epoch,net,opt,info,cost):
    p = checkpoint(h,m,epoch)
    p.parent.mkdir(parents=True,exist_ok=True)
    f = BytesIO()
    row = dict(h=h,mode=m,epoch=epoch,sha=parameters(net),info=info,cost=cost)
    torch.save(dict(row,state=net.state_dict(),optim=opt.state_dict()),f)
    commit_once(p,f.getvalue())
    return row


def run(h,m,row,end=12):
    if m=='scrambled':
        swaps = np.random.default_rng(854400+h).permuted(row[-1].numpy(),axis=1)
        row = (*row[:2],torch.from_numpy(swaps))
    records = []
    (net,opt),start = measure(initial,h)
    for e in range(end+1):
        if checkpoint(h,m,e).exists():
            full = restore(h,m,e)
            net.load_state_dict(full.pop('state'))
            opt.load_state_dict(full.pop('optim'))
            require(full['sha']==parameters(net),'restore')
            records.append(full)
        elif e==0:
            records.append(save(h,m,e,net,opt,{},start))
        else:
            info,cost = measure(step,h,m,e,net,opt,row)
            records.append(save(h,m,e,net,opt,info,cost))
    return records


def train(h,end=12):
    dest = path('learn-'+str(h))
    if dest.exists():
        return
    (x,p,y),setup = measure(batches,h)
    rows = {m:run(h,m,(x,p,y),end) for m in MODES}
    require(len({r[0]['sha'] for r in rows.values()})==1,'unequal starts')
    if end==12:
        commit_once(dest,pack(dict(h=h,setup=setup,train_rate=float(y.mean()),runs=rows)))
    print('train',h,end,flush=True)


@torch.no_grad()
def score(logit,y):
    pred = logit.sigmoid()
    return dict(log_loss=float(torch.nn.functional.binary_cross_entropy_with_logits(logit,y)),
                brier=float((pred-y).square().mean()),accuracy=float(((pred>=.5)==y).float().mean()),
                logits=logit.numpy().tolist())


@torch.no_grad()
def validate(h):
    meta = json.loads(gzip.decompress(path('learn-'+str(h)).read_bytes()))
    row = batches(h,True)
    y = row[-1]
    estimates = {}
    for m,depth in MODES.items():
        estimates[m] = {}
        for e in REPORT:
            net = fitted(h,m,e)
            require(parameters(net)==meta['runs'][m][e]['sha'],'final lock')
            logits,_ = outputs(net,row,depth)
            estimates[m][e] = score(logits,y)
    prior = torch.full_like(y,meta['train_rate']).logit()
    return dict(h=h,blind=score(prior,y),estimates=estimates,truth=y.numpy().tolist())


def evaluate():
    for h in range(8):
        require(path('learn-'+str(h)).exists(),'training incomplete')
    results = []
    for h in range(8):
        r,cost = measure(validate,h)
        results.append(dict(r,cost=cost))
    if not path('validation').exists():
        commit_once(path('validation'),pack(results))
    else:
        saved = json.loads(gzip.decompress(path('validation').read_bytes()))
        for a,b in zip(results,saved,strict=True):
            a.pop('cost')
            b.pop('cost')
            require(canonical(a)==canonical(b),'changed validation')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=='validate':
        evaluate()
    else:
        for h in range(*map(int,sys.argv[1:3])):
            train(h,int(sys.argv[3]) if len(sys.argv)>3 else 12)
