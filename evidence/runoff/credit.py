"""Estimate action values from paid partial-link trials only. Hold out the last ten blocks."""
import io,json,time,sys,resource
from pathlib import Path
import numpy as np
import torch
from lab.runoff_value import branch,Value,BLIND
from lab.graph import check
from work.route import digest,canonical,commit_once,atomic
from .train import inputs,setup,read,statehash,save

HERE = Path(__file__).parent
ROOT = Path('work/.cache/runoff')
CREDIT = ROOT/'credit'
ARMS = ('live','scramble','blind')


def writer():
    net,_ = setup()
    data = read(ROOT/'training/real/10000.pt')
    expected = json.loads((HERE/'real.json').read_bytes())['training'][-1]['save']
    check(data['sha']==expected['sha'] and statehash(data['net'])==expected['weights'])
    net.load_state_dict(data['net'])
    return net.eval()


def buy_values(start,end):
    CREDIT.mkdir(parents=True,exist_ok=True)
    net = writer()
    spec,ix,tables = inputs()
    for j in range(start,end):
        p = CREDIT/f'{j}.pt'
        tag = spec['shards'][j]['reply']
        if p.exists():
            old = torch.load(p,weights_only=True)
            check(old['source']==tag and statehash(old['data'])==old['sha'])
            continue
        t0,t1 = time.process_time(),time.monotonic()
        rows = json.loads((ROOT/'practice'/f'data-{j:03}').read_bytes())['rows']
        check(digest(canonical(rows))==tag)
        data = branch(net,ix,tables,torch.tensor(rows,dtype=torch.float32),
                      torch.Generator().manual_seed(392005+j))
        info = dict(source=tag,data=data,sha=statehash(data),cpu=time.process_time()-t0,
                    wall=time.monotonic()-t1,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        out = io.BytesIO()
        torch.save(info,out)
        atomic(p,out.getvalue())
        if j%10==0:
            print('branch',j,info['cpu'],flush=True)


def fit(action,data):
    t0,t1 = time.process_time(),time.monotonic()
    x,y = data['x'],data['y']
    if action=='blind':
        x = x[:,:,:BLIND]
    torch.manual_seed(292019)
    net = Value(x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    if action=='scramble':
        # Uniform random offset among the three nonzero rotations of the four credits.
        z = torch.randint(1,4,(9000,1),generator=torch.Generator().manual_seed(18355))
        y = y.clone()
        y[:9000] = y[:9000].gather(1,((z+torch.arange(4))%4)[:,:,None].expand(-1,-1,2))
    stream = torch.Generator().manual_seed(892211)
    steps = []
    for epoch in range(40):
        loss = []
        for idx in torch.randperm(9000,generator=stream).split(100):
            pred = net(x[idx])
            diff = pred-10*y[idx]
            # Include both absolute utility and the paired within-checkpoint difference.
            error = diff.square().mean()+2*(diff-diff.mean(1,keepdim=True)).square().mean()
            opt.zero_grad(set_to_none=True)
            error.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            loss.append([float(error.detach()),float(norm)])
        steps.append(np.mean(loss,0).tolist())
    savepoint = save(CREDIT/f'{action}.pt',net,opt,9000,action)
    with torch.no_grad():
        pred = net(x[9000:])/10
        y = y[9000:]
        index = pred.argmax(1,keepdim=True)
        paid = y.gather(1,index).squeeze(1)
        error = (pred-y).square().mean((0,1))
        entropy = data['x'][9000:,:,BLIND+3].argmax(1,keepdim=True)
        ref = y.gather(1,entropy[:,:,None].expand(-1,-1,2)).squeeze(1)
        validation = dict(mse=error.tolist(),expected=pred.amax(1).mean(0).tolist(),
                          achieved=paid.mean(0).tolist(),average=y.mean((0,1)).tolist(),
                          entropy=ref.mean(0).tolist(),stop=data['stop'][9000:].mean().item(),
                          prediction=digest(pred.numpy().tobytes()),histogram=[torch.bincount(index[:,0,j],minlength=4).tolist() for j in range(2)])
    return dict(steps=steps,learning_rate=.002,epochs=40,updates=3600,save=savepoint,validation=validation,
                width=x.shape[-1],parameters=sum(p.numel() for p in net.parameters()),
                cpu=time.process_time()-t0,wall=time.monotonic()-t1,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    spec = json.loads((HERE/'practice.json').read_bytes())
    blocks,rows = [],[]
    for j in range(100):
        block = torch.load(CREDIT/f'{j}.pt',weights_only=True)
        data = block.pop('data')
        check(block['source']==spec['shards'][j]['reply'] and block['sha']==statehash(data))
        blocks.append(block)
        rows.append(data)
    full = {k:torch.cat([v[k] for v in rows]) for k in rows[0]}
    result = {}
    for arm in ARMS:
        path = CREDIT/f'{arm}.json'
        if not path.exists():
            r = fit(arm,full)
            commit_once(path,canonical(r)+b'\n')
        result[arm] = json.loads(path.read_bytes())
        print(arm,result[arm]['validation'],flush=True)
    path = HERE/'credit.json'
    current = dict(blocks=blocks,arms=result)
    if path.exists():
        def scientific(payload):
            def skip_time(row):
                return {k:v for k,v in row.items() if k not in ('cpu','wall','peak')}
            return dict(blocks=[skip_time(v) for v in payload['blocks']],
                        arms={k:skip_time(v) for k,v in payload['arms'].items()})
        for arm in ARMS:
            check(read(CREDIT/f'{arm}.pt')['sha']==result[arm]['save']['sha'])
        check(scientific(current)==scientific(json.loads(path.read_bytes())))
        print('all branch and optimizer receipts match')
    else:
        commit_once(path,canonical(current)+b'\n')



if __name__=='__main__':
    if len(sys.argv)>1:
        buy_values(*map(int,sys.argv[1:]))
    else:
        run()
