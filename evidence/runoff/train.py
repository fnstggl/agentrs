"""Experience-only amortized induction with per-block deterministic checkpoints."""
from pathlib import Path
import io,json,time,resource,sys
import numpy as np
import torch
from lab.runoff_writer import Writer,single,endpoints,forecast
from lab.graph import check
from work.route import canonical,digest,commit_once,atomic
from .local import library

MODES = ('real','shuffled','cross')
STAGES = (0,100,1000,10000)
BATCH = 25
REPEATS = 5


def setup():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(5090207)
    net = Writer()
    opt = torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.0001)
    return net,opt


def statehash(state):
    if torch.is_tensor(state):
        return digest(state.detach().numpy().tobytes())
    if isinstance(state,dict):
        return digest(canonical([[k,statehash(v)] for k,v in state.items()]))
    if isinstance(state,(tuple,list)):
        return digest(canonical([statehash(v) for v in state]))
    return digest(canonical(state))


def read(path):
    blob = torch.load(path,map_location='cpu',weights_only=True)
    check(statehash([blob['net'],blob['opt']])==blob['sha'])
    return blob


def save(out,net,opt,step,mode):
    w,o = net.state_dict(),opt.state_dict()
    blob = dict(net=w,opt=o,sha=statehash([w,o]),count=step,mode=mode)
    dest = io.BytesIO()
    torch.save(blob,dest)
    if out.exists():
        old = read(out)
        check(old['count']==step and old['sha']==blob['sha'] and old['mode']==mode)
    else:
        atomic(out,dest.getvalue())
    return dict(count=step,sha=blob['sha'],weights=statehash(w),bytes=out.stat().st_size)


def segment(net,opt,mode,part,rows,ix,tables):
    # Replay is charged as optimization only. No new interactions on subsequent passes.
    rng = torch.Generator().manual_seed(30004+part)
    generator = torch.Generator().manual_seed(29973+part)
    y = torch.tensor(rows,dtype=torch.float32)
    if mode=='shuffled':
        perm = torch.rand(len(y),22,generator=generator).argsort(1)
        y[:,10:] = y[:,10:].gather(1,perm)
    if mode=='cross':
        cycles = torch.rand(len(y),22,generator=generator).argsort(0)
        source = cycles.roll(1,0).gather(0,cycles.argsort(0))
        check((source!=torch.arange(len(y))[:,None]).all())
        y[:,10:] = y[:,10:].gather(0,source)
    curves = []
    for _ in range(REPEATS):
        for split in torch.randperm(100,generator=rng).split(BATCH):
            z = y[split]
            # Half of masks are prefixes. Others expose an unordered subset of contacts.
            n = torch.randint(0,21,(len(z),1),generator=rng)
            order = torch.rand(len(z),22,generator=rng).argsort(1)
            selected = torch.where(torch.rand(len(z),1,generator=rng)<.5,order,torch.arange(22))<n
            mask = torch.cat([torch.ones(len(z),10,dtype=torch.bool),selected],1)
            result = net(z,ix,mask)
            pred = forecast(result,tables)
            err = (pred-z).square()
            held = (err*(~mask)).sum()/(~mask).sum()
            seen = (err[:,2:]*mask[:,2:]).sum()/mask[:,2:].sum()
            objective = held+.25*seen
            opt.zero_grad(set_to_none=True)
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            curves.append([float(held.detach()),float(seen.detach()),float(norm)])
    return curves


def inputs():
    spec = json.loads(Path(__file__).with_name('practice.json').read_bytes())
    x = spec['x']
    return spec,endpoints(x),torch.from_numpy(np.vstack([library(x)[0],single(x)]).astype('f'))


def train(mode,data,root,stop=10000):
    check(mode in MODES and stop%100==0 and 0<stop<=10000)
    spec,ix,tables = inputs()
    net,opt = setup()
    dest = root/mode
    dest.mkdir(exist_ok=True,parents=True)
    records = []
    first = save(dest/'0.pt',net,opt,0,mode)
    checkcount = 0
    for part in range(stop//100):
        key = (part+1)*100
        f = dest/f'{key}.json'
        if f.exists():
            row = json.loads(f.read_bytes())
            check(row["save"]["count"]==key and row['input']==spec['shards'][part]['reply'])
            check(row['from']==(records[-1]['save'] if records else first)['sha'])
            check(row['mode']==mode)
            records.append(row)
            checkcount = key
            continue
        t,c = time.process_time(),time.monotonic()
        if checkcount:
            prior = read(dest/f'{checkcount}.pt')
            check(prior['count']==checkcount and prior['sha']==records[-1]['save']['sha'])
            net.load_state_dict(prior['net'])
            opt.load_state_dict(prior['opt'])
            checkcount = 0
        batch = json.loads((data/f'data-{part:03}').read_bytes())['rows']
        tag = digest(canonical(batch))
        check(tag==spec['shards'][part]['reply'])
        curves = segment(net,opt,mode,part,batch,ix,tables)
        record = dict(mode=mode,input=tag,curves=curves,save=save(dest/f'{key}.pt',net,opt,key,mode),
                      cpu=time.process_time()-t,wall=time.monotonic()-c,
                      peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        record['from'] = (records[-1]['save'] if records else first)['sha']
        commit_once(f,canonical(record)+b'\n')
        records.append(record)
        if key in STAGES or key%2000==0:
            print(mode,key,np.mean(curves,0),sum(s['cpu'] for s in records),flush=True)
    return dict(mode=mode,repeats=REPEATS,batch=BATCH,initial=first,training=records,
                parameters=sum(p.numel() for p in net.parameters()),threads=torch.get_num_threads())


if __name__=='__main__':
    mode,data,dest = sys.argv[1:4]
    stop = int(sys.argv[4]) if len(sys.argv)>4 else 10000
    r = train(mode,Path(data),Path(dest),stop)
    if len(sys.argv)>5:
        commit_once(Path(sys.argv[5]),canonical(r)+b'\n')
