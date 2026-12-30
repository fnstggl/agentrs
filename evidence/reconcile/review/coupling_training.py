"""Cold replay using the training implementation, independent numerical spot checks."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
import numpy as np
import torch
from lab import coupling
from reconcile.baselines import Problem
if __package__:
    from . import coupling_math as m
else:
    import coupling_math as m


SPOTS = (0, 4, 49, 249, 499)
MODES = ('live','shuffled','single')
STEPS = (0,5,50,500)
ROOT = Path(coupling.__file__).resolve().parents[1]


def digest(buf):
    return sha256(buf).hexdigest()


def sha(data):
    return digest(json.dumps(data,separators=(',',':'),sort_keys=True,allow_nan=False).encode())


def read(path):
    return json.loads(path.read_bytes())


def signatures(files):
    for name,expected in files.items():
        path = (ROOT/name).resolve()
        m.require(path.is_relative_to(ROOT) and digest(path.read_bytes())==expected,name)


def key(net):
    return digest(b''.join(w.detach().numpy().astype('<f4').tobytes() for w in net.parameters()))


def device(group,kind):
    rng = Random(2606140+group)
    p,q = [rng.sample(range(9),9) for _ in range(2)]
    if kind in ('keep','invert'):
        return ['direct',list(range(9)),[]],int(kind=='invert')
    return [kind,p,q if kind!='direct' else []],rng.randrange(2)


def draw(spec,flip,seed,n):
    law,p,q = spec
    rng = Random(seed)
    def event():
        return [rng.randrange(4) for _ in range(27)]
    data,answers = [],[]
    for _ in range(n):
        same = rng.randrange(2)
        origin,other = event(),event()
        answer = []
        for j in range(9):
            use = rng.randrange(5)<3
            spare = event()
            src = (origin if same else other) if use else spare
            left = src[9+p[j]]
            if law=='peak':
                left = max(left,src[q[j]])
            if law=='range':
                left = abs(left-src[18+q[j]])
            answer.append(left)
        data.append([origin[:9],origin[9:18],origin[18:],answer])
        answers.append(same^flip)
    return data,answers


def pool(spec,flip,g):
    x,y = draw(spec,flip,2706140+g,46)
    return [[[c]*9]*4 for c in (0,3)]+x,[1-flip,flip]+y


def practice(i,record):
    group = 500000+i
    kind = (('keep','invert')[(i//4)%2],'direct','range','peak')[i%4]
    spec,code = device(group,kind)
    x,bits = pool(spec,code,group)
    a,other = pool(spec,code,group+200000)
    paid = [[j,bits[j]] for j in range(16)]
    future = [[j,other[j]] for j in range(32)]
    m.require(paid==record['paid'] and record['x']==x,'public practice')
    m.require(a[2:32]==record['future'] and sha([a,future])==record['verify'],'second pool')
    m.require([v^code for v in other[2:32]]==record['labels'],'link statuses')
    # Shared EM and assignment solver on the reconstructed public portion alone.
    law = record['pivot'][0]
    pivot,_,trace = Problem(x).mixture(paid,law)
    m.require(list(pivot)==record['pivot'] and record['trace']==sha(trace) and
              record['work']==sum(map(len,trace)),'practice pivot')


def snapshot(root, mode, step, state):
    saved = torch.load(root/f'train-{mode}'/f'{step}.pt',weights_only=True)
    m.require(saved.keys()==state.keys() and all(torch.equal(saved[k],state[k]) for k in state),
              (mode,step,'snapshot'))


def train(root):
    index = read(root/'practice/index')
    m.require(len(index)==500,'practice index')
    signatures(read(root/'practice/key'))
    torch.set_num_threads(1)
    nets,opts,history,snaps = {},{},{},{}
    for mode in (*MODES,'parity'):
        dest = root/f'train-{mode}'
        conf = read(dest/'lock')
        m.require(conf['mode']==('live' if mode=='parity' else mode) and
                  conf['data']==sha(index),'training input')
        signatures(conf['sources'])
        records = read(dest/'steps.json')
        m.require(len(records)==500,'complete ledger')
        history[mode] = [[r[k] for k in ('block','sha','grad','excess')] for r in records]
        if mode!='parity':
            nets[mode] = coupling.initialize(mode)
            opts[mode] = torch.optim.Adam(nets[mode].parameters(),lr=.003)
            snapshot(root,mode,0,nets[mode].state_dict())
            snaps[mode] = [key(nets[mode])]
    m.require(history['live']==history['parity'],'interrupted ledger')
    snapshot(root,'parity',0,nets['live'].state_dict())
    sizes = Counter()
    errors = Counter()
    labels_changed = total_work = 0
    for b in range(500):
        rows = read(root/'practice'/f'{b}.json')[0]
        m.require(len(rows)==20 and sha(rows)==index[b],'practice block hash')
        cells = np.asarray([r['x'] for r in rows])
        m.require(cells.shape==(20,48,4,9) and cells.min()>=0 and cells.max()<=3,'pool')
        density = np.array([np.log(np.array(freq)[cells[:,2:,3]]/16.).sum((1,2))
                            for freq in m.COUNTS.values()])
        for i,row in enumerate(rows):
            law = tuple(m.COUNTS)[int(density[:,i].argmax())]
            m.require(law==row['pivot'][0] and set(row)=={'x','paid','future','pivot','work',
                      'trace','labels','verify'},'public fields')
            sizes[law] += 1
            total_work += row['work']
            a = row['labels']
            m.require([j for j,_ in row['paid']]==list(range(16)) and len(a)==len(row['future'])==30
                      and set(a)<={0,1},'practice charge')
            labels_changed += sum(a[j]!=a[j-1] for j in range(30))
            if b in SPOTS:
                practice(20*b+i,row)
        data = coupling.batch(rows)
        if b in SPOTS:
            ref = m.sample(rows)
            for observed,truth in zip(data,ref,strict=True):
                error = float(np.abs(observed.numpy()-truth).max())
                errors['batch'] = max(errors['batch'],error)
                m.require(np.allclose(observed.numpy(),truth,atol=1e-6,rtol=1e-6),'features')
        for mode in MODES:
            net,opt = nets[mode],opts[mode]
            opt.zero_grad(set_to_none=True)
            loss = coupling.objective(net,data,mode=='shuffled')
            loss.backward()
            if b in SPOTS:
                cost,grads = m.objective(m.params(net),ref,mode)
                errors['loss'] = max(errors['loss'],float(abs(cost-loss.item())))
                for name,var in net.named_parameters():
                    got = 0 if var.grad is None else var.grad.numpy()
                    errors['gradient'] = max(errors['gradient'],float(np.max(abs(got-grads[name]))))
                    m.require((var.grad is None)==(mode=='single' and name.startswith('step.')),
                              'unused layer')
                    m.require(np.allclose(got,grads[name],atol=5e-6,rtol=5e-5),'reverse pass')
                m.require(abs(cost-loss.item())<5e-5,'loss')
            norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True))
            opt.step()
            m.require(history[mode][b]==[b,key(net),norm,loss.item()],(mode,b,'training replay'))
            if b+1 in STEPS:
                snapshot(root,mode,b+1,net.state_dict())
                snaps[mode].append(key(net))
                if mode=='live':
                    snapshot(root,'parity',b+1,net.state_dict())
    return dict(index=sha(index), snapshots=snaps, pivot_laws=dict(sizes), total_em_attempts=total_work,
                shifted_differences=labels_changed, records=10000, exercises=10000*48,
                numeric_cells=2*48*36*10000, replays=1500, parity_ledger=500,
                spot_blocks=SPOTS, spot_examples=20*len(SPOTS), maxima=dict(errors),
                ledger={k:sha(rows) for k,rows in history.items()})


if __name__=='__main__':
    print(json.dumps(train(Path(sys.argv[1])),sort_keys=True,indent=2))
