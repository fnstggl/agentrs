"""Read-only reconstruction of the rollup proposal training history."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from lab import induce
if __package__:
    from . import rollup_math as m
else:
    import rollup_math as m

ROOT = Path(induce.__file__).resolve().parents[1]
SNAPS = (0,5,50,500)
MODES = ('live','single','shifted')
FILES = ('lab/induce.py','lab/context_credit.py','lab/rollup.py','rollup/train.py',
         'rollup/writer.md','rollup/practice.py','aggregate/train.py')


def sha(b):
    if type(b) is not bytes:
        b = json.dumps(b,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return sha256(b).hexdigest()


def equal(x,y):
    if torch.is_tensor(x):
        return torch.is_tensor(y) and x.dtype==y.dtype and torch.equal(x,y)
    if isinstance(x,dict):
        return set(x)==set(y) and all(equal(v,y[k]) for k,v in x.items())
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y,strict=True))
    return type(x)==type(y) and x==y


def identifier(net):
    return sha(b''.join(v.detach().numpy().astype('<f4').tobytes()
                        for v in net.state_dict().values()))


def load(file):
    return json.loads(file.read_bytes())


def fresh(mode):
    torch.manual_seed(9548106)
    net = induce.Writer(0 if mode=='single' else 2)
    return net,torch.optim.Adam(net.parameters(),lr=.003)


def continue_after(pair):
    # Save and restore in memory at the prescribed interruption.
    buf = BytesIO()
    torch.save([a.state_dict() for a in pair],buf)
    buf.seek(0)
    restarted = fresh('live')
    for module,entry in zip(restarted,torch.load(buf,weights_only=True),strict=True):
        module.load_state_dict(entry)
    return restarted


def prepare(rows,common):
    xx,yy,r,s = [],[],[],[]
    for a in rows:
        logs = np.array(m.OPEN+common+m.draw(9519102+a['i'],28))
        m.check(sha(logs.astype('i1').tobytes())==a['x'],'prescribed practice inputs')
        if not (a['site'] is not None and a['verified']):
            continue
        xx.append(logs[:16])
        yy.append(a['y'])
        r.append(a['hits'])
        s.append(a['shifted'])
    if not xx:
        return None
    x,y = np.array(xx),np.array(yy)
    m.check(x.shape==(len(x),16,8,6) and y.shape==x.shape[:-1],'visible observations')
    reward = np.array([r,s])
    m.check(reward.shape==(2,len(x),135) and reward.dtype.kind=='i' and reward.min()>=0 and
            reward.max()<=128 and np.all(reward[0].max(axis=1)==128),'target scale')
    raw = torch.from_numpy(x).float().permute(0,3,1,2)
    features,roles,actions = induce.describe(raw,torch.from_numpy(y).float())
    m.check(features.shape==(len(x),135,58) and actions.shape==(len(x),135,16,8),
            'candidate tensor shape')
    return (x,y,features,roles,actions,torch.from_numpy(reward).float())


def update(j,pair,batch,shift):
    net,opt = pair
    value = norm = 0.
    eligible = 0
    if batch:
        x,_,f,a,_,targets = batch
        eligible = len(x)
        opt.zero_grad(set_to_none=True)
        logits = net(f,a)
        reward = targets[int(shift)]
        target = torch.softmax(reward/4,-1)
        loss = -(target*torch.log_softmax(logits,-1)).sum(-1).mean()
        value = loss.item()
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True))
        opt.step()
    return dict(block=j,eligible=eligible,key=identifier(net),loss=value,grad=norm)


def replay(home):
    data = home/'practice'
    index = load(data/'index')
    m.check(len(index)==500,'block count')
    practice = sha(index)
    common = m.draw(9419102,2)
    models = {k:fresh(k) for k in MODES}
    histories = {k:[] for k in MODES}
    snapshots = {}
    def save(n):
        snapshots[n] = {k:deepcopy(pair[0].state_dict()) for k,pair in models.items()}
    save(0)
    cases,slates = {},dict(absent=0,failed=0,atomic=0,passed=0)
    for j,expected in enumerate(index):
        rows = load(data/f'{j}.json')[0]
        m.check(sha(rows)==expected and [a['i'] for a in rows]==list(range(20*j,20*j+20)),
                'practice block '+str(j))
        for a in rows:
            name = ('absent' if a['solution'] is None else 'failed' if not a['verified']
                    else 'atomic' if a['site'] is None else 'passed')
            slates[name] += 1
        batch = prepare(rows,common)
        if j in (0,5,50,499):
            cases[j] = batch
        for k,pair in models.items():
            histories[k].append(update(j,pair,batch,k=='shifted'))
        if j+1==5:
            models['live'] = continue_after(models['live'])
        if j+1 in SNAPS:
            save(j+1)
    m.check(sum(a['eligible'] for a in histories['live'])==slates['passed'],'eligibility')
    attempts = sum(slates.values())
    purchases = 32*attempts
    summary = dict(practice=practice,counts=slates,attempts=attempts,purchases=purchases,
                   settings=48*purchases,tokens=16*purchases,replies=8*purchases)
    return summary,histories,models,snapshots,cases


def verify(home,data):
    summary,histories,models,snapshots,cases = data
    files = {p:sha((ROOT/p).read_bytes()) for p in FILES}
    runs = {}
    for mode in (*MODES,'parity'):
        out = home/('train-'+mode)
        label = 'live' if mode=='parity' else mode
        expected = histories[label]
        lock = load(out/'lock')
        m.check(lock==dict(practice=summary['practice'],mode=label,files=files),'lock')
        logged = load(out/'steps.json')
        m.check(len(logged)==500,'logged update count')
        cpu,wall,peak,last = 0.,0.,0,0
        for step,ref in zip(logged,expected,strict=True):
            core = {k:v for k,v in step.items() if k not in ('elapsed','peak')}
            m.check(sha(core)==sha(ref),f"{mode} block {ref['block']} mismatch")
            p,w = step['elapsed']
            size = step['peak']
            m.check(0<=p<math.inf and 0<=w<math.inf and type(size) is int and size>0,'timer')
            if mode=='live' and ref['block']==5:
                last = 0
            m.check(size>=last,'decreasing high-water mark')
            cpu += p
            wall += w
            peak,last = max(peak,size),size
        for n in SNAPS:
            snap = out/f'{n}.pt'
            if snap.exists():
                m.check(equal(snapshots[n][label],torch.load(snap,weights_only=True)),'snapshot')
        state = out/'state.pt'
        if state.exists():
            mp,adam = models[label]
            actual = torch.load(state,weights_only=True)
            m.check(equal(dict(net=mp.state_dict(),opt=adam.state_dict(),steps=logged),actual),
                    'learner state '+mode)
        model,adam = models[label]
        updates = sum(s['eligible']>0 for s in expected)
        used = {key for key,p in model.named_parameters() if p in adam.state}
        keys = {name for name,_ in model.named_parameters()}
        inactive = sorted(keys-used)
        m.check(inactive==sorted(name for name in keys if mode=='single' and
                                name.startswith(('route.','update.'))),'control paths')
        m.check(all(float(adam.state[p]['step'])==updates for p in model.parameters()
                    if p in adam.state),'optimizer count')
        checkpoints = {str(n*20):sha(b''.join(v.detach().numpy().astype('<f4').tobytes()
                       for v in snapshots[n][label].values())) for n in SNAPS}
        m.check(all(checkpoints[str(20*n)]==expected[n-1]['key'] for n in SNAPS[1:]),
                'saved snapshot does not match step')
        runs[mode] = dict(history=sha(expected),updates=updates,checkpoints=checkpoints,
                          inactive=inactive,clipped=sum(s['grad']>2 for s in expected),
                          max_norm=max(s['grad'] for s in expected),final_loss=expected[-1]['loss'],
                          cpu=round(cpu,6),wall=round(wall,6),peak_kib=peak)
    summary.update(runs=runs,torch=str(torch.__version__),
                   cumulative_eligible={str(n*20):sum(r['eligible'] for r in histories['live'][:n])
                                        for n in SNAPS})
    return summary


def analytic(x,y):
    """Independent double-precision, per-slate reference. Time is the last axis."""
    basis = [*range(6)]
    for op in m.WINDOWS:
        basis.extend([op,i] for i in range(6))
    for op in m.BIN:
        basis.extend([op,i,j] for i in range(6) for j in range(6) if i<=j or op=='sub')
    z = np.array([m.arithmetic(t,x) for t in basis],dtype='d')
    y = y.astype('d')[None]
    def avg(v):
        return v.mean(axis=(1,2))
    def sim(a,b):
        return abs(avg(a*b))/(np.sqrt(avg(a*a)+1e-5)*np.sqrt(avg(b*b)+1e-5))
    def center(a):
        return a-avg(a)[:,None,None]
    d,e = np.diff(z),np.diff(y)
    scale = 1+avg(abs(z))+avg(abs(y))
    h = np.stack([sim(z,y),sim(center(z),center(y)),sim(abs(z),abs(y)),sim(d,e),
                  sim(z[:,:,:-1],y[:,:,1:]),sim(z[:,:,:-2],y[:,:,2:]),
                  sim(z[:,:,1:],y[:,:,:-1]),np.maximum(avg(z==y),avg(z==-y)),
                  np.minimum(avg(abs(z-y)),avg(abs(z+y)))/scale,
                  (avg(abs(z))-avg(abs(y)))/scale,avg(z)/scale,np.log1p(avg(abs(z)))/3,
                  avg(z==0),avg((z==0)==(y==0)),avg(d==0),avg((d==0)==(e==0))],axis=-1)
    names = ('raw',*m.WINDOWS,*m.BIN)
    v = []
    incidence = np.zeros((len(z),6))
    for k,t in enumerate(basis):
        op,*args = ['raw',t] if type(t) is int else t
        incidence[k,args] = 1.
        a,b = h[args[0]],h[args[-1]]
        if op in ('add','min','max'):
            a,b = (a+b)/2,abs(a-b)
        v.append(np.concatenate([h[k],a,b,np.eye(10)[names.index(op)]]))
    return z,np.array(v),incidence


def objective(w,x,roles,target,rounds):
    def dense(name,h):
        return h@w[name+'.weight'].T + w[name+'.bias']
    def logistic(u):
        return 1/(1+np.exp(-u))
    def hidden(name,h):
        u = dense(name+'.0',h)
        return dense(name+'.2',u*logistic(u))
    h = hidden('embed',x)
    for _ in range(rounds):
        affinity = logistic(dense('route',h))
        support = []
        for needed in roles.T:
            use = needed>0
            support.append(affinity[use].T@h[use]/(1+affinity[use].sum()))
        channel = np.vstack(support)
        message = np.array([channel[row>0].mean(0) for row in roles])
        def gates(suffix,arr):
            return np.split(arr@w['update.weight_'+suffix].T+w['update.bias_'+suffix],3,axis=1)
        ir,iz,incoming = gates('ih',message)
        hr,hz,persistent = gates('hh',h)
        opening = logistic(iz+hz)
        fresh = np.tanh(incoming+logistic(ir+hr)*persistent)
        h = opening*h+(1-opening)*fresh
    score = hidden('read',h).ravel()
    shifted = score-score.max()
    q = np.exp((target-target.max())/4.)
    obj = np.log(np.exp(shifted).sum())-shifted@q/q.sum()
    return score,obj


def reference(data,home):
    from rollup.train import training
    _,_,_,snapshots,cases = data
    worst = dict(features=0.,logits=0.,objective=0.,gradient=0.)
    probes = 0
    finite = {}
    def compare(name,left,right,eps):
        error = float(np.max(abs(left-right)))
        m.check(error<eps,name+' disagreement '+str(error))
        worst[name] = max(worst[name],error)
    for n in SNAPS:
        j = min(n,499)
        x,y,f,r,actions,targets = cases[j]
        rows = load(home/'practice'/f'{j}.json')[0]
        # Discard the recovered formula, site identity, fresh inputs and labels.
        redacted = [dict(i=a['i'],x=a['x'],verified=True,site=[],y=a['y'],
                         hits=a['hits'],shifted=a['shifted'])
                    for a in rows if a['site'] is not None and a['verified']]
        for mode in MODES:
            features,roles,credit = training(redacted,mode)
            m.check(equal((f,r,targets[int(mode=='shifted')]),(features,roles,credit)),
                    'redacted pathway')
        negated = training([dict(a,y=(-np.asarray(a['y'])).tolist()) for a in redacted],'live')
        m.check(equal((f,r,targets[0]),negated),'sign normalization')
        for i in (0,len(x)-1):
            z,features,roles = analytic(x[i],y[i])
            m.check(np.array_equal(actions[i].numpy(),z),'action results')
            m.check(np.array_equal(r.numpy(),roles),'channel masks')
            compare('features',features,f[i].numpy(),2e-6)
            for mode in MODES:
                model = induce.Writer(0 if mode=='single' else 2).double()
                model.load_state_dict(snapshots[n][mode])
                params = {k:a.detach().numpy().copy() for k,a in model.named_parameters()}
                reward = targets[int(mode=='shifted'),i:i+1].double()
                ref = (features,roles,reward[0].numpy(),model.steps)
                logits,value = objective(params,*ref)
                batch = torch.tensor(features[None]),torch.tensor(roles)
                predicted = model(*batch)
                measured = induce.loss(model,*batch,reward)
                compare('logits',logits,predicted[0].detach().numpy(),1e-9)
                compare('objective',value,measured.item(),1e-9)
                probes += 1
                if i or n!=50:
                    continue
                measured.backward()
                tested = {}
                for name in ('embed.0.weight','route.weight','update.weight_ih','read.2.weight'):
                    p = dict(model.named_parameters())[name]
                    if mode=='single' and name.startswith(('route','update')):
                        m.check(p.grad is None,'message path in static control')
                        continue
                    grad = p.grad.detach().numpy()
                    index = np.unravel_index(np.argmax(abs(grad)),grad.shape)
                    step = 1.e-5
                    plus = params[name][index]
                    params[name][index] = plus+step
                    a = objective(params,*ref)[1]
                    params[name][index] = plus-step
                    b = objective(params,*ref)[1]
                    params[name][index] = plus
                    compare('gradient',(a-b)/(2*step),grad[index],1e-6)
                    tested[name] = round(float(abs(grad[index])),9)
                finite[mode] = tested
    m.check(all(v>0 for values in finite.values() for v in values.values()),'zero gradient')
    return dict(probes=probes,max_error={k:float(f'{v:.4g}') for k,v in worst.items()},
                max_abs_gradient=finite)


def run(path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = replay(path)
    result = verify(path,data)
    result['sample'] = reference(data,path)
    return result


if __name__=='__main__':
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'rollup/.cache'
    print(json.dumps(run(folder),sort_keys=True,separators=(',',':')))
