"""Recreate both practice ports and replay the training trajectories without application imports."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import io
import json
import sys

import torch
import torch.nn.functional as F

PFILES = """receiver/lessons.py receiver/host.py receiver/review/solver.py
lab/receiver_probe.py receiver/practice.md receiver/plan.md""".split()
TFILES = """receiver/train.py receiver/practice.md receiver/lessons.py lab/retry_credit.py
aggregate/train.py rollup/practice.py lab/graph.py work/route.py""".split()
MODES = ('live','parity','single','shuffled','blind','answer')
SNAPS = (0,5,50,500)


def require(x,reason):
    if not x:
        raise ValueError(reason)


def wire(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(obj):
    return sha256(obj if type(obj) is bytes else wire(obj)).hexdigest()


def load(path):
    payload = path.read_bytes()
    v = json.loads(payload)
    require(wire(v)==payload,'noncanonical '+str(path))
    return v


def stamp(files):
    return {s:digest(Path(s).read_bytes()) for s in files}


def data(t):
    return t.detach().numpy().astype('<f4').tobytes()


def unpack(c):
    # Realize each encoded question with both author and section zero on patch 2.
    if c<256:
        return c%32^24,c//32,None
    q,rest = divmod(c-256,1024)
    p,t = divmod(rest,32)
    return p^24,q,t^24


def context(a,b):
    return (int(a//16==b//16),int(a//8%2==b//8%2),
            a//4%2,b//4%2,a//2%2,b//2%2,a%2,b%2)


TERMS = [(i,u,j,v) for i in range(8) for u in (0,1) for j in range(i+1,8) for v in (0,1)]
FEATURES = [context(*unpack(c)[:2]) for c in range(256)]


def tables():
    inverse = {f:c for c,f in enumerate(FEATURES)}
    require(len(inverse)==256,'all contexts')
    rows = []
    for c in range(8448):
        p,q,s = unpack(c)
        t = p if s is None else s
        rows.append([inverse[context(a,b)] for a,b in ((p,q),(t,q),(q,t))])
    return torch.tensor(rows),torch.tensor([[int(f[i]==u and f[j]==v) for i,u,j,v in TERMS]
                                           for f in FEATURES],dtype=torch.float32)


ROWS,FIRES = tables()


def fields(codes):
    x,z,y = ROWS[codes].unbind(-1)
    return x.contiguous(),z.contiguous(),y.contiguous(),(codes>=256).float()


def tensors(block):
    inputs,outcomes,goals = [],[],[]
    for row in block:
        require(row['commit']==digest([row['codes'],row['observed']]),'prefix')
        for x,y in zip(row['observed'],row['future'],strict=True):
            require(x[0]==x[1],'commissioning')
            inputs.append(row['codes'])
            outcomes.append([int(bit==x[0]) for bit in x[2:]])
            goals.append([int(bit==x[0]) for bit in y])
    return torch.tensor(inputs),torch.Tensor(outcomes),torch.Tensor(goals)


def targets(mode,goals):
    if mode=='shuffled':
        a,b = goals.chunk(2)
        goals = torch.cat((b,a))
    other = torch.arange(len(goals))^1
    return goals,(goals[:,8:]-goals[other,8:]).abs()


NAMES = [f'{prefix}.{layer}.{param}' for prefix in ('msg','update','law')
         for layer in (0,2) for param in ('weight','bias')]


def initialize():
    torch.manual_seed(18696350)
    params = []
    for a,b in ((12,24),(24,24),(10,24),(24,2),(12,16),(16,1)):
        params.extend(torch.nn.Linear(a,b).parameters())
    return params


def projection(alpha,temporal,questions,count):
    probabilities = torch.softmax(alpha.permute(0,2,1),-1) @ FIRES.to(alpha.dtype).T
    a,d = (1-(1-probabilities).pow(count)).unbind(1)
    gate = torch.sigmoid(temporal)
    x,z,y,fork = questions
    first,next_,back = (torch.gather(a,1,v) for v in (x,z,y))
    hold,retain = (torch.gather(d,1,v) for v in (x,z))
    immediate = first*(1-back)*(x!=y)
    retry = (1-first)*hold*next_*(x!=z)
    lost = retry*(1-retain)
    score = torch.where(fork.bool(),immediate+retry-gate*lost,first)
    return score,lost*fork,[first,next_,back,hold,retain]


def process(theta,mode,codes,observed):
    def layer(offset,t):
        linear = F.linear(t,*theta[offset:offset+2])
        return F.linear(F.silu(linear),*theta[offset+2:offset+4])
    rows,history = observed.shape
    terms = fields(codes[:,:history])
    activations = torch.cat(tuple(FIRES[ix] for ix in terms[:3]),1).to(observed.dtype)-0.25
    if mode=='blind':
        observed = torch.full_like(observed,.5)
    edges = observed.new_zeros(rows,len(TERMS),2)
    temporal = observed.new_zeros(rows,1)
    for _ in range(1 if mode=='single' else 4):
        estimate,difference,features = projection(edges,temporal,terms,2)
        error = observed-estimate
        weight = torch.sigmoid(temporal).expand_as(error)
        v = torch.stack([terms[3],observed]+features+
                        [estimate,difference,error,weight,terms[3]*error],2)
        out = layer(0,v).view(rows,history,3,8)
        packet = out.permute(0,2,1,3).reshape(rows,3*history,8)
        total = torch.bmm(activations.transpose(1,2),packet)
        edges = edges+layer(4,torch.cat((edges,total),2))
        temporal = temporal+layer(8,v).sum(dim=1)
    return edges,temporal


def objective(theta,mode,inputs):
    codes,observed,goals = inputs
    state = process(theta,mode,codes[:,:14],observed)
    reply,change,_ = projection(*state,fields(codes[:,14:]),2)
    goal,difference = targets(mode,goals)
    def bce(pred,target):
        return F.binary_cross_entropy(torch.clip(pred,1e-6,1-1e-6),target)
    single = bce(reply,goal)
    pair = bce(change[:,8:],difference)
    return (single if mode=='answer' else single+pair),single,pair,reply,change


def key(theta):
    return digest(b''.join(data(v) for v in theta))


def create():
    parameters = initialize()
    return parameters,[(torch.zeros_like(v),torch.zeros_like(v)) for v in parameters]


def advance(state,mode,inputs,j):
    # Explicit Adam and global clipping in the original float32 order.
    theta,moments = state
    loss,answer,both,reply,change = objective(theta,mode,inputs)
    gradients = torch.autograd.grad(loss,theta)
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients]))
    require(torch.isfinite(norm),'gradient')
    factor = torch.clamp(2/(norm+1.e-6),max=1.)
    step = .003/(1-.9**(j+1))
    correction = (1-.999**(j+1))**.5
    with torch.no_grad():
        for v,g,(m,s) in zip(theta,gradients,moments,strict=True):
            h = g*factor
            m.lerp_(h,1-.9)
            s.mul_(.999).addcmul_(h,h,value=1-.999)
            v.addcdiv_(m,s.sqrt().div_(correction).add_(1.e-8),value=-step)
    return dict(step=j,key=key(theta),grad=norm.item(),loss=loss.item(),forecast=answer.item(),
                paired=both.item(),reward=digest(data(inputs[2])),
                before=[digest(data(v)) for v in (*inputs[:2],reply,change)]),key(gradients)


def design(i):
    r = Random(18596350+i)
    def complement(c):
        return 287+32*c-(c%32)
    def fresh(base):
        while True:
            v = r.randrange(256) if base is None else base
            f = 256+32*v+r.randrange(32)
            if f not in used:
                used.add(f)
                return f
    while True:
        first = r.sample(range(256),14)
        support = list(map(complement,first[:4]))
        anchors = list(map(complement,first[6:10]))
        used = set(support)
        support.extend(fresh(None) for _ in range(4))
        if used.isdisjoint(anchors):
            break
    used.update(anchors)
    result = first[:6]+support+first[6:]+anchors+[fresh(c) for c in first[10:]]
    require(len(result)==len(set(result))==30,'schedule')
    return result


def source(i):
    r = Random(18496350+i)
    def next_rule():
        columns = r.sample(range(8),4)
        literals = [r.randrange(2) for _ in range(4)]
        return [(columns[j],literals[j],columns[j+1],literals[j+1]) for j in (0,2)]
    return next_rule(),next_rule(),r.randrange(2),r.sample(['latch','recheck'],2)


def question(c):
    p,q,s = unpack(c)
    word = [448+2*p,897+2*q]
    if s is not None:
        word.extend((1408+2*s,word[1]))
    return word


def answers(rule,eligible,c):
    # Both replies follow from the two possible branches of the first decision.
    def test(clauses,p,q):
        f = context(p,q)
        return any(f[i]==b and f[j]==v for i,b,j,v in clauses)
    a,b,t = unpack(c)
    approved = test(rule,a,b)
    if t is None:
        return int(approved),int(approved)
    if approved:
        reply = int(not test(rule,b,t))
        return reply,reply
    wait = test(eligible,a,b) and test(rule,t,b)
    return int(wait),int(wait and test(eligible,t,b))


def episode(i):
    codes = design(i)
    a,d,flag,order = source(i)
    outcomes = [answers(a,d,c) for c in codes]
    both = [[1-flag]*2+[flag^u[int(kind=='recheck')] for u in outcomes] for kind in order]
    before = [row[:16] for row in both]
    paths = [[453],[449]]+[question(c) for c in codes]
    n = 2*sum(map(len,paths))
    bill = dict(resets=2*len(paths),replies=2*len(paths),ids=n,parents=n,metadata_bits=5*n,values=n,
                deliveries=n,retries=2*sum(len(w)-len(set(w)) for w in paths))
    return dict(i=i,codes=codes,observed=before,commit=digest([codes,before]),
                future=[row[16:] for row in both],bill=bill)


def practice(root):
    src = root/'practice'
    practice_lock = stamp(PFILES)
    require(load(src/'key')==practice_lock,'practice source lock')
    require({p.name for p in src.glob('*.json')}=={f'{j}.json' for j in range(500)},'blocks')
    fees,counts = Counter(),Counter()
    changed = Counter()
    batches,index = [],[]
    for j in range(500):
        observed,_ = load(src/f'{j}.json')
        rows = [episode(i) for i in range(20*j,20*(j+1))]
        require(wire(observed)==wire(rows),'practice block '+str(j))
        index.append(digest(rows))
        for row in rows:
            fees.update(row['bill'])
            past,future = [sum(i!=j for i,j in zip(*row[k],strict=True)) for k in ('observed','future')]
            counts['input_differences'] += past
            counts['target_differences'] += future
            changed[f'{int(bool(past))}{int(bool(future))}'] += 1
        batches.append(tensors(rows))
    require(load(src/'index')==index,'practice index')
    return batches,dict(index=digest(index),practice=digest(practice_lock),files=stamp(TFILES)),dict(
        fees=fees,changes=counts,presence=changed)


def match(weights,parameters):
    require(set(weights)==set(NAMES),'parameter census')
    for name,v in zip(NAMES,parameters,strict=True):
        w = weights[name]
        require(v.dtype==w.dtype and torch.equal(v,w) and data(v)==data(w),'snapshot '+name)


def optimizer(saved,moments):
    part, = saved['param_groups']
    require(part['lr']==.003 and tuple(part['betas'])==(.9,.999) and part['eps']==1e-8 and
            not any(part[k] for k in ('weight_decay','amsgrad','maximize')) and
            part['params']==list(range(len(NAMES))),'Adam')
    require(set(saved['state'])==set(part['params']),'optimizer census')
    for i,(m,v) in enumerate(moments):
        z = saved['state'][i]
        require(z['step'].item()==500 and torch.equal(z['exp_avg'],m) and
                torch.equal(z['exp_avg_sq'],v),'moments')


def resume(state):
    stream = io.BytesIO()
    torch.save(state,stream)
    stream.seek(0)
    return torch.load(stream,weights_only=True,map_location='cpu')


def replay(root,run,lock,batches):
    mode = 'live' if run=='parity' else run
    folder = root/('paired-'+run)
    start = dict(lock,mode=mode)
    require(load(folder/'lock')==start,'training lock')
    log = load(folder/'steps.json')
    last = torch.load(folder/'state.pt',weights_only=True,map_location='cpu')
    require(wire(log)==wire(last['steps']) and last['lock']==start,'terminal snapshot')
    require(len(log)==len(batches)==500,'step count')
    state = create()
    snapshots = {}
    trajectory,gradients = [],[]
    clipped = 0
    def compare(n):
        match(torch.load(folder/f'{n}.pt',weights_only=True,map_location='cpu'),state[0])
        snapshots[n] = key(state[0])
    compare(0)
    for j,(record,inputs) in enumerate(zip(log,batches)):
        row,grad = advance(state,mode,inputs,j)
        expected = {k:v for k,v in record.items() if k not in ('read','update','peak')}
        require(wire(row)==wire(expected),f'{run} {j} '+str([k for k in row if row[k]!=expected.get(k)]))
        clipped += int(row['grad']>2)
        trajectory.append(row)
        gradients.append(grad)
        if j+1 in SNAPS:
            compare(j+1)
        if run=='parity' and j==4:
            state = resume(state)
    match(last['net'],state[0])
    optimizer(last['opt'],state[1])
    return dict(steps=len(trajectory),snapshots=snapshots,clipped=clipped,
                gradients=digest(gradients),trajectory=digest(trajectory))


def run(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    batches,lock,review = practice(root)
    review.update(index=lock['index'],source=digest(lock),runs={})
    for mode in MODES:
        review['runs'][mode] = replay(root,mode,lock,batches)
    require(review['runs']['live']==review['runs']['parity'],'interruption')
    return review


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),separators=(',',':'),sort_keys=True))
