"""Independent press generation, analytic law checks and in-memory training replay."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import argparse
import json

import numpy as np
import torch
from lab import credit_map as model
from lab import mixture

MODES = ('live','single','shuffled')
FILES = ('aggregate/train.py','aggregate/practice_data.py','aggregate/plant.py',
         'lab/credit_map.py','lab/mixture.py','aggregate/intervention.md')
TRIPLES = tuple(v for v in product(range(12),repeat=3) if len(set(v))==3)
N = len(TRIPLES)
MULT = 8*(N-8)/(N-1)
SNAPS = (0,5,50,500)


def check(v, why):
    if not v:
        raise ValueError(why)


def canonical(obj):
    return json.dumps(obj,allow_nan=False,separators=(',',':'),sort_keys=True).encode()


def digest(b):
    return sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def verify_block(index, rec):
    """Adjudicator-only generator. Return no binding or recomputed target to fitting."""
    q = Random(901842+index)
    commands = [(0,)*4,(4095,)*4,(0,0,0,0x555),(0,0,4095,0x555)]
    for _ in range(60):
        word = [q.randint(0,4095) for _ in range(4)]
        if q.randint(0,3)==0:
            word[-2] = 4095
        commands.append(tuple(word))
    triples, flips = [], []
    for j in range(20):
        # 807121 + group, group = 100000 + investigation index.
        rng = Random(907121+20*index+j)
        triples.append(rng.sample(TRIPLES,8))
        flips.append(rng.choice([0,1]))
    a,b,c = np.asarray(triples).transpose(2,0,1)
    stored = np.zeros((64,20,8),dtype=np.int64)
    for mask in np.array(commands).T:
        load = mask[:,None,None]
        inp, enable = (load>>a)&1, (load>>b)&1
        stored = np.where(enable,inp,stored)
    flags = (load>>c)&1
    packed = np.where(enable,inp,flags)
    packed[:,1::2] = (stored & flags)[:,1::2]
    normalized = packed.sum(-1).T
    reply = np.where(np.array(flips)[:,None],8-normalized,normalized)
    expected = dict(questions=commands[:32],future=commands[32:],
                    rows=reply.reshape(20,2,32).tolist(),calls=64*20,presses=64*20*4)
    check(canonical(expected)==canonical(rec),f'practice block {index}')


def purchase_log(folder):
    directory = folder/'practice'
    hashes = read(directory/'index')
    check(len(hashes)==500,'practice length')
    data, work = [],Counter()
    for i,value in enumerate(hashes):
        raw = (directory/f'{i}.json').read_bytes()
        check(digest(raw)==value,'block commitment')
        record = json.loads(raw)
        verify_block(i,record)
        check(raw==canonical(record),'serialization')
        panels = np.asarray(record['rows'],dtype=np.float64)
        switch = panels[:,0,0]
        check(np.isin(switch,[0,8]).all() and (switch+panels[:,0,1]==8).all(),'opening')
        observed, target = np.where(switch[:,None,None]==8,8-panels,panels).transpose(1,0,2)
        words = list(map(tuple,record['questions']))
        test = list(map(tuple,record['future']))
        work.update(resets=record['calls'],masks=record['presses'],inverted=int((switch>0).sum()),
                    panels=len(observed),select=len(observed)//2,store=len(observed)//2)
        for n in (16,32):
            sig = {w[-1] for w in words[:n]}
            work[f'future_same_word_{n}'] += sum(w in words[:n] for w in test)
            work[f'future_same_last_{n}'] += sum(w[-1] in sig for w in test)
        data.append((words,test,observed,target))
    work['switch_settings'] = work['masks']*12
    return data, work, digest(canonical(hashes))


def key(net):
    return digest(b''.join(p.detach().numpy().astype('<f4').tobytes() for p in net.parameters()))


def check_tensor_state(left,right):
    check(set(left)==set(right),'tensor keys')
    for name in left:
        check(torch.equal(left[name],right[name]),f'tensor {name}')


def recorded(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def replay(folder,mode,signature,data):
    run = folder/mode
    expected = [mode,signature,{path:digest(Path(path).read_bytes()) for path in FILES}]
    check(canonical(expected)==(run/'lock').read_bytes(),'source or practice lock')
    trace = read(run/'run.json')
    current = recorded(run/'current.pt')
    check(trace==current['log'] and len(trace)==500,'completed log')
    torch.manual_seed(481902)
    net = model.Updater(rounds=1 if mode=='single' else 3)
    opt = torch.optim.Adam(net.parameters(),lr=4e-3)
    snapshots, stream, grad = {}, [],Counter()
    initial = {k:t.clone() for k,t in net.state_dict().items()}

    def snapshot(n):
        if n in SNAPS:
            check_tensor_state(net.state_dict(),recorded(run/f'{n}.pt'))
            snapshots[str(n)] = key(net)

    snapshot(0)
    for i,(q,future,y,target) in enumerate(data):
        opt.zero_grad(set_to_none=True)
        shuffled = np.concatenate([target[10:],target[:10]]) if mode=='shuffled' else target
        expected = torch.tensor(shuffled,dtype=torch.float32)
        terms = []
        for n in (16,32):
            forecast = model.predict(net,q[:n],y[:,:n],future)
            terms.append((forecast-expected).square().mean())
        loss = torch.stack(terms)
        loss.mean().backward()
        for name,p in net.named_parameters():
            if p.grad is not None and torch.count_nonzero(p.grad):
                grad[name] += 1
        size = torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        line = [i,loss.detach().tolist(),float(size),key(net)]
        item = trace[i]
        check(line==[item[j] for j in ('step','loss','grad','key')],f'{mode} training step {i}')
        stream.append(line)
        snapshot(i+1)
    check_tensor_state(net.state_dict(),current['net'])
    actual = opt.state_dict()
    check(actual['param_groups']==current['opt']['param_groups'],'optimizer groups')
    check(set(actual['state'])==set(current['opt']['state']),'optimizer slots')
    for j,item in actual['state'].items():
        check_tensor_state(item,current['opt']['state'][j])
    inactive = sorted(k for k,v in net.state_dict().items() if torch.equal(v,initial[k]))
    check(inactive==(['step.bias','step.weight'] if mode=='single' else []),'active parameters')
    return dict(trace=digest(canonical(stream)),snapshots=snapshots,updated=len(stream),
                nonzero_gradients=grad,unchanged=inactive,clips=sum(v[2]>2. for v in stream),
                optimizer_states=len(actual['state']))


def flags(words):
    """Direct all-predicate features with forward-updated memory."""
    table = ((np.asarray(words,dtype=np.int64)[...,None] >> np.arange(12)) & 1).astype(float)
    a,b,c = np.asarray(TRIPLES).T
    memory = np.zeros((len(words),N))
    for step in range(table.shape[1]):
        v = table[:,step,:]
        memory += v[:,b]*(v[:,a]-memory)
    choose = v[:,b]*v[:,a]+(1-v[:,b])*v[:,c]
    return v, choose, memory*v[:,c]


def precondition(words,y):
    """Independent population second moments and triangular solves."""
    dynamic = np.zeros(len(y),dtype=bool)
    for j,(x,*rest) in enumerate(words):
        for k in range(j):
            if words[j][-1] == words[k][-1]:
                dynamic |= y[:,j] != y[:,k]
    outputs, log = [],[]
    for law,x in enumerate(flags(words)):
        m = x.mean(1)
        second = x@x.T / x.shape[1]
        kernel = MULT * (second - np.outer(m,m)) + .05*np.eye(len(x))
        chol = np.linalg.cholesky(kernel)
        centered = x - m[:,None]
        white = np.linalg.solve(chol,centered)
        r = np.linalg.solve(chol,(y-8*m).T)
        z = np.linalg.solve(chol.T,white)
        leverage = (white**2).sum(0)
        score = r.T@white
        outputs.append((x,z,score,leverage))
        likelihood = -np.log(np.diag(chol)).sum() - (r*r).sum(0)/2
        if law < 2:
            likelihood[dynamic] = -np.inf
        log.append(likelihood)
    log = np.array(log).T
    prob = np.exp(log-np.logaddexp.reduce(log,axis=1,keepdims=True))
    return outputs,prob,dynamic


def close(a,b,why,tol=2e-8):
    error = np.max(np.abs(np.asarray(a)-np.asarray(b)))
    check(error < tol,f'{why}, absolute error {error}')


def audit_laws(data):
    assignments = {}
    for n in (16,32):
        chosen = np.zeros((2,3),dtype=int)
        count = 0
        for history,test,y,_ in data:
            y = y[:,:n]
            args,p,dynamic = precondition(history[:n],y)
            shared,q = model.conditions(history[:n],y)
            close(p,q,'law weights')
            check(np.array_equal(p.argmax(1),q.argmax(1)),'best law')
            check(not dynamic[0::2].any(),'impossible static training target')
            count += int(dynamic.sum())
            for j in (0,1):
                chosen[j] += np.bincount(q[j::2].argmax(1),minlength=3)
            for a,b in zip(args,shared,strict=True):
                for left,right in zip(a,b,strict=True):
                    close(left,right,'preconditioner')
        assignments[str(n)] = dict(top=chosen.tolist(),static_excluded=count)
    return assignments


def weights(theta, rounds, args, y):
    """NumPy updater. Mean/covariance features and explicit normalized exponentials."""
    x,z,s,h = args
    mu = x.mean(axis=0)
    correlation = y@x - np.outer(y.sum(axis=1),mu)
    features = np.stack(np.broadcast_arrays(s*.25,h*.1,(s-h*.5)/6,mu,
                                             correlation*.125,mu-mu**2),axis=2)
    def affine(v,key):
        return v@theta[key+'.weight'].T + theta[key+'.bias']
    residual = affine(features,'encode')
    hidden = np.tanh(residual)
    for i in range(rounds):
        logits = affine(hidden,'logit')[:,:,0]
        ex = np.exp(logits-logits.max(1,keepdims=True))
        mass = ex * (8 / ex.sum(1,keepdims=True))
        if i+1 < rounds:
            feedback = (y - mass@x.T)@z
            channels = np.dstack([hidden,feedback*.25,np.minimum(100*mass,5)])
            hidden = np.tanh(residual + affine(channels,'step'))
    close(mass.sum(1),8,'mass')
    return mass


def numerical(net, words, y, targets, theta=None):
    """Float64 forecast. Only query masks, no replies, are accepted as targets."""
    args,prob,_ = precondition(words,y)
    best = prob.argmax(1)
    fit = np.zeros((len(y),len(targets)))
    if net is not None and theta is None:
        theta = {k:p.detach().numpy().astype(float) for k,p in net.named_parameters()}
    for law,query in enumerate(flags(targets)):
        x,z,s,h = args[law]
        mean = query.mean(1)
        ordinary = 8*mean + MULT/query.shape[1] * s@(query-mean[:,None]).T
        rows = np.flatnonzero(best==law)
        if law and len(rows) and net is not None:
            ordinary[rows] = weights(theta,net.rounds,(x,z,s[rows],h),y[rows])@query.T
        fit += prob[:,law,None] * ordinary
    return fit


def inference(folder, data):
    # Re-evaluate representative trajectories at every saved stage,
    # including an unlabeled eight-step query generated outside assessment.
    rng = Random('aggregate numerical audit')
    extra = [tuple(rng.randrange(4096) for _ in range(8)) for _ in range(16)]
    evaluations = Counter()
    with torch.no_grad():
        for m in MODES:
            net = model.init(m)
            for step in SNAPS:
                net.load_state_dict(recorded(folder/m/f'{step}.pt'))
                history, future, labels, _ = data[(step*17+249)%len(data)]
                for n in (16,32):
                    paid,y = history[:n],labels[:,:n]
                    for query in (future,extra):
                        expected = numerical(net,paid,y,query)
                        actual = model.predict(net,paid,y,query).numpy()
                        close(expected,actual,'nonlinear forecast',tol=1e-4)
                        evaluations['learned_outputs'] += expected.size
                        if m=='live':
                            baseline = numerical(None,paid,y,query)
                            close(model.predict(None,paid,y,query).numpy(),baseline,'control',tol=2e-5)
                            evaluations['baseline_outputs'] += baseline.size
                            # Also compare the separate Gaussian implementation with both signs.
                            group = mixture.moments(query)
                            for j in (0,1):
                                sign = j
                                rows = [(w,int(8-b if sign else b)) for w,b in zip(paid,y[j])]
                                gaussian = mixture.Forecast(rows)
                                check(gaussian.flip==sign,'coding')
                                close(gaussian.mean(group),baseline[j],'mixture agreement')
    return evaluations


def run(cache):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, work, index = purchase_log(cache)
    assignments = audit_laws(data)
    checks = inference(cache,data)
    history = {mode:replay(cache,mode,index,data) for mode in MODES}
    check(len({x['snapshots']['0'] for x in history.values()})==1,'initialization')
    return dict(charges=work,index=index,assignment=assignments,numerical=checks,histories=history)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    print(json.dumps(run(parser.parse_args().cache),sort_keys=True,indent=2))
