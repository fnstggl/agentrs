"""Scalar enumeration, support tests and the explicit ordered-pair objective."""
from collections import Counter,defaultdict
import json
from itertools import product
from math import log2

import numpy as np
import torch

from lab.question_value import QuestionValue

if __package__:
    from .question_replay import (alias,conditioned,design,initial,measure,sample,
                                  summary,support)
else:
    from question_replay import (alias,conditioned,design,initial,measure,sample,
                                 summary,support)


def scalar(field,mode,word):
    total = 0
    last = False
    for token in word:
        hit = token!=192 and field[12*(token//24)+token%12]
        total += int(hit and not (mode and last))
        last = hit
    return total


def exhaustive(q,y):
    # Explicitly evaluate each admissible in-bin response vector.
    fit = np.empty((2,q.shape[1],7))
    for both,j in product(range(2),range(q.shape[1])):
        bins = defaultdict(list)
        for i in range(len(q)):
            bins[(q[i,j],both*q[i,1])].append(i)
        mass = [len(cell)/len(q) for cell in bins.values()]
        scores = np.zeros(3)
        for ids in bins.values():
            values = y[ids]
            hits = (values[:,None,:]==values[None,:,:]).mean(2)
            bayes = np.mean([max(Counter(col).values()) for col in values.T])
            scores += (bayes,hits.sum()/len(ids),hits.sum(1).max())
        fit[both,j] = [-sum(m*log2(m) for m in mass),sum(m*m for m in mass),
                       len(mass),max(mass),*(scores/len(q))]
    return fit


def boundary_checks():
    # The blank constrains neither mode nor any of the raw proposal strings.
    blank = np.full((1,32),192)
    ids,modes = conditioned(blank,np.array([0]))
    assert len(ids)==2*12*3**7 and modes.sum()==12*3**7
    assert alias([0,12,23,24,36,192]).tolist()==[0,0,11,12,12,96]
    p = support()
    for h,expected in ((0,128),(5,1),(11,128)):
        target = (abs(np.arange(96)%12 - h)<=1)[:,None]
        assert int(np.sum(np.all(p[:96]==target,axis=0)))==expected
    # Separating the global medoid can make it ineligible in a child.
    q = np.zeros((4,3),np.int16)
    q[1:,2] = 1
    y = np.zeros((4,16),np.int16)
    y[1:,:3] = np.eye(3,dtype=np.int16)
    u,s = summary(q,y)
    np.testing.assert_array_equal(s[:,2]-s[:,0],[-1,-1])
    np.testing.assert_allclose(u,exhaustive(q,y),atol=1.e-14,rtol=0)


def audit_uniform():
    inspected = []
    for j in range(16):
        row,info,(a,b,ref,goals,r,words,anchor,field,mode) = sample(0,j,True)
        if info['bank'] in inspected:
            continue
        inspected.append(info['bank'])
        probes = np.vstack([np.full(32,192),anchor,words])
        q,y = measure(field,mode,probes),measure(field,mode,ref)
        for i in (0,len(field.T)-1):
            assert q[i].tolist()==[scalar(field[:,i],mode[i],w) for w in probes]
            assert y[i].tolist()==[scalar(field[:,i],mode[i],w) for w in ref]
        expected = exhaustive(a,b)
        bank = exhaustive(q,y)
        for inputs,truth in (((a,b),expected),((q,y),bank)):
            reconstructed,integer = summary(*inputs)
            np.testing.assert_allclose(reconstructed,truth,atol=1.e-13,rtol=0)
            np.testing.assert_allclose(integer/(len(inputs[0])*16),truth[:,:,6],atol=1.e-13,rtol=0)
        gain = (expected[:,2:,6]-expected[:,:1,6]).T
        np.testing.assert_array_equal(row[:,-4:-2],gain)
        np.testing.assert_array_equal(row[:,-2:],np.roll(gain,r,axis=0))
        assert 1<=r<48
    assert set(inspected)=={16,32,64,96}


def counterfactual():
    rng = np.random.default_rng([741183,0,0])
    w,y = initial(rng)
    ids,modes = conditioned(w,y)
    n = int(rng.choice([16,32,64,96]))
    picked = rng.integers(len(ids),size=n)
    actual = support()[:,ids[picked]]
    mode = modes[picked]
    state = rng.bit_generator.state
    _,words,_,_,x = design(rng,actual,mode)
    rng.bit_generator.state = state
    # Hold the random tape fixed, replace all hypotheses by one.
    _,alternative,_,_,z = design(rng,np.repeat(actual[:,:1],n,axis=1),np.repeat(mode[:1],n))
    np.testing.assert_array_equal(x[:32,:12],z[:32,:12])
    np.testing.assert_array_equal(words[:32],alternative[:32])
    changes = int((x[32:,:12]!=z[32:,:12]).any(axis=1).sum())
    assert changes>0
    return changes


def objective(arm,examples):
    torch.manual_seed(7251497)
    model = QuestionValue(45,12 if arm=='blind' else 0).double()
    x = examples[:,:,:45].clone().requires_grad_(True)
    t = examples[:,:,47:] if arm=='shifted' else examples[:,:,45:47]
    loss = model.loss(x,t)
    weights = list(model.parameters())
    observed = torch.autograd.grad(loss,[x,*weights])
    width = 12 if arm=='blind' else 45
    z = x[:,:,:width]
    for i in range(0,6,2):
        layer = model.net[i]
        z = z@layer.weight[:,:z.shape[-1]].T+layer.bias
        if i<4:
            z = z*torch.sigmoid(z)
    predicted = z/5
    pair = (predicted[:,:,None]-predicted[:,None])-(t[:,:,None]-t[:,None])
    direct = 25*((predicted-t).square().mean()+pair.square().mean())
    assert abs(direct.item()-loss.item())<1e-12
    manual = torch.autograd.grad(direct,[x,*weights])
    error = max((actual-check).abs().max().item() for actual,check in zip(observed,manual))
    assert error<1e-11
    with torch.no_grad():
        direction = torch.randn_like(weights[-1])
        expected = (direction*observed[-1]).sum().item()
        saved = weights[-1].clone()
        weights[-1].copy_(saved+1.e-5*direction)
        above = model.loss(x,t).item()
        weights[-1].copy_(saved-1.e-5*direction)
        below = model.loss(x,t).item()
        weights[-1].copy_(saved)
        assert abs((above-below)/2.e-5-expected)<1.e-8
    if arm=='blind':
        assert not observed[0][:,:,12:].count_nonzero()
        assert not observed[1][:,12:].count_nonzero()
        altered = x.detach().clone()
        altered[:,:,12:] = torch.randn_like(altered[:,:,12:])
        assert torch.equal(model(x),model(altered))
    return error


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    boundary_checks()
    audit_uniform()
    edits = counterfactual()
    examples = torch.tensor(np.stack([sample(0,j)[0] for j in range(4)]),dtype=torch.float64)
    errors = {arm:objective(arm,examples) for arm in ('credit','shifted','blind')}
    return dict(max_errors=errors,edited_syntax_changes=edits,integer_agreement=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
