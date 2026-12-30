"""Independent reference equations for the practice compiler and matched feedback."""
import json
import torch

if __package__:
    from .replay_training import batch, prior, sites, stimulus, EventSplit
else:
    from replay_training import batch, prior, sites, stimulus, EventSplit


def explicit(m,a,lag,x,y,tau,hard):
    # Reconstruct each GRU message and gate explicitly. Use independent
    # indexing of sender addresses and receiver values at every token.
    linear = lambda t,layer: t@layer.weight.T + layer.bias
    avg = lag.sum(-1)/lag.shape[-1]
    seeds = torch.stack((a, torch.diagonal(lag,dim1=1,dim2=2), a-a*a, avg,
                         (lag*lag).mean(2), avg.mean(1)[:,None]+a*0), -1)
    h = linear(seeds,m.seed[0])
    h = torch.tanh(linear(h*torch.sigmoid(h),m.seed[2]))
    for _ in range(2):
        msg = linear(h,m.send)
        first = torch.bmm(lag,msg)/a.shape[1]
        centered = torch.bmm(lag-avg[:,:,None],msg)/a.shape[1]
        inbox = torch.cat((first,centered),dim=2)
        r,z,n = (inbox@m.step.weight_ih.T+m.step.bias_ih).chunk(3,-1)
        rr,zz,nn = (h@m.step.weight_hh.T+m.step.bias_hh).chunk(3,-1)
        update = torch.sigmoid(z+zz)
        candidate = torch.tanh(n+torch.sigmoid(r+rr)*nn)
        h = update*h + (1-update)*candidate
    logits = linear(h,m.place)/tau
    soft = torch.exp(logits-torch.logsumexp(logits,-1,keepdim=True))
    address = soft
    if hard:
        one = torch.zeros_like(soft).scatter_(2,logits.argmax(2,keepdim=True),1.)
        address = one.detach()+soft-soft.detach()
    reset = torch.zeros_like(address[:,:1])
    reset[:,:,0] = 1.
    address = torch.cat((address,reset),dim=1)
    values = torch.cat((a[:,:,None],a[:,:,None]*torch.sigmoid(linear(h,m.read))),dim=2)
    values = torch.cat((values,torch.zeros_like(values[:,:1])),dim=1)
    previous = x.roll(1,-1)
    previous[:,:,0] = a.shape[1]
    idx = torch.arange(len(x))[:,None,None]
    counts = (address[idx,previous]*values[idx,x]).sum(-1).sum(-1)
    e1,e2,f = (counts-y).split((12,12,32),dim=1)
    loss = ((e1.square().mean()+e2.square().mean())/4 + (e2-e1).square().mean()
            + f.square().mean()/32 + 0.001*soft[:,:,1:].sum(-1).mean())
    return loss,counts


def posterior_check():
    # Direct conditional expectation from all surviving histories.
    import numpy as np
    w,r,q,y = stimulus(0,0)
    (a,b,x,_),info = batch(0,0)
    p = prior()
    selected = p[:,sites(w)]
    dose = selected.sum(2)
    flags = selected.copy()
    flags[:,:,1:] &= ~selected[:,:,:-1]
    recovery = flags.sum(2)
    ids = sites(q)
    inp = np.pad(b.numpy(),((0,0),(0,1),(0,1)))
    base = np.pad(a.numpy(),((0,0),(0,1)))
    prev = np.pad(ids[:,:-1],((0,0),(1,0)),constant_values=96)
    twins = 0
    for i in (0,7,16,31):
        d = (dose==r[i]).all(1)
        k = (recovery==r[i]).all(1)
        total = int(d.sum()+k.sum())
        assert info['bank'][i]==total
        bits = p[k][:,ids]
        run = bits.copy()
        run[:,:,1:] &= ~bits[:,:,:-1]
        direct = (p[d][:,ids].sum((0,2))+run.sum((0,2)))/total
        expected = (base[i,ids]-inp[i,prev,ids]).sum(-1,dtype=np.float64)
        np.testing.assert_allclose(expected,direct,rtol=0,atol=2e-6)
        # Same measured prefix, different suffix counts under both modes.
        # Features are common to every consistent hidden explanation.
        ambiguous = p[d & k]
        if len(ambiguous):
            bits = ambiguous[:,ids]
            if (bits[:,:,1:] & bits[:,:,:-1]).any():
                twins += 1
    assert twins>0
    assert set(np.unique(y[:,:12]-y[:,12:24])).issubset({0,1})
    assert np.array_equal(x.numpy()[0],ids)


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    posterior_check()
    results = []
    for j in (0,80,499):
        (a,b,x,y),_ = batch(0,j)
        a,b,y = a[:4].double(),b[:4].double(),y.double()
        if j==80:
            y = torch.cat((y[-1:],y[:-1]))
        x,y = x[:4],y[:4]
        torch.manual_seed(2371353)
        model = EventSplit().double()
        params = list(model.parameters())
        tau,hard = max(0.4,1-j/240),j>=80
        v = model.loss(a,b,x,y,tau,hard)
        saved = torch.autograd.grad(v,params)
        ref,counts = explicit(model,a,b,x,y,tau,hard)
        grads = torch.autograd.grad(ref,params)
        torch.testing.assert_close(v,ref,rtol=1e-10,atol=1e-11)
        pred = model.predict(a,b,x,tau,hard)[0]
        torch.testing.assert_close(pred,counts,rtol=1e-10,atol=1e-11)
        maxerr = max(float((l-r).abs().max()) for l,r in zip(saved,grads))
        assert maxerr < 1e-10
        # Only the soft forward map has the corresponding ordinary derivative.
        if not hard:
            delta = [torch.randn_like(t)/t.numel()**.5 for t in params]
            orig = [t.detach().clone() for t in params]
            directional = sum((d*s).sum().item() for d,s in zip(delta,saved))
            values = []
            with torch.no_grad():
                for sign in (-1,1):
                    for t,o,d in zip(params,orig,delta):
                        t.copy_(o+sign*1.e-5*d)
                    values.append(model.loss(a,b,x,y,tau,hard).item())
                for t,o in zip(params,orig):
                    t.copy_(o)
            assert abs(directional-(values[1]-values[0])/2.e-5)<1.e-8
        # Simultaneous relabeling of input sites leaves the count unchanged.
        perm = torch.randperm(96)
        inv = torch.cat((perm.argsort(),torch.tensor([96])))
        rotated = model.predict(a[:,perm],b[:,perm][:,:,perm],inv[x],tau,hard)[0]
        torch.testing.assert_close(pred,rotated,rtol=1e-10,atol=1e-11)
        results.append(dict(batch=j,rotated_feedback=j==80,hard=hard,max_gradient_error=maxerr))
    return results


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
