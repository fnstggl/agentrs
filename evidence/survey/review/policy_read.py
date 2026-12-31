"""Price, credit, gradient, fitting and A/B checks from the complete branch records."""
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .returns_read import rd,archive,check,GROUP
else:
    from returns_read import rd,archive,check,GROUP

MODES = ('short','delayed','miscredit','blindpath')


def returns(h,n):
    check(h.dtype.kind==n.dtype.kind=='i' and h.shape==(len(n),10) and
          (n>0).all() and (h>=0).all() and (h<=n[:,None]).all(),'integer branch scores')
    # Rational scores and their float64 evaluation in the stated order.
    y = h/n[:,None]
    out = []
    for starts,base,price in [(1,0,1),(5,0,2),(5,9,1)]:
        cols = np.arange(starts,starts+4)
        rational = ((h[:,cols]-h[:,base,None])*1000-price*n[:,None])/(n[:,None]*1000)
        operational = y[:,cols]-y[:,base,None]-price/1000
        check(np.allclose(rational,operational,rtol=0,atol=3e-16),'charged utilities')
        out.append(np.ascontiguousarray(operational))
    check(np.array_equal(out[1].argmax(1),out[2].argmax(1)),'common follow-up')
    return out


def unpack(records):
    features = np.asarray([row['features'] for row in records],np.float32).reshape(-1,4,36)
    hits = np.asarray([row['hits'] for row in records]).reshape(-1,10)
    den = np.asarray([row['den'] for row in records]).reshape(-1)
    return features,*returns(hits,den)


def initialize(group,k):
    torch.manual_seed(351014+group)
    theta = []
    for input_dim,output_dim in [(k,32),(32,1)]:
        a = input_dim**-.5
        for size in ((output_dim,input_dim),(output_dim,)):
            theta.append(torch.empty(size).uniform_(-a,a).requires_grad_())
    return theta


def targets(name,examples):
    x,now,later,_ = examples
    if name=='blindpath':
        x = x[:,:,:12]
    y = now if name=='short' else later
    if name=='miscredit':
        y = y[:,[3,0,1,2]]
    return x,np.ascontiguousarray(y)


def net(v,a):
    return F.linear(torch.tanh(F.linear(a,v[0],v[1])),v[2],v[3])[:,:,0]


def loss(v,a,y):
    err = net(v,a)-y
    # Build this term first to preserve the float32 adjoint accumulation order.
    residual = err.square().mean()
    centered = err-err.mean(dim=-1,keepdim=True)
    return residual+2*centered.square().mean()


def update(theta,m1,m2,grad,i):
    norm = torch.linalg.vector_norm(torch.stack([p.norm() for p in grad]))
    scale = (5./(norm+1.e-6)).clamp(max=1.)
    with torch.no_grad():
        for p,m,v,d in zip(theta,m1,m2,grad):
            d = d*scale
            m.lerp_(d,1-.9)
            v.mul_(.999).addcmul_(d,d,value=1-.999)
            p.addcdiv_(m,v.sqrt()/(1-.999**i)**.5+1.e-8,value=-.006/(1-.9**i))
    return float(norm)


def fit(examples,g,mode,row):
    x,y = targets(mode,examples)
    k = x.shape[-1]
    check(x.shape==(1000,4,k) and y.shape==(1000,4),'training shape')
    mean = np.mean(x,axis=(0,1))
    sd = np.std(x,axis=(0,1))
    sd[sd<.03] = .03
    tensor = torch.from_numpy((x-mean)/sd)
    credit = torch.tensor(y*100,dtype=torch.float32)
    theta = initialize(g,k)
    m1,m2 = ([torch.zeros_like(p) for p in theta] for _ in range(2))
    clipped = 0
    trace = []
    for i in range(240):
        objective = loss(theta,tensor,credit)
        grad = torch.autograd.grad(objective,theta)
        norm = update(theta,m1,m2,grad,i+1)
        clipped += norm>5.
        if i in (0,9,29,99,239):
            trace.append([i,float(objective.detach()),norm])
    check(trace==row['curve'],('optimizer',g,mode,trace,row['curve']))
    params = dict(mean=mean.tolist(),std=sd.tolist(),layers=[t.detach().tolist() for t in theta])
    check(rd.raw(params)==rd.raw(row['parameters']) and rd.digest(rd.raw(params))==row['sha'],
          ('exported parameters',g,mode))
    return [v.detach() for v in theta],mean,sd,clipped


def predict(theta,mean,sd,x):
    scaled = (x[:,:,:len(mean)]-mean)/sd
    agree = net(theta,torch.from_numpy(scaled)).numpy()/100
    # Retain the exported float32 evaluation for exact ranking and printed scores.
    w,b,c,d = (t.numpy() for t in theta)
    hidden = np.tanh(np.matmul(scaled,w.T)+b)
    raw = (np.matmul(hidden,c.T)+d).squeeze(-1)*.01
    check(np.max(np.abs(raw-agree))<2.e-7,'tensor/export disagreement')
    return raw


def grade(record,proposal,utility):
    decision = np.argmax(proposal,axis=1)
    gain = utility[GROUP,decision]
    oracle = utility.max(axis=1)
    regret = oracle-gain
    check(record['predicted']==proposal.tolist() and record['chosen']==decision.tolist()
          and record['realized']==gain.tolist() and record['regret']==regret.tolist(),'choices')
    check(record['correct']==np.count_nonzero(regret==0) and record['mean']==gain.mean()
          and record['best']==oracle.mean() and record['average']==utility.mean(),'outcomes')
    check(abs(record['rmse']-np.linalg.norm(proposal-utility)/20)<1.e-14,'prediction error')
    return decision


def contrast(hits,decisions):
    delayed = decisions['delayed']
    out = {}
    for k,v in decisions.items():
        a = hits[GROUP,delayed]
        b = hits[GROUP,v]
        out[k] = dict(value=float(b.mean()),delta=float((a-b).mean()),
              better=int((a>b).sum()),worse=int((a<b).sum()),best=int((b==hits.max(1)).sum()),
              same_pick=int((v==delayed).sum()))
    return out


def row_effects(held,decisions):
    _,now,late,marginal = held
    return dict(first=contrast(now,decisions),two=contrast(late,decisions),
                added=contrast(marginal,decisions),picked=decisions,
                follow_only=float((late-marginal).mean()),uniform=float(late.mean()),
                best=float(late.max(1).mean()))


def audit():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    values,rows = archive('value'),archive('policies')
    check([r['group'] for r in rows]==[v['group'] for v in values]==list(range(8)),'history')
    controls = Counter()
    results = []
    for group,(source,record) in enumerate(zip(values,rows,strict=True)):
        check(record['weight']==source['prior'] and record['history']==rd.digest(rd.raw(source)),
              'source seal')
        blocks = source['blocks']
        check([b['index'] for b in blocks]==list(range(11)) and set(record['fits'])==set(MODES),
              'fit membership')
        train,held = unpack(blocks[:10]),unpack(blocks[10:])
        check(len(held[0])==100,'held size')
        decisions = {}
        for k in MODES:
            r = record['fits'][k]
            rd.cost(r['cost'])
            theta,mean,sd,clipped = fit(train,group,k,r)
            p = predict(theta,mean,sd,held[0])
            if k=='blindpath':
                shuffled = held[0].copy()
                shuffled[:,:,12:] += 1.e3
                check(np.array_equal(p,predict(theta,mean,sd,shuffled)),'blind features')
            a = grade(r['first'],p,held[1])
            b = grade(r['delayed'],p,held[2])
            check(np.array_equal(a,b),'two different evaluations of one pick')
            decisions[k] = a
            controls.update(models=1,updates=240,clipped=clipped,choices=len(a),offers=p.size)
        results.append(row_effects(held,decisions))
    summary = {}
    for horizon in ('first','two','added'):
        summary[horizon] = {}
        for method in MODES:
            metrics = [r[horizon][method] for r in results]
            item = {k:sum(v[k] for v in metrics) for k in metrics[0]}
            item['value'] /= 8
            item['delta'] /= 8
            item['delta_by_group'] = [v['delta'] for v in metrics]
            summary[horizon][method] = item
    extra = {key:sum(r[key] for r in results)/8 for key in ('uniform','best','follow_only')}
    return dict(counts=controls,effects=summary,reference_two=extra,
                archive=rd.digest(rd.raw(rows)))


if __name__=='__main__':
    print(rd.raw(audit()).decode())
