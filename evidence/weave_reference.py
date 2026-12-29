"""Secondary conventional controls and independent checks on causal traces.

The conventional estimators receive only the target support and test inputs.
Report same paid measurements separately from prefixes of a passive stream.
"""
from weave_trial import environments,ORIGIN_W,torch,time,sys,json,np
from audit_weave import read,verify,Path
from compose_study import conventional


def mixture(x,y,q):
    # All nonempty feature subsets. Average GP means, integrating out
    # amplitude under a common scale prior. Constant term for offsets.
    x,y,q=x.double(),y.double(),q.double()
    d=x.shape[1]
    m=((torch.arange(1,2**d)[:,None]>>torch.arange(d))&1).double()
    w=m/m.sum(1,keepdim=True)
    def kernels(test):
        dist=torch.einsum("ijd,sd->sij",(test[:,None]-x[None]).square(),w)
        dot=torch.einsum("ijd,sd->sij",test[:,None]*x[None],w)
        return torch.cat([1+(-dist/l).exp() for l in (.22,.75,2.5)]+[1+dot,(1+dot).square()])
    K=kernels(x)
    cross=kernels(q)
    ll,means=[],[]
    for noise in (.003,.06,.5):
        L=torch.linalg.cholesky(K+noise*torch.eye(len(x),dtype=x.dtype))
        a=torch.cholesky_solve(y[:,None].expand(len(K),-1,-1),L).squeeze(-1)
        ll.append(-L.diagonal(dim1=1,dim2=2).log().sum(1)-.5*len(y)*((a@y)/len(y)).clamp_min(1e-14).log())
        means.append((cross@a[:,:,None]).squeeze(-1))
    return torch.cat(ll).softmax(0)@torch.cat(means)


def evaluate(data):
    out=[]
    t=time.process_time()
    for i,h in enumerate(data):
        _,problems,route=environments(ORIGIN_W,i)
        assert np.array_equal(route,h['route'])
        assert torch.equal(problems[1][0],problems[2][0])
        rows=[]
        for r,(x,y) in zip(h['rows'],problems):
            for arm,v in r.items():
                for j,(forecast,alt,error) in zip(v['ids'],v['trace']):
                    assert abs(forecast-error-float(y[j+8]))<2e-6
            paid=list(range(8))+[8+j for j in r['live']['ids']]
            loss=lambda pred:float((pred-y[56:]).square().mean())
            scores=[]
            for ids in (list(range(8)),paid,list(range(12)),list(range(32))):
                for f in (conventional,mixture):
                    scores.append(loss(f(x[ids],y[ids],x[56:])))
            rows.append(scores)
        out.append(rows)
    return dict(cpu=time.process_time()-t,rows=out,means=np.array(out).mean((0,1)).tolist(),
                columns=[f'{k}_{v}' for k in ('first8','same12','first12','first32') for v in ('cv','gp')])


if __name__=='__main__':
    data=read(sys.argv[1:])
    verify(data,read([Path(__file__).with_name('weave_banks.jsonl')]))
    print(json.dumps(evaluate(data),allow_nan=False))
