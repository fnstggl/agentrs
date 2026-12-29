"""After grading, reconstruct literal target graphs and isolate remaining fit error.

This script never runs the acquisition policy. Its privileged diagnostics
are only meaningful after new episodes have finished and been checked.
"""
from motif_trial import *
from swm2.v3gpu.weave import CV,E
from audit_motif import read,verify


def judge(i,origin=START_M):
    seed=origin+3000*i
    f,gate=generator(seed,i)
    gen=np.random.default_rng(seed+2723)
    links=np.array([gen.permutation(4) for _ in range(2)])
    def make(n,d):
        x=gen.uniform(-1,1,(n,d))
        ops=(f,gate(gen.normal(0,.15,2)))
        slots=tuple(map(int,gen.permutation(d)))
        scale=gen.choice([-1,1])*gen.uniform(.7,1.4)
        return x,ops,slots,scale,gen.uniform(-.5,.5),gen.normal(0,.03,n)
    for _ in gen.permutation(8):
        make(48,4)
    a,b=make(152,5),make(152,5)
    j,k=map(int,gen.integers(8,size=2))
    c=make(152,5)
    p,q,r,s=map(int,gen.integers(2,size=4))
    u,v,w,z,t=c[2]
    def link(o,side,x,y):
        return (o,y,x) if side else (o,x,y)
    def truth(seed,ident,step):
        a,b,c,d,e=seed[2]
        mid,h=divmod(ident,4)
        parent,l=divmod(h,2)
        child,m=divmod(int(links[mid,h]),2)
        final,n=divmod((int(links[child,2*mid+m])+step)%4,2)
        z=link(child,n,(final,a,b),e)
        return link(parent,l,link(mid,m,z,c),d)
    trees=[truth(a,j,0),truth(b,k,0),truth(b,k,int(gen.integers(1,4))),
           (p,(q,u,v),(r,(s,w,z),t))]
    for tree,(x,ops,_,scale,bias,e) in zip(trees,(a,b,b,c)):
        def solve(t):
            if type(t) is int:
                return x[:,t]
            return ops[t[0]](solve(t[1]),solve(t[2]))
        latent=solve(tree)
        y=scale*latent+bias+e
        yield json.loads(json.dumps(tree)),torch.Tensor(x),torch.Tensor(y),torch.Tensor(latent)


def check_one(h):
    start=time.process_time()
    i=h['i']
    bank,axis=load(CACHE,START_M,i)
    _,targets,_=worlds(START_M,i)
    rows=[]
    delta,prior=F.edits(F.Explore(axis))
    for (tree,x,y,latent),(u,v),row in zip(judge(i),targets,h['rows']):
        assert torch.equal(x,u) and torch.equal(y,v)
        direct={}
        for mode,z in row.items():
            for j,(pred,alt,err) in zip(z['ids'],z['trace']):
                assert abs(float(y[8+j])-(pred-err))<2.e-6
            direct[mode]=z['final'].count(tree)
        ids=list(range(8))+[j+8 for j in row['live']['ids']]
        # Oracle A supplies wiring only. Use the learned operations, search
        # over signs and gate edits using support, then fresh affine fits.
        def nest(z):
            return z if type(z) is int else (z[0],nest(z[1]),nest(z[2]))
        prog=[F.C.Program(nest(tree),CV.signs(bank,b),.03) for b in range(4)]
        readings=F.render(prog,x,E.move(bank[1],delta))
        fit,a,b=A.fit(readings[:,ids],y[ids],.03)
        weight=(-fit/max(.005,1.6*float(fit.min())/10)+prior.log().repeat(4)).softmax(0)
        pick=torch.searchsorted(weight.cumsum(0),(torch.arange(8)+.5)/8).clamp(max=len(fit)-1)
        forecast=(a[pick]*readings[pick,56:]+b[pick]).mean(0)
        mse=lambda val:float((val-y[56:]).square().mean())
        # Oracle B also supplies exact continuous operations and gate.
        _,a,b=A.fit(latent[ids],y[ids],.03)
        rows.append(dict(tree=tree,hits=direct,live=row['live']['loss'][-1],wired=mse(forecast),
                         exact=mse(a*latent[56:]+b)))
    return dict(i=i,rows=rows,cpu=time.process_time()-start)


if __name__=='__main__':
    base=Path(__file__).parent
    d=read(sorted(base.glob('motif_?.jsonl')))
    verify(d,read([base/'motif_practice.jsonl']),read([base/'motif_banks.jsonl']))
    for h in d:
        print(json.dumps(check_one(h),allow_nan=False),flush=True)
