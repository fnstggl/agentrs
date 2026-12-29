# 12 histories (even), composition (h//2)%2. Rival without memory: at the same four best triples, births of BOTH a free word of three inputs and a word built as g(f(a,b),c) from random weights (both levels newborn),
# best 3 look for their own places, best 4 go on 600 steps, chosen by the same kept-back rows. Own arm rerun, unseen labels noise; inner-only columns at the own arm's spots; strong reader for both at 1024
from lib import *
P_=os.path.dirname(os.path.abspath(__file__))+'/scratch.jsonl'; out=open(P_,'a')
have={json.loads(l)['h'] for l in open(P_)}
class Two(torch.nn.Module):
    def __init__(s,seed):
        super().__init__(); s.f,s.g,s.inputs=DE.Word(seed*2+1,2,64),DE.Word(seed*2+2,2,64),3
    def forward(s,x):
        z=s.f(x[...,:2]); return s.g(torch.stack([torch.tanh(z/3)*3,x[...,2]],-1))
def rival(X,y,k,seed):
    t=torch.as_tensor(y[:N]).long(); x=torch.as_tensor(X[:N]); where=DE.spots(X,y,k,None,True)[0][:4]; T=[]
    def go(w,a,b,steps,s):
        p=(tuple(a),tuple(b)); 
        if steps: BO.fit([w,w],p,x,t,k,steps,5e-3 if steps<200 else 3e-3,s)
        return BO.held([w,w],p,x,t,k)
    for i,(a,b) in enumerate(where):
        for j,q in enumerate(itertools.permutations(b)):
            w=DE.Word(seed*1000+10*i+j,3); T.append((go(w,a,q,120,seed),w,(a,q)))
        for u in range(3):
            aa=tuple(v for v in a if v!=a[u])+(a[u],)
            for j,q in enumerate(itertools.permutations(b)):
                w=Two(seed*1000+100*i+10*u+j+77); T.append((go(w,aa,q,120,seed),w,(aa,q)))
    T.sort(key=lambda q:q[0])
    for _,w,p in T[:3]:
        _,s=DE.used(w,None,X[:N],y[:N],k,N,inputs=3,rows=512)
        if set(map(repr,s)) not in [set(map(repr,q)) for _,_,q in T]:
            v=copy.deepcopy(w); T.append((go(v,*s,120,seed),v,tuple(s)))
    T.sort(key=lambda q:q[0]); done=[(go(w,*p,600,seed+1),w,p) for _,w,p in T[:4]]
    return min(done+T[4:],key=lambda q:q[0])
def strong(V,y,k,m): return loss(FO.strong(V[:m],y[:m],k,V[N:]),y[N:])
for h in range(0,24,2):
    if h in have: continue
    c=(h//2)%2; (X,y,k,P,Z,I),new=world(h,c); yb=blind(y,N,k); r=dict(h=h,c=c,loss={},sec={},kept={})
    t=time.process_time(); e,w,p=rival(X,yb,k,1000*h+c); r['kept']['rival'],r['kind']=e,type(w).__name__
    cols=lambda w,known,q,m,n: DE.used(w,known,q[0],blind(q[1],m,q[2]),q[2],m,inputs=n)
    ms=(128,1024); L={}; keep={}
    for m in ms:
        v=[]; keep['rival',m]=[]
        for q in new: u,s=cols(w,None,q,m,3); keep['rival',m].append(u); v.append(read(np.c_[u,q[0]],q[1],q[2],m))
        L[str(m)]=float(np.mean(v))
    r['loss']['rival']=L; r['sec']['rival']=time.process_time()-t; t=time.process_time()
    U=FO.words(W,h,'after 16'); wh,_=DE.spots(X,yb,k,U); e,w,p=DE.born(X,yb,k,wh[:4],U,seed=1000*h+c,again=3); r['kept']['own']=e
    L,Q={},{}
    for m in ms:
        v,z=[],[]; keep['own',m]=[]
        for q in new:
            u,s=cols(w,U,q,m,len(p[0])); keep['own',m].append(u); v.append(read(np.c_[u,q[0]],q[1],q[2],m))
            J=[RC.columns(U[a[0]],q[0],[a[1:]])[0].numpy() for b in s for a in b if isinstance(a,tuple)]
            z.append(read(np.c_[tuple(J)+(q[0],)] if J else q[0],q[1],q[2],m))
        L[str(m)],Q[str(m)]=float(np.mean(v)),float(np.mean(z))
    r['loss']['own'],r['loss']['own, inner words only at its places']=L,Q; r['sec']['own']=time.process_time()-t; t=time.process_time()
    for a in ('own','rival'):
        r['loss'][a+', strong']={'1024':float(np.mean([strong(np.c_[u,q[0]],q[1],q[2],1024) for u,q in zip(keep[a,1024],new)]))}
    r['sec']['strong']=time.process_time()-t; s=stored(h,c)
    r['stored']={a:s['loss'][a] for a in ('after 16','scratch, triples','raw, strong','true','foreign')}; r['kept stored']=s['kept']
    print(json.dumps(r),file=out,flush=True)
