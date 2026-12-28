"""Prototype: the general belief (grown.Base), told or finding out which channels and actuators a channel depends on."""
import sys, time, json, math, itertools, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import recall as C, grown, labs as L, newkinds, rec as R
from swm2.discovery2.labs import rng

def parents(w, n=64, seed=0):
    """Privileged: share of the change in the first steps of channel i that is due to v. [N,V]"""
    sp=w.spec(); r=np.random.default_rng(seed); N,M=w.N,w.M; acts=[L.sample_action(sp,r,w.T_long,"probe") for _ in range(n)]
    y0=np.array([a["y0"] for a in acts]); U=np.stack([L.schedule(a,w.T_long,M) for a in acts])[:,:1]
    f=lambda y,u: (w.simulate(y,u,1,rng("wires",0))[:,1]-y)
    b=f(y0,U); S=np.zeros((N,N+M)); perm=r.permutation(n)
    for v in range(N+M):
        y,u=y0.copy(),U.copy()
        if v<N: y[:,v]=y0[perm,v]
        else: u[:,0,v-N]=U[perm,0,v-N]
        S[:,v]=((f(y,u)-b)**2).mean(0)/(2*b.var(0)+1e-12)
    return S

class Belief:
    def __init__(self, base, obs, spec, sets=None, rho=0.5, own=True):
        """sets: None = everything (the present belief); list per channel of allowed sets (tuples of senders); "all" = every set, mixture by evidence with prior rho^size."""
        self.base,self.spec,self.sc=base,spec,np.asarray(spec["size"],float); N,M,dt=spec["N"],spec["M"],spec["dt"]; V=N+M; k=base.k
        P=[base.traces((o["y"]/self.sc).astype(np.float32),o["U"].astype(np.float32),dt) for o in obs]
        self.x,self.m=np.concatenate([p[0] for p in P]),np.concatenate([p[1] for p in P])
        X,r=base.feats(self.x,self.m,N).astype(float),np.concatenate([np.diff(o["y"]/self.sc,axis=0)/dt for o in obs])
        sens,n=2*(np.asarray(obs[0]["sigma"])/self.sc/dt)**2,len(self.x)
        self.node=self.x*np.exp(-base.g["lall"])/np.sqrt(V); Dv=np.stack([base.dist(self.node[:,v:v+1],self.node[:,v:v+1]) for v in range(V)])
        first,eye=np.log(base.variances(V)),np.eye(n); odds=base.g["odds"]-np.log(np.exp(base.g["odds"]).sum()); self.ways=[]
        for i in range(N):
            z=np.swapaxes(base.geo(self.x,self.m,i),0,1); DP,s=base.dist(z,z),base.senders(i,N,V)
            noise=[np.exp(base.logs+base.g["quiet"][q])+sens[i]+1e-6 for q in range(base.ways)]
            pair=[[s[v]*np.exp(-0.5*np.exp(-2*base.g["short"][q])*DP[v])*np.exp(base.g["pair"][q]) for v in range(V)] for q in range(base.ways)]
            c=np.exp(first)*(X[:,i].T@np.linalg.solve((X[:,i]*np.exp(first))@X[:,i].T+sum(pair[0])+np.exp(-0.5*np.exp(-2*base.g["short"][0])*Dv.sum(0))*np.exp(base.g["all"][0])+eye*noise[0],r[:,i]))
            l2=first+np.clip(np.concatenate([np.repeat(base.tighten(c,V),k),[0.0]]),-8,4)
            G=[(X[:,i,v*k:(v+1)*k]*np.exp(l2[v*k:(v+1)*k]))@X[:,i,v*k:(v+1)*k].T for v in range(V)]; g1=math.exp(l2[-1])
            T=[tuple(range(V))] if sets is None else [e for z_ in range(0,V+1) for e in itertools.combinations(range(V),z_) if (i in e or not own)] if sets=="all" else [tuple(sets[i])]
            out=[]
            for e in T:
                K0=sum((G[v] for v in e),np.zeros((n,n)))+g1; DJ=sum((Dv[v] for v in e),np.zeros((n,n))); pr=len(e)*math.log(rho)+(V-len(e))*math.log(1-rho) if sets=="all" else 0.0
                for q in range(base.ways):
                    A=K0+sum((pair[q][v] for v in e),np.zeros((n,n)))+np.exp(-0.5*np.exp(-2*base.g["short"][q])*DJ)*np.exp(base.g["all"][q])+eye*noise[q]
                    Lc=np.linalg.cholesky(A); a=np.linalg.solve(Lc,r[:,i]); out.append((pr+odds[q]-0.5*a@a-np.log(np.diag(Lc)).sum(),e,q,Lc,a))
            E=np.array([o[0] for o in out]); p=np.exp(E-E.max()); p/=p.sum(); keep=[z for z in np.argsort(-p) if p[z]>0.01][:12]; self.ways.append([])
            for z in keep:
                _,e,q,Lc,a=out[z]; a=np.linalg.solve(Lc.T,a); mask=np.concatenate([np.repeat([float(v in e) for v in range(V)],k),[1.0]])
                self.ways[-1].append((p[z]/p[keep].sum(),e,q,a,np.exp(l2)*mask*(X[:,i].T@a)))
        self.use=np.array([[sum(w[0] for w in q if v in w[1]) for v in range(V)] for q in self.ways])
    def predict(self,y0,U,T):
        N,V,dt,base=self.spec["N"],self.spec["N"]+self.spec["M"],self.spec["dt"],self.base; z,U=np.asarray(y0,float)/self.sc,np.asarray(U,float); m,out=np.zeros((len(z),V,2),np.float32),[z]; a=1-np.exp(-dt/base.tau); H=[np.swapaxes(base.geo(self.x,self.m,i),0,1) for i in range(N)]
        for t in range(T):
            x=np.concatenate([z,U[:,t]],1).astype(np.float32); m=m+a*(x[...,None]-m); X,node=base.feats(x,m,N).astype(float),x*np.exp(-base.g["lall"])/np.sqrt(V)
            Dv=np.stack([base.dist(node[:,v:v+1],self.node[:,v:v+1]) for v in range(V)]); d=np.zeros_like(z)
            for i in range(N):
                DP,s=base.dist(np.swapaxes(base.geo(x,m,i),0,1),H[i]),base.senders(i,N,V)
                for p,e,q,w,c in self.ways[i]:
                    f=np.exp(-2*base.g["short"][q]); K=np.exp(-0.5*f*sum((Dv[v] for v in e),np.zeros(Dv.shape[1:])))*np.exp(base.g["all"][q])
                    for v in e: K=K+s[v]*np.exp(-0.5*f*DP[v])*np.exp(base.g["pair"][q])
                    d[:,i]+=p*(X[:,i]@c+K@w)
            z=np.clip(z+dt*d,-20,20); out.append(z)
        return np.stack(out,1)*self.sc

if __name__=="__main__":
    base=grown.Base("E4.kernel.s0"); KS=(1,2,4,8); split=sys.argv[2]; out=[]
    for f in sys.argv[1].split(","):
        for i in L.usable(split,f,2,first=int(sys.argv[4]),limit=400)[0]:
            w,j,_=L.cached(split,f,i); lab,r=L.Lab(w,1e9),rng("steady exam",0,*w.key); v=C.World(lab.spec,[lab.run(L.sample_action(lab.spec,r)) for _ in range(max(KS))],"E4.kernel.s0",base)
            S=parents(w); true=[tuple(sorted({q for q in range(S.shape[1]) if S[c,q]>0.01}|{c})) for c in range(w.N)]
            sc=lambda Y: round(float(np.log(np.mean(j.errors(np.nan_to_num(Y,nan=1e6).clip(-1e6,1e6))**2)+0.01)),2)
            for k in KS:
                row=dict(f=f,w=i,k=k); t=time.process_time()
                for a,s in (("alone",None),("told",true),("found","all")):
                    b=Belief(base,v.o[:k],lab.spec,s); row[a]=sc(b.predict(j.y0,j.U,w.T_long))
                    if a=="found": row["fam"]=[float(np.mean([[ (b.use[c,q]>0.5)==(q in true[c]) for q in range(S.shape[1]) if q!=c] for c in range(w.N)]))]
                out.append(row)
            print(f"{f:10s} {i} parents {[len(q) for q in true]} of {S.shape[1]}",[(q["k"],q["alone"],q["told"],q["found"],round(q["fam"][0],2)) for q in out[-len(KS):]],round(time.process_time()-t,1),"s",flush=True)
        json.dump(out,open(sys.argv[3],"w"))
