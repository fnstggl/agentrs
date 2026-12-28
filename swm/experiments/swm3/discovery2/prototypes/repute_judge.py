import pickle,numpy as np,torch,sys; torch.set_num_threads(1)
import repute as Q
from swm2.discovery2.claims import boot
from swm2.discovery2.sustain import cost
X=pickle.load(open(sys.argv[1],"rb")); env=np.array([x["env"] for x in X]); kd=np.array([x["kind"] for x in X]); ks=np.array([x["k"] for x in X])
# scale of the judge from stored errors: solve from G and truth
def score(x,Y):
    y0,U,t=x["judge"]; e=((Y-t)**2).mean(1); s=x.setdefault("s2",None)
    if s is None:
        a=((x["G"].astype(float)-t[None])**2).mean(2); E2=x["E"].astype(float)**2*a.shape[-1]; ok=x["E"].ravel()<2.99
        s=x["s2"]=1/np.linalg.lstsq(a.reshape(-1,a.shape[-1])[ok],E2.ravel()[ok],rcond=None)[0]
    er=np.minimum(np.sqrt(np.maximum((e/s).mean(1),0)),3.0); return np.log(np.mean(er**2)+.01)
def show(name,f):
    s=np.array([score(x,f(x)) for x in X]); out=[]
    for e in ("mix","unlike"):
        g=env==e; d=(base-s)[g]; out.append(f"{e} {s[g].mean():.2f} gain {np.round(boot(d,kd[g]),2)} by k {[round(float((base-s)[g&(ks==k)].mean()),2) for k in np.unique(ks)]}")
    print(name.ljust(22)," | ".join(out)); return s
base=np.array([score(x,x["G"][0].astype(float)) for x in X])
mixw=lambda p: (lambda x: np.einsum("a,aqtn->qtn",p(x),x["G"].astype(float)))
from swm2.discovery2.rec import art
fame=pickle.load(open(art("proto_rep2.pkl"),"rb"))["fame"]
for x in X: x["S"]=Q.signs(x["leads"],x["own"],x["steps"],fame)
show("open",lambda x:x["G"][2].astype(float)); show("even",mixw(lambda x:np.ones(3)/3))
A_=("open against without, unseen","careful against without, unseen")
sets={"all signs":(),"no unseen":A_,"unseen only":tuple(s for s in Q.SIGNS if s not in A_),"unseen+lead":tuple(s for s in Q.SIGNS if s not in A_ and "lead" not in s),"no steps":("log time steps measured",),"no reputation":tuple(s for s in Q.SIGNS if "reput" in s)}
for n,dr in sets.items():
    T=[]
    for s in range(3): Q.fit(["proto_rep2.pkl"],f"tmp{s}.pkl",seed=s,drop=dr); T.append(Q.Trust(f"tmp{s}.pkl"))
    show(n,mixw(lambda x:np.mean([t(x["S"]) for t in T],0)))
T=[]
for s in range(3): Q.fit(["proto_rep2.pkl"],f"tmp{s}.pkl",seed=s,exchanged=True); T.append(Q.Trust(f"tmp{s}.pkl"))
show("exchanged",mixw(lambda x:np.mean([t(x["S"]) for t in T],0)))
show("hand: unseen error",lambda x:x["G"][2 if x["k"]==1 or x["own"][2]<x["own"][0] else 0].astype(float))
print("== paired, trust against ...")
def pair(a,b,n):
    print(n,{e:np.round(boot((b-a)[env==e],kd[env==e]),2).tolist() for e in ("mix","unlike")})
import io,contextlib
def q(f):
    with contextlib.redirect_stdout(io.StringIO()): return show("",f)
def trust(**kw):
    T=[]
    for s in range(3): Q.fit(["proto_rep2.pkl"],f"tmp{s}.pkl",seed=s,**kw); T.append(Q.Trust(f"tmp{s}.pkl"))
    return q(mixw(lambda x:np.mean([t(x["S"]) for t in T],0)))
t=trust(); pair(t,trust(exchanged=True),"exchanged"); pair(t,q(mixw(lambda x:np.ones(3)/3)),"even"); pair(t,q(lambda x:x["G"][2].astype(float)),"open"); pair(t,q(lambda x:x["G"][1].astype(float)),"careful"); pair(t,base,"none")
