# known words at depth ONE only: no second level is born. FA.explain picks two (word, pair); raw inputs + those two columns, same readout. Also the inner columns at their TRUE places
from lib import *
out=open(os.path.dirname(os.path.abspath(__file__))+'/flat.jsonl','a'); t0=time.process_time()
for h in range(24):
    U=FO.words(W,h,'after 16'); un={m:RC.units(f) for m,f in U.items()}
    for c in (0,1):
        (_,new),t=world(h,c),time.process_time(); L={}
        for m in (128,1024):
            v,g=[],[]
            for q in new:
                X,k=q[0],q[2]; yb=blind(q[1],m,k)
                s,_=FA.explain(U,X[:m],yb[:m],k,rows=min(m,256),units=un)
                V=np.stack([RC.columns(U[a],X,[p],un[a])[0].numpy() for a,p in s],1); v.append(read(np.c_[V,X],q[1],k,m)); g.append(sum(frozenset(p) in {frozenset(z[:2]) for z in q[3]} for _,p in s))
            L[str(m)]=float(np.mean(v)); L['right'+str(m)]=float(np.mean(g))
        print(json.dumps(dict(h=h,c=c,flat=L,sec=time.process_time()-t)),file=out,flush=True)
print('done',time.process_time()-t0)
