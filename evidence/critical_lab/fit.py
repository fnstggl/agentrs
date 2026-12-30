import json
from project import project,inputs
from acquire import *

def practice():
    t=process_time()
    X,Y=[],[]
    for i in range(110,210):
        source=project(i,'practice')
        init,more,_=inputs(i)
        # Paired dependency labels are measured with actual two-job
        # interventions. No access to the underlying project graph.
        actual=np.array([source(v.tolist())==2 for v in M[PAIR]])
        plan=list(init)+more
        for n in (8,12,16,24):
            b=Belief([(x,source(x)) for x in plan[:n]])
            assert np.all(actual[pairs(b.lo)]) and not np.any(actual[~pairs(b.hi)])
            X.extend(b.features()[b.free])
            Y.extend(actual[b.free])
    w=logreg(np.array(X),np.array(Y,dtype=float))
    print('edge fit',len(Y),process_time()-t,flush=True)
    rows=[]
    for i in range(310,358):
        ask=project(i,'practice')
        init,more,q=inputs(i)
        q=q[:48]
        goal=list(map(ask,q))
        s=Session([(x,ask(x)) for x in init],w,i)
        for n in range(8,16):
            xs,p,F=s.offer()
            # Paired counterfactual outcomes of the actual one-step editor.
            # Same future random stream regardless of action.
            chosen=s.rng.integers(len(xs))
            trials=list(dict.fromkeys([0,int(chosen),int(F[:,1].argmax()),int(F[:,8].argmax()),len(xs)-1]))
            base=int((value(s.terms,q)==goal).sum())
            state=s.rng.bit_generator.state
            tape,bank=s.tape,s.bank
            results={}
            for j in trials:
                s.bank=bank
                s.rng.bit_generator.state=state
                y=ask(xs[j])
                s.refresh(tape+[(xs[j],y)])
                score=int((value(s.terms,q)==goal).sum())
                results[j]=(y,score)
            for j in trials:
                rows.append([i,n,j,F[j].tolist(),results[j][1],results[0][1],base])
            s.bank=bank
            s.rng.bit_generator.state=state
            s.refresh(tape+[(xs[chosen],results[chosen][0])])
    A=np.array([r[3] for r in rows])
    y=np.array([r[4]-r[5] for r in rows])/48
    def estimate(a):return np.linalg.solve(a.T@a+.5*np.eye(a.shape[1]),a.T@y)
    z=dict(w=w.tolist(),v=estimate(A).tolist(),blind=estimate(A[:,[0,5,6]]).tolist(),
           edges=len(Y),trials=len(rows),better=int((y>0).sum()),worse=int((y<0).sum()),
           cpu=process_time()-t,receipts=100*(45+8+12+16+24)+48*(48+8)+len(rows))
    print({k:v for k,v in z.items() if k not in ('w','v','blind')})
    from gzip import compress
    from base64 import b64encode
    open('lessons.txt','x').write(b64encode(compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)).decode()+'\n')
    json.dump(z,open('prior.json','x'),indent=1)
    open('prior.json','a').write('\n')

if __name__=='__main__':practice()
