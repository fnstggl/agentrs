from incremental import *
from feasibility import practice
import json,sys,subprocess

def grade(seed,d,w):
    p,x,y=practice(seed,d)
    tape=list(zip(x[:32].tolist(),y[:32].tolist()))
    result=dict(seed=seed,d=d,arms={})
    predictions=[]
    for rule in ('base16','live','pooled','pooled32','unguided'):
        s=Grow(w,'error' if rule=='unguided' else 'learn',seed)
        if rule=='base16':
            s.archive.extend(tape[:16],[])
            options=s.archive.ranked()
            g=options[0] if options else 0
        else:
            for n in ((8,12,16) if rule=='live' else (32,) if rule=='pooled32' else (16,)):
                g=s.step(tape[:n],10 if rule=='live' else 16)
            options=s.pool
        co=run(g,x)
        n=32 if rule=='pooled32' else 16
        assert not options or np.array_equal(co[:n],y[:n])
        predictions.append(g)
        result['arms'][rule]=dict(g=g,covered=int(any(np.array_equal(run(q,x),y) for q in options)),
            matches=len(options),grade=int((co[32:]==y[32:]).sum()),work=s.work())
        del s
    out=json.loads(subprocess.check_output([sys.executable,'-IB','../deliberation/fresh.py'],
        input=json.dumps([[emit(p) for p in predictions],x[32:].tolist()]),text=True))
    assert np.array_equal(np.array(out)[:,:,-1],np.array([run(g,x[32:]) for g in predictions]))
    return result

if __name__=='__main__':
    m=Model.load()
    for i in range(7200,7206):
        for d in (3,5,6):print(json.dumps(grade(i,d,m),separators=(',',':')),flush=True)
