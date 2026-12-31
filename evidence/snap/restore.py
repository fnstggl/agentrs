"""Reconstitute only the locally needed statistics from published observations."""
import gzip,json,sys
import numpy as np
from . import train,judgment as j
from .records import path,digest,canonical,require,commit_once,measure


def restore(h):
    a=json.loads(gzip.decompress(path('practice-'+str(h)).read_bytes()))
    require(a['h']==h and len(a['receipts'])==101,'practice')
    prior=digest(canonical(['snap',h]))
    states=j.initial()
    installed=0
    for b,r in enumerate(a['receipts']):
        require((r['parent'],r['h'],r['b'])==(prior,h,b),'chain')
        ev=r['event']
        x,u,s=train.design(h,b)
        require(np.concatenate([x,u],1).astype('u1').tobytes().hex()==ev['x'],'orders')
        if b:
            def bits(k):
                return np.unpackbits(np.frombuffer(bytes.fromhex(ev[k]),'u1')).reshape(train.N,16,4)
            y=bits('first')
            rows=[j.proposals(q.tolist(),v.tolist(),f,True)for q,v,f in zip(x,y,u,strict=True)]
            _,_,p,c,w=zip(*rows)
            f,o,t=j.features(x,y,u,np.stack(p),np.asarray(c))
            require(digest(f.tobytes())==ev['features']and digest(canonical(w))==ev['work'],'generation')
            states=j.update(states,f,o,t,bits('later'),s)
        row=dict(r,state=states.astype('<f8').tobytes().hex())
        train.decode(row)
        prior=digest(canonical(row))
        require(prior==(a['end']if b==100 else a['receipts'][b+1]['parent']),'commitment')
        if b in train.STOPS:
            target=train.checkpoint(h,b)
            target.parent.mkdir(exist_ok=True,parents=True)
            if target.exists():
                require(digest(target.read_bytes())==prior,'local conflict')
            else:
                commit_once(target,canonical(row))
                installed+=1
    return dict(h=h,installed=installed,end=prior)


if __name__=='__main__':
    for h in list(map(int,sys.argv[1:])) or range(8):
        print(measure(restore,h),flush=True)
