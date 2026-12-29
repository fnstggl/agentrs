"""How good must a table be? Told arms only: stream word, best point of the space, true (practice groups)"""
import sys, json, numpy as np, torch
sys.path.insert(0,'experiments/swm3/v3cpu')
import bank as B
from swm2.v3cpu import bank as BK, family as FA, space as SP, lives as LI, revise as RV, linked as LK, roles as RO
from swm2.investigation import episodes as E
s=SP.load('space.waves12'); a,b=np.meshgrid(RO.GRID,RO.GRID,indexing='ij')
P={o:FA.closest(s,LI.UNKNOWN[o],seed=1,best=12,steps=300) for o in BK.OPS}
print({o:round(v,3) for o,(z,v) in P.items()})
T={o:SP.Point(s,z)(a.ravel(),b.ravel()).reshape(a.shape).astype(np.float32) for o,(z,_) in P.items()}
W=dict(np.load(B.WORDS)); R=B.ROOM
best={o:W['tables'][max(np.flatnonzero(W['names']==o),key=lambda j:W['kin'][j][0])] for o in BK.OPS}
G=[BK.group(('dev','tables',i),E.TRAIN_FAM,W,B.points()) for i in range(int(sys.argv[1]))]
out={}
for g,(pub,host,prv) in enumerate(G):
    R._CACHE.clear(); D=R.Known({q:pub[q] for q in ("seed","d","k","donor_y","first","first_y","lots","asked")}); X=D.X.astype(float); k=D.k; pairs=pub['slots'].reshape(2,2)
    side=X[:,int(prv['column'])]*int(prv['side'])>=0
    for r,j in enumerate(prv['kind']):
        q=BK.KINDS[j]
        if q not in('holds','operation replaced'): continue
        rows=np.r_[pub['first'],pub['lots'][D.far]]; y=np.r_[pub['first_y'],host[r,D.far]].astype(int); at=pub['asked'][r]; dy=pub['donor_y'].astype(int)
        for n,tab in (('true',{o:BK.true(o) for o in BK.OPS}),('best point',T),('stream word',{o:(best[o].T if BK.turned(best[o],o) else best[o]) for o in BK.OPS})):
            ops=[str(o) for o in prv['ops']]; new=list(ops)
            if q=='operation replaced': new[int(prv['node'])]=str(prv['new'])
            see=lambda i:np.clip(np.stack([np.where(side[i],BK.read(tab[new[m]],X[i],pairs[m]),BK.read(tab[ops[m]],X[i],pairs[m])) for m in (0,1)],1),-4,4)
            don=np.clip(np.stack([BK.read(tab[ops[m]],X[:1024],pairs[m]) for m in (0,1)],1),-4,4)
            for reg,(A,v) in (('fresh',(see(rows),y)),('all rows',(np.r_[don,see(rows)],np.r_[dy,y]))):
                p=R.fitted(A.astype(np.float32),v,k)(see(at).astype(np.float32)); l=-np.log(np.maximum(p[np.arange(len(at)),prv['yq'][r]],1e-4))
                o=side[at]; out.setdefault((reg,n,q),[]).append((l[~o].mean(),l[o].mean(),ops,new))
for key,v in out.items(): print(key,'inside %.3f outside %.3f'%(np.mean([x[0] for x in v]),np.mean([x[1] for x in v])),{o:round(np.mean([x[1] for x in v if o in x[3]]),2) for o in BK.OPS})
