"""Independent readback of the two public toy trace exports. No outcomes needed."""
import hashlib, json, sys
from pathlib import Path
import numpy as np

def load(folder,name,expected):
    path=Path(folder)/('toy_'+name+'.npz')
    data=path.read_bytes()
    if hashlib.sha1(('blob %d\0'%len(data)).encode()+data).hexdigest()!=expected:
        raise ValueError('unexpected practice artifact')
    return dict(np.load(path,allow_pickle=False))

def check(folder):
    a=load(folder,'answers','bcae79375b593ff09eee097ec220e004f7360bea')
    g=load(folder,'graphs','c692da9efca18e9ad1680f3ea46cad568bba116f')
    def require(condition,name):
        if not condition:
            raise ValueError(name)
    for name in ['gain:maker own@8','foreseen:maker own@8','weights:maker own@8','graph:stop at 8','arm:stop at 8']:
        v=(g if name.startswith('graph:') else a)[name]
        require(np.isfinite(v).all() and np.array_equal(v[:,0],v[:,1]),name)
    gain=np.stack([a['gain:maker own@%d'%n] for n in (8,16,24)],axis=-1)
    met=np.isfinite(a['worth:live'])
    raw=float(np.max(abs(gain[met]-a['worth:live'][met])))
    require(np.array_equal(gain[met].astype(a['worth:live'].dtype),a['worth:live'][met]),'fixed versus live')
    for l,r in [('forced','forced, restored'),('forced','maker own at 32, after@32'),
                ('live','live, own signal'),('live','live, poisoned')]:
        for d,key in [(a,'arm:'),(g,'graph:'),(a,'used:')]:
            require(np.array_equal(d[key+l],d[key+r]),key+l+' vs '+r)
    for k in g:
        if k.startswith('graph:'):
            require(g[k].shape==(6,2,8454) and np.isfinite(g[k]).all(),k)
    bad=np.argwhere(g['graph:forced']!=g['graph:planted graph']).tolist()
    require(bad==[[0,0,4321],[3,0,4321]],'mutated graph')
    require(np.array_equal(a['arm:forced'],a['arm:planted graph']),'mutation outputs')
    refused=[]
    for arm in sorted(k[4:] for k in a if k.startswith('arm:')):
        used=a['used:'+arm]
        # A release alone suffices for a lower bound, even if fit records are missing.
        real=a['released:'+arm]|a.get('fitted:'+arm,np.zeros_like(used))
        n=8+real.sum(-1)
        if ('fitted:'+arm not in a or not np.array_equal(real,used) or
            np.max(n)>int(a['budget:'+arm]) or not np.array_equal(n,a.get('cost:'+arm))):
            refused.append([arm,int(n.max())])
    require(refused==[['planted@16',17]],str(refused))
    return dict(max_gap_before_cast=raw,pairs=len(met),batches=a['computed'].tolist(),fixed_live_decisions=int(met.sum()),
                live_total_labels=(8+a['bought:live']).astype(int).tolist(),initial_pair_disagreements=0,
                precision=str(g['graph:live'].dtype),graph_changes=bad,rejected_bills=refused,
                arms=sum(k.startswith('arm:') for k in a),raw_particles_exported=False)

if __name__=='__main__':
    print(json.dumps(check(sys.argv[1]),indent=1))
