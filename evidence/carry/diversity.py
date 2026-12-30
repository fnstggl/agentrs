"""Measure candidate coverage without the grading targets entering the reader."""
from pathlib import Path
import sys,json,hashlib
import torch,numpy as np
import run

class Audit(run.Traced):
    def believe(self):
        new=self.now is None
        state=super().believe()
        if new:
            self.panels.append((self.advanced,state[0][0].clone(),state[1].exp().clone()))
        return state

def compare(src,path):
    data={}
    run.Traced=Audit
    for arm in ('warm','cold'):
        Audit.panels=[]
        logged=json.loads((Path(path)/'out'/(arm+'32.json')).read_text())
        r,out=run.run(run.packet(src,'public'),run.packet(src,'replies')['replies'],np.arange(6),arm,32)
        assert r['events']==logged['events']
        for k,v in out.items():
            assert v['graph']==logged['outputs'][k]['graph']
        data[arm]=Audit.panels
    path=Path(src)/'toy_private.npz'
    raw=path.read_bytes()
    assert hashlib.sha1(('blob %d\0'%len(raw)).encode()+raw).hexdigest()=='9952895e02bf2119b6d4de754d04869901000880'
    v=np.load(path,allow_pickle=False)
    actual=torch.tensor(np.c_[v['node'],np.sort(v['place'],axis=1)]).repeat_interleave(2,0)
    result={}
    for arm,panels in data.items():
        for n,p,w in panels:
            p=p.clone()
            p[:,:,1:]=p[:,:,1:].sort(-1).values
            hits=(p==actual[:,None]).all(-1)
            result[arm+str(n+8)]=dict(distinct=[len(torch.unique(q,dim=0)) for q in p],rows=int(hits.any(1).sum()),mass=(hits*w).sum(1).tolist())
    return result
if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(compare(*sys.argv[1:]),indent=1))
