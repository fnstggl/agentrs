from pathlib import Path
import json,sys
import numpy as np

def report(folder):
    by={}
    for h in range(8):
        rs=list(map(json.loads,(folder/f'checked{h}.jsonl').read_text().splitlines()))
        assert len(rs)==20
        for i,r in enumerate(rs):
            assert r['seed']==66300000+100*h+i//5 and r['kind']==['csv','lines','runs','keep','relabel'][i%5]
            by.setdefault(r['kind'],[]).append(r['scores'])
    ix=np.random.default_rng(152).integers(8,size=(20000,8))
    def ci(x):
        m=x.reshape(8,4).mean(1)
        return [float(m.mean()),*map(float,np.quantile(m[ix].mean(1),[.025,.975]))]
    out={}
    for k,rs in by.items():
        def q(a,j=0):
            return np.array([r[a]['hit'][j] for r in rs])/2048
        keys=['original','ties','delayed','both','cold']
        stats={a:{f:sum(r[a][f] for r in rs) for f in ('empty','nodes','switches','cpu_ns')} for a in keys}
        quality={}
        for j,n in enumerate(('16','32')):
            arms=[a for a in rs[0] if j or a!='scratch32']
            quality[n]=dict(mean={a:float(q(a,j).mean()) for a in arms},
                            both_minus={a:ci(q('both',j)-q(a,j)) for a in arms},
                            ties_effect=ci(q('ties',j)-q('original',j)),
                            delayed_effect=ci(q('delayed',j)-q('original',j)),
                            history={a:q(a,j).reshape(8,4).mean(1).tolist() for a in keys})
        out[k]=dict(work=stats,quality=quality)
    return out

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    print(json.dumps(report(Path(sys.argv[1])),indent=1))
