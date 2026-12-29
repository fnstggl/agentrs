"""Secondary baselines on exactly the purchased supports. No history inputs."""
import json,time,sys
from pathlib import Path
from protect import np,torch,problem,generator,foreign,paired
from compose_study import conventional


def run(data):
    assert len(data)==12
    tic=time.process_time()
    out=[]
    for i,g in enumerate(data):
        seed=g['seed']
        assert i==g['i'] and seed==4170000+3000*i
        f,change=generator(seed,i)
        rng=np.random.default_rng(seed+1800)
        theta=rng.uniform(0,np.pi)
        v=np.array([np.cos(theta),np.sin(theta)])
        for j in range(2):
            amount=rng.choice([-1,1])*rng.uniform(.12,.48)
            for k,u in enumerate((v,np.array([-v[1],v[0]]))):
                arm=g['rows'][2*j+k]['arms']['saved']
                x,y=(foreign if (i+j)%2 else problem)(seed+2200+j,f,change(u*amount),j)
                ids=[8+q[0] for q in arm['path']]
                assert len(ids)==len(set(ids))==4
                assert all(abs(hat-err-float(y[8+row]))<2e-6 for row,hat,err in arm['path'])
                def mse(forecast):
                    return float((forecast-y[56:]).square().mean())
                def predict(s):
                    return mse(conventional(x[s],y[s],x[56:]))
                a=list(range(8))
                out.append([arm['eight'],arm['loss'],predict(a),predict(a+ids),
                            predict(a+a[:4]),predict(a+list(range(8,12))),mse(y[:8].mean())])
    Y=np.array(out)
    return dict(cpu=time.process_time()-tic,columns=['saved8','saved12','kernel8','kernel12','kernelReplay','kernelPassive','constant8'],
                means=Y.mean(0).tolist(),rows=out,
                agent_benefit=paired((Y[:,0]-Y[:,1]).reshape(12,4).mean(1)),
                additional_benefit=paired((Y[:,0]-Y[:,1]-Y[:,2]+Y[:,3]).reshape(12,4).mean(1)),
                kernel_benefit=paired((Y[:,2]-Y[:,3]).reshape(12,4).mean(1)),
                kernel_over_replay=paired((Y[:,4]-Y[:,3]).reshape(12,4).mean(1)))


if __name__=='__main__':
    data=[json.loads(l) for p in sys.argv[1:] for l in Path(p).read_text().splitlines()]
    print(json.dumps(run(data),indent=2,allow_nan=False))
