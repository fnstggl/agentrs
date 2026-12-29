"""Predeclared held-out calibration. Python 3.12 + NumPy."""
import json
import numpy as np
import control_actor as mean
import control_power as power
from control_rig import build,hypotheses,assess,intervene,fit,deploy,Public,Host


def reference(p):
    i=np.arange(len(p.x))
    z=2*p.y[i,:,p.goal]-1
    return np.abs(((2*p.x-1)*z[:,:,None]).sum(1)).argmax(1)


def exhaustive(seed=907):
    h=build(128,seed)
    p=h.visible
    ok,b=hypotheses(p)
    i=np.arange(len(p.x))
    target=h.wire[i,p.goal]
    assert (ok.sum(1)==2).all()
    alt=(ok&(np.arange(6)!=target[:,None])).argmax(1)
    w=h.wire.copy()
    w[i,p.goal]=alt
    d=h.bias.copy()
    d[i,p.goal]=b[i,alt]
    twin=Host(p,w,d)
    start=p.x
    for j in range(3):
        assert ((start[i,:,w[:,j]]^d[:,j,None])==p.y[:,:,j]).all()
    for a in range(7):
        act=np.full(len(i),a)
        x,y=intervene(h,act)
        u,v=intervene(twin,act)
        assert np.array_equal(x,u)
        score,hit,bought=assess(h,act)
        assert np.array_equal((y!=v).any(1),bought)
        model=fit(p,x,y)
        for word in range(64):
            q=np.broadcast_to((word>>np.arange(6))&1,(len(i),6))
            choose=(q[i,target]^h.bias[i,p.goal])!=(q[i,alt]^d[i,p.goal])
            correct=deploy(model,q)==(q[i,target]^h.bias[i,p.goal])
            assert np.array_equal(correct[choose],hit[choose])
    return True


def trial(seed):
    h=build(512,seed+900000)
    i=np.arange(512)
    a=reference(h.visible)
    assert assess(h,a)[1].mean()==1.
    r=dict(seed=seed,mean=mean.train(seed),power=power.train(seed))
    r["random"]=float(assess(h,np.random.default_rng(seed+7600).integers(6,size=512))[1].mean())
    return r


def summary(rows):
    idx=np.random.default_rng(413).integers(16,size=(20000,16))
    f=lambda a:[round(float(x),6) for x in (a.mean(),*np.quantile(a[idx].mean(1),[.025,.975]))]
    agg={}
    for n in ["0","320","3200","16000","32000"]:
        q={}
        for key in ["hit","both","utility","crossed","diagnostic","stop"]:
            a,b=[np.array([r[k][n][key] for r in rows]) for k in ("power","mean")]
            q[key]=[f(a),f(b),f(a-b)]
        agg[n]=q
    return dict(checkpoints=agg,random=f(np.array([r["random"] for r in rows])))


if __name__=="__main__":
    import sys
    assert exhaustive()
    if len(sys.argv)>1:
        for i in range(int(sys.argv[1]),int(sys.argv[2])):
            print(json.dumps(trial(i),separators=(",",":")),flush=True)
    else:
        data=[json.loads(l) for j in range(4) for l in open(f"control{j}.jsonl")]
        assert [v["seed"] for v in data]==list(range(24,40))
        print(json.dumps(summary(data),indent=1))
