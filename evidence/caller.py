"""Trace a trained mixture through the live dispatcher and a controlled cut."""
import time
import json
import numpy as np
import torch
from panels import r,P,groups,AdaptiveMemory,history
from policy import train as buyer
from integrate import train as learn_mix,load
from horizons import plan,Dose
from swm2.v3gpu import integrate as IM
import panels
import challenge


def run():
    t=time.process_time()
    log=np.load('actions.npz')
    old=buyer(log)
    net=learn_mix(load('mix_train.npz'),96)
    mem=AdaptiveMemory().fit(history()[:0])
    with torch.no_grad():
        schedule=plan(log,old.reader)
        steady=Dose(old,schedule,net)
        panels.NEW=challenge.OPS
        g,R,y=groups(938001,4,True)
        def host(cross):
            b=r.bench(g,R,torch.arange(len(y)))
            if cross:
                b._heard=b._true.view(4,5,2,24)[:,[3,2,1,0,4]].reshape_as(b._true)
            return P.Study(b)
        def experiment(cross=False):
            env=host(cross)
            art,trace,s=r.E.research_episode(steady,env,6,None,policy='schedule',memory=mem)
            assert isinstance(art,IM.Distribution)
            assert torch.equal(env.actions,s.count)
            return env,art,trace
        init=time.process_time()-t
        env,art,tr=experiment()
        other,wrong,ct=experiment(True)
        assert len(tr)==len(ct)==6
        assert torch.equal(env._y,other._y) and torch.equal(env._x,other._x)
        assert torch.equal(tr[0]['forecast'],ct[0]['forecast'])
        pred=lambda a:r.E.deploy(a,env,None,None,None)
        true=pred(art)
        severed=pred(wrong)
        assert torch.equal(true,pred(art))
        def score(p):
            return -p.gather(2,y[...,None]).squeeze(2).clamp_min(np.log(1e-4)).mean(1).reshape(4,5)[:,:4]
        return dict(seed=938001,excluded='unrelated',training_and_setup_s=init,
                    total_cpu_s=time.process_time()-t,first_forecast_equal=True,
                    fresh_true=score(true).tolist(),crossed=score(severed).tolist(),
                    true_mean=float(score(true).mean()),cross_mean=float(score(severed).mean()),
                    restored=True,actions=env.actions.tolist(),paid_rows=int(env.actions.sum()*4),
                    first=[dict(action=int(x['action'][0]),prior_forecast=x['forecast'][0,int(x['action'][0])].exp().tolist(),
                                answer=x['observed'][0].tolist()) for x in tr])


if __name__=='__main__':
    print(json.dumps(run(),allow_nan=False,separators=(',',':')))
