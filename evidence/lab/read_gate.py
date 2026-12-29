"""Second reducer for the final G1 panels. Run with assertions enabled.
Uses integer millirewards and bootstrap multiplicities, no policy or metrics imports.
"""
import sys,json
import numpy as np
from .check_source import verify

SCRIPTS=('double','exact','nearest','fitted','fixed','correlation','spread')


def check(rows,expected):
    if not __debug__:
        raise RuntimeError('enable assertions')
    origin=rows[0]['origin']
    assert origin in (840000000,850000000) and all(r['origin']==origin for r in rows)
    replayed=verify(rows,origin)
    picks=np.random.default_rng(901).integers(8,size=(20000,8))
    weights=np.array([np.bincount(b,minlength=8) for b in picks])
    def metric(fn):
        return np.array([sum(fn(r) for r in h['rows']) for h in rows])
    def reward(z):
        if isinstance(z,dict):
            return int(1000*z['quality'])-z['fee']
        return int(1000*z[0])-z[1]
    def bounds(p):
        return np.percentile(p,[2.5,97.5])/384000
    def near(x,y):
        assert np.allclose(x,y,rtol=0,atol=1e-10),(x,y)
    tally={}
    criteria=[]
    for key in ('copies','duplicate'):
        ref=expected[key]
        def profile(name):
            return metric(lambda r:reward(r[key][name]))
        live=profile('live')
        scripts=np.stack([profile(s) for s in SCRIPTS],axis=1)
        delta=(sum(live)-max(scripts.sum(0)))/384000
        interval=bounds(weights@live-(weights@scripts).max(1))
        near([delta,*interval],ref['delta'])
        raw=metric(lambda r:r[key]['live']['quality']).sum()/384
        near(raw,ref['quality']['live'][0])
        for name in ref['net']:
            rewards=profile(name)
            near([sum(rewards)/384000,*bounds(weights@rewards)],ref['net'][name])
        criteria.extend([raw>=.8,delta>=.05,min(interval)>0])
        tally[key]={}
        for arm in ('shuffled','priority','adaptive','buyer','replay'):
            diff=live-profile(arm)
            mismatch=metric(lambda r:r[key][arm]['seq']!=r[key]['live']['seq'])
            tally[key][arm]=dict(net_advantage=sum(diff)/384000,interval=bounds(weights@diff).tolist(),
                                 different_paths=int(mismatch.sum()))
        for r in (r for h in rows for r in h['rows']):
            z=r[key]
            assert z['restored']==z['live'] and z['replay']['novel']==0
            assert z['buyer']['true_fit'] and z['reader']['seq']==z['live']['seq']
            assert z['restart']['quality']==z['live']['quality']
    def loss(r,kind):
        if not r['cut']['matched']:
            return 0
        a=r['cut'][kind]
        assert a['before']==a['restored'] and a['fee']==5
        return reward(a['before'])-reward(a['after'])
    cut=metric(lambda r:loss(r,'target')-loss(r,'sham'))
    cut_ci=bounds(weights@cut)
    near([sum(cut)/384000,*cut_ci],expected['cut']['excess'])
    goals=sum(metric(lambda r:r['goal']['both']))/384
    near(goals,expected['goals'][0])
    criteria.extend([min(cut_ci)>0,goals>=.75])
    for k,optimal in [('free',1000),('joint',960),('solved',1000),('high',500)]:
        loss_total=metric(lambda r:2*optimal-sum(map(reward,r[k])))
        near(sum(loss_total)/768000,expected['regret'][k][0])
        criteria.append(sum(loss_total)<=50*768)
    assert all(criteria)==(expected['verdict']=='pass')
    return dict(origin=origin,replayed=replayed,meets_all=all(criteria),contrasts=tally)


if __name__=='__main__':
    with open(sys.argv[1]) as f,open(sys.argv[2]) as g:
        print(json.dumps(check(list(map(json.loads,f)),json.load(g)),indent=2))
