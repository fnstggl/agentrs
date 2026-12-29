"""Reproduce the soft search and intervene only on the shortlist."""
import sys,json,time,glob
from dataclasses import replace
from refine_study import F,history,problem,generator,learned_bank,host,r,key,A,paired,np,torch


def one(bank,x,y,policy):
    h=host(x,y)
    art,tr,s=r.E.research_episode(bank,h,24,None,policy=policy)
    def score(p,n):
        fresh=A.Host(h.X[:n],h.y[:n],h.offers,None)
        pred=r.E.deploy(p,fresh,None,None,x[56:])
        return round(float((pred-y[56:]).square().mean()),8)
    curve=[score(k['before'],8+j) for j,k in enumerate(tr)]+[score(art,32)]
    return dict(loss=curve,ids=[k['row'] for k in tr],evicted=[j for j,k in enumerate(tr) if k['evicted']],
                selected=[k['selected'] for k in tr],old12=score(tr[3]['before'],12),
                first12=score(tr[0]['before'],12),final=key(art),fits=s['fits'])


def check(i,source):
    seed=source['seed']
    assert source['i']==i and seed==2629000+i*3000
    start=time.process_time()
    f,change=generator(seed,i)
    _,_,bank=learned_bank(seed,i)
    rng=np.random.default_rng(seed+1800)
    theta=rng.uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    axis=history(seed,change,v,bank[1])[-1].direction()
    practice=time.process_time()-start
    rows=[]
    for j in range(2):
        a=rng.choice([-1,1])*rng.uniform(.12,.48)
        for mode,u in [('related',v),('changed',np.array([-v[1],v[0]]))]:
            x,y=problem(seed+2200+j,f,change(a*u),j)
            start_rule=F.Explore(axis)
            old=one(bank,x,y,start_rule)
            prev=source['rows'][len(rows)]['arms']['soft']
            assert old['ids']==[k[0] for k in prev['path']]
            assert old['loss'][::4][:3]+[old['loss'][16],old['loss'][24]]==prev['loss']
            carry=replace(start_rule,carry=True)
            live=one(bank,x,y,carry)
            shadow=one(bank,x,y,replace(carry,force=tuple(old['ids'])))
            assert old['ids'][:4]==live['ids'][:4] and old['ids']==shadow['ids']
            assert old['loss'][:4]==live['loss'][:4] and live['loss'][4]==shadow['loss'][4]
            if 4 not in old['evicted']:
                assert old['loss'][4]==live['loss'][4]
            assert old['fits']==live['fits']==shadow['fits']==531200
            rows.append(dict(mode=mode,j=j,old=old,carry=live,matched=shadow))
    return dict(i=i,seed=seed,cpu=time.process_time()-start,practice=practice,rows=rows)


def summarize(data):
    assert [b['i'] for b in data]==list(range(12))
    flat=[r for b in data for r in b['rows']]
    out=dict(cpu=sum(b['cpu'] for b in data),practice=sum(b['practice'] for b in data),
             fits=sum(r[k]['fits'] for r in flat for k in ('carry','old','matched')),
             evicted12=sum(4 in r['old']['evicted'] for r in flat),
             failures12=[(j,r['old']['loss'][0],r['old']['loss'][4],4 in r['old']['evicted'],
                          r['old']['old12'],r['old']['first12'],r['carry']['loss'][4])
                         for j,r in enumerate(flat) if r['old']['loss'][4]>.4])
    L={k:np.array([r[k]['loss'] for r in flat]).reshape(12,4,25) for k in ('old','carry','matched')}
    for k,z in L.items():
        gap=L['old']-z
        out[k]=dict(curve=z.mean((0,1)).tolist(),gap=[paired(g) for g in gap.mean(1).T],
                    average=paired(gap[:,:,1:].mean((1,2))),over_point_one=(z>.1).sum((0,1)).tolist())
    return out


if __name__=='__main__':
    def read(paths):
        return [json.loads(l) for p in paths for l in open(p)]
    if sys.argv[1]=='read':
        print(json.dumps(summarize(read(sys.argv[2:])),indent=2))
    else:
        original=read(sorted(glob.glob('evidence/refined_?.jsonl')))
        for i in map(int,sys.argv[1:]):
            print(json.dumps(check(i,original[i]),separators=(',',':')),flush=True)
