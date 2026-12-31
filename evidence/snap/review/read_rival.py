"""Accounting and analytically available checks on the particle competitor."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,archive,require,sha
    from .read_tape import verify
else:
    from read_world import HERE,archive,require,sha
    from read_tape import verify

SCHEDULES=('plain','cover','local','active','rival')
METERS=('site_draws','likelihoods','winner_pairs','color_terms','proposals','invalid',
        'accepted','resampled','threshold_ticks','forecast_ticks','query_scores',
        'predicted_ticks','butterfly_pairs')


def static_likelihood(x,y):
    """Prior masses times likelihood relative to a zero-error prediction."""
    q=np.ravel(x)%16
    d=np.count_nonzero((q[:,None]>=np.arange(4,13))!=np.ravel(y)[:,None],axis=0)
    weights=(19.**(-d)+19.**(d-len(q)))
    return .2*weights[4],.2*sum(v for i,v in enumerate(weights)if i!=4)/16


def particles(m,n,deploy):
    size=2048 if deploy else 1024
    reps=11 if deploy else 1
    steps=18 if deploy else (10 if n>=2 else 0)
    samples=int(deploy or n>=2)
    require(all(type(m[k])is int and m[k]>=0 for k in METERS[:10]))
    require(m['proposals']==size*reps*steps)
    require(m['invalid']+m['accepted']<=m['proposals'])
    valid=m['proposals']-m['invalid']
    require(m['likelihoods']==(1+samples)*size+valid)
    require(m['resampled']==size*reps)
    require(m['winner_pairs']==4*n*m['likelihoods'])
    require(m['color_terms']==140*m['likelihoods'])
    require(m['threshold_ticks']==samples*18*4*n)


def quantized(value,resolution):
    x=value*resolution
    return abs(x-round(x))<1.e-5


def masses(m,x,y,deploy=False):
    prior,shift=static_likelihood(x,y)
    literal,boundary,n,c=m['law_mass']
    require(min(literal,boundary,n,c)>=0 and abs(literal+boundary+n+c-1.)<1.e-8)
    require(abs(literal/(literal+boundary)-prior/(prior+shift))<1.e-10)
    if deploy:
        # Taking the particle-based geometry log evidence as supplied.
        joint=.4*math.exp(m['relative_log_z'])
        require(abs((c+n)-joint/(joint+prior+shift))<1.e-8)
    require(0<m['minimum_ess_ratio']<=1+1.e-12)


def chronology(root):
    data=[]
    stats=Counter()
    for t in archive(root,'buy-rival'):
        verify(t,'rival')
        prior=1.
        for i,e in enumerate(t['events']):
            require(e['before']==t['seals'][i]and e['n']==i)
            curr=dict(zip(METERS,e['counts'],strict=True))
            require(len(e['forecast'])==4)
            if not i:
                require(e['forecast']==[.5]*4 and not any(e['counts'][1:]) and curr['site_draws']>=7168)
            else:
                inc={k:curr[k]-prev[k]for k in METERS}
                particles(inc,i,False)
                if i==1:
                    p=1/(1+19.**(4-2*sum(t['y'][0])))
                    require(e['forecast']==[.05+.9*p]*4)
                    require(not any(e['counts'][9:]))
                else:
                    masses(e,t['x'][:i],t['y'][:i])
                    require(inc['forecast_ticks']==128*192)
                    require(inc['query_scores']==192+4*256+1)
                    require(inc['predicted_ticks']==4*128*inc['query_scores'])
                    require(inc['butterfly_pairs']==4*8*193*inc['query_scores'])
                    require(prior+1.e-12>=e['minimum_ess_ratio'])
                    prior=e['minimum_ess_ratio']
                    require(all(.05-1.e-12<=a<=.95+1.e-12 and quantized((a-.05)/.9,128)
                                for a in e['forecast']))
                    risk=e['empirical']
                    gain=e['benefit']
                    require(quantized(risk,128*192)and .5<=risk<=1)
                    require(quantized(risk+gain,128*192*160000)and -.00000001<=gain<=1.-risk+1.e-10)
                    require(-1.e-10<=e['information']<=4*(1+.05*math.log2(.05)+.95*math.log2(.95))+1.e-10)
                    if i==2:
                        require(np.allclose(e['law_mass'],[.4,.2,.2,.2],atol=1.e-10,rtol=0))
                    stats['designs']+=1
                    stats['options']+=inc['query_scores']
                    stats['zero_benefit']+=int(abs(gain)<1.e-12)
            prev=curr
        require(curr==t['work'])
        data.append([t['sha'],sha(t['events']),sha(curr)])
    return dict(stats=stats,sha=sha(data))


def nominations(root,b):
    stats=Counter()
    data=[]
    for t,r in zip(archive(root,'buy-'+b),archive(root,'alt-'+b),strict=True):
        require(t['sha']==r['sha'])
        require(set(r['arms'])=={a+k for a in ('projection','medoid','peak')for k in ('','-cold')})
        for n,tag in ((16,''),(32,'-cold')):
            w=r['arms']['projection'+tag]['work']
            for method in ('peak','medoid'):
                a=r['arms'][method+tag]
                require(a['work']==w and a['s']==w[method])
            particles(w,n,True)
            masses(w,t['x'][:n],t['y'][:n],True)
            require(w['site_draws']>=2048*7)
            require(w['forecast_ticks']==384*2304)
            require(w['nominees']==400+w['color_fits'])
            require(w['nominee_ticks']==(4*n+2304)*w['nominees'])
            require(0<=w['gray_masks']<=256*w['color_fits']and w['gray_masks']%256==0)
            require(0<=w['starts']<=4)
            u=w['utility']
            require(0<=u[0]<=u[1]<=u[2]<=u[3]<=1.)
            require(all(quantized(a,384*2304) for a in u))
            stats['fits']+=1
            stats['utility_improved']+=int(u[2]>u[1])
            stats['gray_masks']+=w['gray_masks']
            stats['nominees']+=w['nominees']
            data.append([n,t['sha'],sha(w)])
    return dict(stats=stats,sha=sha(data))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    args=p.parse_args()
    out={b:nominations(args.root,b)for b in SCHEDULES}
    out['purchases']=chronology(args.root)
    print(json.dumps(out,sort_keys=True,indent=2))
