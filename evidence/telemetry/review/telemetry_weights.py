"""Independent arithmetic for reported log joints, model masses and work."""
from functools import lru_cache
from math import comb,exp,fsum,log
from collections import Counter
if __package__:
    from . import telemetry_rank as rank
else:
    import telemetry_rank as rank
s,require=rank.s,rank.s.require
LARGE=comb(120,16)
PAIR_BITS={v:1<<i for i,v in enumerate(s.PAIRS)}


def prior(mode,edges):
    require(type(mode) is bool and len(edges) in (1,16),'prior support')
    s.neighbors(tuple(edges))
    if len(edges)==1:
        require(not mode,'one-edge mode')
        return .4 if edges==[3] else .2/119
    return .2/LARGE


def marginal(counts):
    a,b,c,d=counts
    return rank.evidence(a+b+c+d,b+d,c+d,d)


def joint(x,y,model):
    posted,edges=model
    counts=s.bins(s.flatten(s.clean(x,edges,posted)),s.flatten(y))
    return log(marginal(counts))+log(prior(posted,edges)/18)-8*len(x)*log(100)


def singles(x,y):
    by_bit=[0]*16
    mask=0
    for i,(word,bits) in enumerate(zip(x,y,strict=True)):
        prev=0
        for j,(frame,ybit) in enumerate(zip(word,bits,strict=True)):
            delta=prev^frame
            now=1<<(8*i+j)
            mask|=ybit*now
            while delta:
                bit=delta&-delta
                by_bit[bit.bit_length()-1]|=now
                delta-=bit
            prev=frame
    values=[]
    for a in range(16):
        for b in range(a+1,16):
            both=by_bit[a]&by_bit[b]
            values.append(rank.evidence(len(x)*8,mask.bit_count(),both.bit_count(),
                        (mask&both).bit_count()))
    denom=8*len(x)*log(100)+log(18)
    old=log(values[0])+log(.4)-denom
    changed=log(sum(values[1:]))+log(.2/119)-denom
    peak=log(max(values[1:]))+log(.2/119)-denom
    return old,changed,peak


def posterior(x,y,w,buying):
    require(w['queries']==len(x)==len(y),'prefix size')
    require(120<=w['distinct'] and w['bank']==(448 if buying else 512),'bank')
    old,change,peak=singles(x,y)
    total=[old,change]
    for smc,bound,share in zip(w['normal_log_smc'],w['normal_log_lower'],w['local_share'],strict=True):
        require(max(smc,bound)<=1e-10 and abs(exp(min(0,bound-smc))-share)<1e-11,'mass mix')
        total.append(log(.2)+max(smc,bound))
    weights=[exp(t-max(total)) for t in total]
    gap=max(abs(a/fsum(weights)-b) for a,b in zip(weights,w['mode_mass'],strict=True))
    require(gap<1e-10,'mode probabilities')
    require(1/w['distinct']-1e-10<=w['max_mass']<=max(w['mode_mass'])+1e-10,'point mass')
    require(-log(w['max_mass'])-1e-10<=w['posterior_entropy']<=log(w['distinct'])+1e-10,
            'entropy range')
    score=joint(x,y,w['map'])
    delta=abs(w['max_log_joint']-score)
    require(delta<1e-10,'joint evidence')
    require(score+1e-10>=max(old,peak,joint(x,y,w['highest_mass'])),'explored optimum')
    return dict(mode=gap,map_score=delta)


DUAL=('evaluations','cache_hits','proposals','accepted','rejected','self_moves',
        'levels','resampled','neighbor_tests','local_graphs')
SCALAR=('frame_candidates','quota_exclusions','particle_events','entropy_bins',
        'projection_scores','integration_frames','edit_starts')


def work(w,kind,initial=None):
    buying=kind=='buy'
    stats=Counter()
    for k in DUAL:
        t=w[k]
        require(len(t)==2 and all(type(v) is int and v>=0 for v in t),'work counts')
        stats[k]=sum(t)
    for k in SCALAR:
        require(type(w[k]) is int and w[k]>=0,'work units')
        stats[k]=w[k]
    for i in (0,1):
        runs,pop,moves=(2,224,17) if buying else (3,512,27)
        if initial is None:
            require(runs<=w['levels'][i]<=32*runs,'annealing levels')
            require(w['resampled'][i]==pop*w['levels'][i] and
                    w['proposals'][i]==moves*w['resampled'][i],'annealing steps')
        else:
            lev=w['levels'][i]-initial['levels'][i]
            require(6<=lev<=192 and w['resampled'][i]-initial['resampled'][i]==224*lev and
                    w['proposals'][i]-initial['proposals'][i]==17*224*lev,'prefix steps')
            for key in ('levels','resampled','proposals','accepted','rejected','self_moves',
                        'neighbor_tests','local_graphs'):
                require(w[key][i]>=initial[key][i],'prefix accounting')
        require(w['accepted'][i]+w['rejected'][i]==w['proposals'][i] and
                w['self_moves'][i]<=w['accepted'][i],'moves')
        require(w['neighbor_tests'][i]%(16*104)==0,'swap enumeration')
    if initial is None:
        # Subtract all known likelihood calls. The remaining evaluations
        # are one per atom admitted to the combined (pre-collapse) cloud.
        atoms=(stats['evaluations']+stats['cache_hits']-120-2*runs*pop-stats['proposals']-
               stats['neighbor_tests']-w['bank']-stats['projection_scores']-
               int(buying and w['positive_quota']!=-1))
        ceiling=120+stats['local_graphs']+sum(runs*pop for v in w['local_share'] if v<1-1e-12)
        require(w['distinct']<=atoms<=ceiling,'posterior evaluations')
        stats['implied_atoms']=atoms
    if buying:
        require(stats['projection_scores']==stats['edit_starts']==0,'premature projection')
        tests=stats['frame_candidates']
        used=tests-stats['quota_exclusions']
        require(8*398<=tests<=8*430 and tests%16==0,'candidate menu')
        require(stats['particle_events']==used*448 and
                2*used<=stats['entropy_bins']<=256*used,'scored menu')
        quota=w['positive_quota']!=-1
        require(w['confirmation_tests']==(8*w['queries']+used+8 if quota else 0)
                and w['integration_frames']==(6144 if quota else 0),'confirmation charges')
    else:
        require(sum(stats[k] for k in SCALAR[:4])==0,'fit menu')
        if kind=='map':
            require(sum(stats[k] for k in SCALAR[4:])==0,'map projection')
        else:
            f=w['finalists']
            require(1<=f<=192 and w['edit_starts']==2 and
                    0<=w['distance']<=w['map_distance']+1e-12<=1+2e-12,'finalists')
            detail=f+1
            coarse=w['projection_scores']-detail
            require(coarse>=100 and
                    w['integration_frames']==24*(768*(w['bank']+detail)+96*coarse),
                    'projection charges')
            if w['project']==w['map']:
                require(w['distance']==w['map_distance'],'equal finalists')
    return stats
