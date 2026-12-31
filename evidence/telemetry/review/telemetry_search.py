"""Read back explored point scores, work and shorter-prefix accounting."""
from collections import Counter
from math import fsum,log
from pathlib import Path
import sys
if __package__:
    from . import telemetry_weights as stats,telemetry_orders as orders
else:
    import telemetry_weights as stats,telemetry_orders as orders
s,require=stats.s,stats.require


def installed(choice,method):
    w=choice['work']
    require(w[method]==[choice['posted'],choice['edges']],'selection')
    return w


def measures(model):
    a,b=model['shared'],model['emission']
    require(model['cost']==dict(cpu=a['cpu']+b['cpu'],wall=a['wall']+b['wall'],
                                kib=max(a['kib'],b['kib'])),'shared search meter')


def accesses(w):
    return sum(w['evaluations'])+sum(w['cache_hits'])


def extra(work,base):
    # Shorter belief calls use 120 singleton enumerations plus 896
    # initial particles and 448 resampled representatives apiece.
    moved=sum(k for k,scale in zip(work['tested'],work['gain_log_evidence']) if scale>=1.e-8)
    calls=accesses(work)-accesses(base)-3*(120+3*448)-work['projection_scores']-moved
    for key in ('neighbor_tests','proposals'):
        calls-=sum(work[key])-sum(base[key])
    # Remaining calls include one per pre-collapse atom and at most
    # 33 + 3*34 further evaluations of distinct seeds.
    local=sum(work['local_graphs'])-sum(base['local_graphs'])
    require(360<=calls<=3*(120+896)+local+135,"prefix atom and seed accounting")
    return calls


def ordinary(a,b,x,y):
    m=installed(a,'map')
    p=installed(b,'project')
    require({k:m[k] for k in m if k not in ('evaluations','cache_hits','projection_scores',
            'integration_frames','edit_starts')}=={k:p[k] for k in m if k not in ('evaluations',
            'cache_hits','projection_scores','integration_frames','edit_starts')},'shared posterior')
    require(accesses(p)-accesses(m)==p['projection_scores'],'projection access count')
    error=stats.posterior(x,y,m,False)
    return stats.work(m,'map')+stats.work(p,'project'),error


def recovery(base,proj,stable,peak,x,y):
    v,w=installed(stable,'project'),installed(peak,'map')
    require(v==w and stable['shared']==peak['shared'],'one recovered search')
    for c in (stable,peak):
        measures(c)
    require(v['initial_map']==base['map'] and v['initial_mode_mass']==base['mode_mass'],
            'original search')
    n=len(x)
    lengths=(n//2,3*n//4,n-1)
    require(v['prefixes']==3 and v['prefix_records']==sum(lengths) and v['queries']==n,
            'input deadlines')
    require(v['bank']==512 and len(v['counts'])==4 and sum(v['counts'])==512 and
            min(v['counts'])>=0,'resample count')
    tests=v['tested']
    gain=v['gain_log_evidence']
    require(len(tests)==len(gain)==2 and min(gain)>=0 and v['replaced'] is (max(gain)>=1.e-8),
            'replacement threshold')
    for i in range(2):
        excess=v['neighbor_tests'][i]-base['neighbor_tests'][i]
        require(0<=tests[i]<=excess+135 and (tests[i] or gain[i]==0),'tested candidates')
        require(max(base['normal_log_smc'][i],base['normal_log_lower'][i])+gain[i]<1e-8,
                'mass within prior')
    score=stats.joint(x,y,v['map'])
    delta=score-base['max_log_joint']
    changed=v['map']!=base['map']
    require(abs(v['max_log_joint']-score)<1e-10 and delta>=-1e-10,'improved point')
    if changed:
        policy,edges=v['map']
        require(len(edges)==16 and tests[int(policy)]>0,'new point tested')
        z=max(base['normal_log_smc'][int(policy)],base['normal_log_lower'][int(policy)])
        require(score<=log(.2)+z+gain[int(policy)]+1e-10,'point outside support estimate')
    if not v['replaced'] and not changed:
        for k in ('project','distance','map_distance','projection_scores','integration_frames'):
            require(v[k]==proj[k],'unchanged search')
    items=stats.work(v,'stable',base)
    items.update(dict(short_inputs=sum(lengths),tested=sum(tests),replaced=int(v['replaced']),
                      extra_atoms_and_seeds=extra(v,base),new_map=int(changed),
                      new_project=int(v['project']!=proj['project'])))
    return items,abs(score-v['max_log_joint'])


def audit(folder,buyer):
    histories=s.read(folder,'tapes-'+buyer)
    fitted=s.read(folder,'fit-'+buyer)
    refined=s.read(folder,'refine-'+buyer)
    work={}
    worst=Counter()
    clocks=[]
    joint=[]
    for n,tag in ((16,''),(32,'-cold')):
        a,b=Counter(),Counter()
        for key,tape in histories.items():
            x,y=orders.verify(tape)
            x,y=x[:n],y[:n]
            require(fitted[key]['sha']==refined[key]['sha']==tape['sha'],'receipt')
            f=fitted[key]['arms']
            original=f['map'+tag]
            projected=f['projected'+tag]
            c,d=ordinary(original,projected,x,y)
            a.update(c)
            r=refined[key]['arms']
            stable,peak=r['stable'+tag],r['peak'+tag]
            e,delta=recovery(original['work'],projected['work'],stable,peak,x,y)
            b.update(e)
            d['peak_score']=delta
            for k,v in d.items():
                worst[k]=max(worst[k],v)
            for item in (original,projected,stable,peak):
                clocks.append(item['cost'])
            joint.extend((original['cost'],projected['cost'],stable['shared'],stable['emission'],
                          peak['emission']))
        work[str(n)]=dict(base_both_calls=a,refine_shared_once=b)
    return dict(sources={k:s.sha(list(v.values())) for k,v in
            (('tapes',histories),('fit',fitted),('refine',refined))},
            shared_physical_cost=s.timing(joint),per_method_cost=s.timing(clocks),
            work=work,max_error=worst)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('telemetry')
    print(s.canonical({b:audit(root,b) for b in sys.argv[2:] or s.BUYERS}).decode())
