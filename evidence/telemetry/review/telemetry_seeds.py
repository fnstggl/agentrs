"""Independent public witness for each structural gain on the adaptive tapes."""
from collections import Counter
from math import log
from pathlib import Path
import sys
if __package__:
    from . import telemetry_search as search
else:
    import telemetry_search as search
s,stats,require=search.s,search.stats,search.require


def log_mass(x,y,policy,terms):
    # One exact integer sum over the distinct displayed prefix leaders.
    replies=s.flatten(y)
    weights=[]
    for edges in terms:
        z=s.flatten(s.clean(x,edges,policy))
        weights.append(stats.marginal(s.bins(z,replies)))
    return log(sum(weights))-log(18*stats.LARGE)-len(replies)*log(100)


def audit(folder):
    orders=s.read(folder,'tapes-rival')
    old=s.read(folder,'fit-rival')
    new=s.read(folder,'refine-rival')
    rows=[]
    counts=Counter()
    for key,obs in orders.items():
        paid,labels=search.orders.verify(obs)
        require(obs['sha']==old[key]['sha']==new[key]['sha'],'origin')
        for n,tag in ((16,''),(32,'-cold')):
            x,y=paid[:n],labels[:n]
            previous=old[key]['arms']['projected'+tag]['work']
            recovered=new[key]['arms']['stable'+tag]['work']
            require(previous['map']==recovered['initial_map'],'initial point')
            leaders={}
            for m in (n//2,3*n//4,n-1):
                step=obs['log'][m-2]
                w=step['work']
                require(step['before']==s.sha([x[:m],y[:m],paid[m],w]),'before')
                for name in ('map','highest_mass'):
                    posted,edges=w[name]
                    if len(edges)==16:
                        leaders.setdefault((posted,tuple(edges)),[]).append([m,name])
            counts['prefixes']+=3
            counts['leaders']+=len(leaders)
            gaps=[]
            for policy in (False,True):
                offers=[e for p,e in leaders if p==policy]
                i=int(policy)
                require(len(offers)<=recovered['tested'][i],'census count')
                if offers:
                    mass=log_mass(x,y,policy,offers)
                    baseline=max(previous[k][i] for k in ('normal_log_lower','normal_log_smc'))
                    gap=mass-baseline
                    require(gap<=recovered['gain_log_evidence'][i]+1.e-9,'support gain')
                    require(max(stats.joint(x,y,[policy,list(edge)]) for edge in offers)
                            <=recovered['max_log_joint']+1.e-9,'lost seed')
                    if gap>=1.e-8:
                        require(recovered['replaced'],'missed class')
                        counts['sufficient_to_replace']+=1
                    gaps.append(gap)
                else:
                    gaps.append(None)
            mode,edges=recovered['map']
            delta=stats.joint(x,y,recovered['map'])-stats.joint(x,y,previous['map'])
            if previous['map']!=recovered['map'] or recovered['replaced']:
                rows.append(dict(g=key[0],k=key[1],n=n,seed_margin=gaps,
                     mapped_from=leaders.get((mode,tuple(edges)),[]),gain=delta,
                     changed=previous['project']!=recovered['project'],
                     matches_source=(mode is s.instance(*key).posted and
                                     tuple(edges)==s.instance(*key).edges)))
    return dict(orders=s.sha(list(orders.values())),base=s.sha(list(old.values())),
             recovered=s.sha(list(new.values())),summary=counts,changes=rows)


if __name__=='__main__':
    print(s.canonical(audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path('telemetry'))).decode())
