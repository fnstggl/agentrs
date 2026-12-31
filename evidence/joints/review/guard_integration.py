"""Post hoc finite counterfactual on fixed targets, donor contents and test laws."""
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod
import json
if __package__:
    from . import reuse_check as r, guard_risk
else:
    import reuse_check as r, guard_risk

DEN=20**8
OPTIONS=(None,6,7)
VIEWS=('none','mesh','stop','gate_mesh','gate_stop','guard_only')
RENAMING={None:'none',6:'mesh',7:'stop',15:'none',0:'none'}


@cache
def synthesize(y):
    x,call=r.guard(y)
    out={}
    for p in OPTIONS:
        m=r.decision(x,list(y),r.prior(p))
        exact=guard_risk.solve(x,y,p)
        r.require(exact['index']==m['index'] and exact['pair']==m['pair'],
                  'discrete projection versus rational ordering')
        r.s.near(exact['risk'],m['risk'])
        if call=='Stop' and p in (None,7):
            r.require(5 in exact['pair'] and m['index']==2145 and exact['gap']>0,
                      'Stop collapse')
        index=m['index']
        shifted=index==r.s.WIDTH-1
        fit=r.a.feasible(x,shifted,r.s.MASKS[index])
        coeff=r.a.head(fit,list(y))
        r.s.near(coeff,m['winning_head'])
        out[p]=(index,coeff)
    return x,call,out


def mapping(call):
    coded=r.IDEAL[call]
    return dict(none=None,mesh=6,stop=7,gate_mesh=6 if coded==6 else None,
                gate_stop=7 if coded==7 else None,guard_only=coded)


def trials():
    for y in product(range(2),repeat=8):
        x,call,out=synthesize(y)
        yield y,x,call,out


def weights(x,y,site):
    return prod(t if b else 20-t for b,t in zip(y,site.prices(x)))


def site_metrics(site,goal):
    sums={v:Counter() for v in VIEWS}
    mass=Counter()
    @cache
    def binary(index):
        return r.a.feasible(goal['x'],index==r.s.WIDTH-1,r.s.MASKS[index])
    for y,x,call,models in trials():
        w=weights(x,y,site)
        mass[call]+=w
        scores={c:r.a.quality(head,binary(i),goal['truth'])[:2] for c,(i,head) in models.items()}
        for v,choice in mapping(call).items():
            q,long=scores[choice]
            change=q-scores[None][0]
            relative=q-scores[r.IDEAL[call]][0]
            z=sums[v]
            z['Q']+=q*w
            z['long']+=long*w
            z['delta']+=change*w
            z['vs_guard_only']+=relative*w
            z['gross_harm']+=max(0,-change)*w
            z['harm_2_probability']+=w*(change < -Q(1,50))
            z['active']+=w*(choice is not None)
            z['change']+=w*(models[choice]!=models[None])
            z['differs_guard_only']+=w*(models[choice]!=models[r.IDEAL[call]])
    r.require(sum(mass.values())==DEN,'probability')
    exact={v:{k:Q(t,DEN) for k,t in d.items()} for v,d in sums.items()}
    for field in ('Q','long','delta','gross_harm','active','harm_2_probability','change'):
        r.require(exact['guard_only'][field]==
            exact['gate_mesh'][field]+exact['gate_stop'][field]-exact['none'][field],'disjoint calls')
    return exact


def match(packets,g,k):
    # Once the donor is fixed, all 26 paths reduce to six rules. Check
    # this under every possible guard call and retain the actual aliases.
    aliases={}
    for c in r.IDEAL:
        for name,(packet,_,used) in r.packets_for('guard',g,k,c,packets).items():
            rule='guard_only' if name=='guard_only' else RENAMING[packet]
            if name.startswith('gate_') and rule!='none':
                rule='gate_'+rule
            r.require(mapping(c)[rule]==(used if used in (6,7) else None),'collapsed rule')
            r.require(aliases.setdefault(name,rule)==rule,'pathwise rule')
    return aliases


def mean(values):
    return {key:float(sum(t[key] for t in values)/len(values)) for key in values[0]}


def main():
    targets=r.records('goals-reuse')
    donors=r.records('learned-info',True)
    packets={(g+1000,k,n):(r.extract(row['arms']['live'][str(n)]['raw']),
                             row['arms']['live'][str(n)]['hash'])
             for (g,k),row in donors.items() for n in (16,32)}
    # First fix all hypothesis choices independently of recipients or senders.
    keys=[]
    programs=set()
    changes=Counter()
    offers=set()
    calls=Counter()
    candidates=Counter()
    for y,x,call,bank in trials():
        keys.append([list(y),x,call,[bank[c][0] for c in OPTIONS]])
        programs.update(i for i,_ in bank.values())
        offers.update(tuple(w) for w in x)
        calls[str(call)]+=1
        candidates[str([call,bank[None][0],bank[r.IDEAL[call]][0]])]+=int(call is not None)
        for m,c in mapping(call).items():
            changes[m]+=int(bank[c]!=bank[None])
    r.require(all(not offers.intersection(map(tuple,g['x'])) for g in targets.values()),
              'hypothetical overlap')
    report=dict(possible_probes=len(offers),calls=calls,
                projected_pairs={k:v for k,v in candidates.items() if v},denominator=DEN,histories=len(keys),decisions=3*len(keys),choices=r.sha(keys),
                distinct_programs=len(programs),changed_paths=changes,by_law={})
    for k in r.LAWS:
        rows=[]
        alias={}
        levels={}
        for g in r.GROUPS:
            metric=site_metrics(r.world(g,k),targets[g,k])
            alias[g]=match(packets,g,k)
            levels[g]={v:float(d['Q']) for v,d in metric.items()}
            rows.append({name:metric[v] for name,v in alias[g].items()})
        methods={name:mean([s[name] for s in rows]) for name in sorted(rows[0])}
        report['by_law'][k]=dict(methods=methods,per_group=levels,aliases=alias)
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
