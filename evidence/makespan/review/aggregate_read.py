"""Verify report lines, finite signatures, orbits and universal-count arithmetic."""
from math import comb,sqrt,log,factorial
from itertools import product
from pathlib import Path
import json
import sys
if __package__:
    from . import calendar_read as m,lock_read as d,incidence as f
else:
    import calendar_read as m,lock_read as d,incidence as f

check=m.check
HERE=Path(__file__).parent



def signatures(folder):
    src=folder/'challenge_limits.json'
    r=json.loads(src.read_bytes())
    summary={}
    for k in m.LAWS[3:]:
        variants=((2,3),(0,2),(2,1),(2,0),(1,2),(0,1),(1,0))
        test=[[(8,8),(4,8),(8,4)],[(1,1),(1,2),(2,1)]]
        known=r['signatures'][k]
        check(set(known)==set(map(str,variants)),'patterns')
        for swap in variants:
            pairs=[[0,1],list(swap)]+[[0,1] for _ in range(22)]
            model=dict(kind=k,v=pairs,bit=0)
            for long in (False,True):
                words=[[8*i]*12*long+[8*i+a-1,8*j+b-1] for i,j in ((0,1),(1,0))
                       for a,b in test[not long]]
                values=m.counts(model,words)
                check(values==m.execute(m.build(model),words)[0]==known[str(swap)][long],'signature')
        entries=[len(set(tuple(x[i]) for x in known.values())) for i in (0,1)]
        directed=k=='Handoff'
        check(entries==[7 if directed else 2]*2,'conflict separation')
        check([f.suffix(directed,0,0,n) for n in range(1,25)]==r[k]['orbits'],'orbit totals')
        # Fixing the noise and meter, terminal ticks of any order with
        # 0..10 jobs lie between 2*max_duration and 2*total_duration.
        channels=1+(8*9*(2 if directed else 1))
        denominator=(56 if directed else 28)**24
        check(denominator==r[k]['denominator'],'pair probabilities')
        bound=channels**14*factorial(8)
        if not directed:
            # Count strings using up to 12 distinct edges by occupancy.
            cells=[1]+[0]*28
            masks=[1,0,0,0]
            for _ in range(24):
                cells=[j*c+((29-j)*cells[j-1] if j else 0) for j,c in enumerate(cells)]
                # Require two specified edges while using only the 18
                # possible edges that let a pair of twins persist.
                nxt=[0]*4
                for i,z in enumerate(masks):
                    nxt[i]+=16*z
                    nxt[i|1]+=z
                    nxt[i|2]+=z
                masks=nxt
            disconnected=sum((comb(8,i)//(2 if i==4 else 1))*(comb(i,2)+comb(8-i,2))**24
                             for i in range(1,5))
            check((bound,disconnected,sum(cells[:13]),masks[-1]*168)==
                  tuple(r[k][q] for q in ('good','disconnected','occupancy','twins')),'bad events')
            bound+=disconnected+sum(cells[:13])+masks[-1]*168
        check(bound/denominator==r[k]['maximum'],'universal bound')
        summary[k]=dict(maximum=bound/denominator,signatures=entries,orbits=r[k]['orbits'][-1])
    return dict(sha=m.sha(src.read_bytes()),counts=summary)


def errors(a,b):
    cd=d.distance(a,b)
    od=sum((a[i][s]==a[j][t])!=(b[i][s]==b[j][t]) for i in range(24) for j in range(i)
           for s,t in product(range(2),repeat=2))
    return cd,od


def read(folder):
    def combine(name):
        return {k:v for suffix in ('_read','_feedback')
                for k,v in json.loads((HERE/(name+suffix+'.json')).read_bytes()).items()}
    reader=combine('calendar')
    records=combine('lock')
    path=folder/'result.json'
    report=json.loads(path.read_bytes())
    all_scores=report['summary']
    names=[]
    sources={}
    def load(arm,buyer):
        file=folder/f'{arm}-{buyer}.json.gz'
        sources[file.name]=m.sha(file.read_bytes())
        return m.archive(folder,arm,buyer)
    for b,receipt in reader.items():
        x,oracle=load('tapes',b),load('grade-oracle',b)
        t=report['clocks'][b]
        check([m.sha(x),m.sha(oracle)]==receipt['archives'] and report['oracle'][b]==receipt['hits']
              and receipt['cost']==t['buy'] and receipt['oracle']==t['oracle'] and
              t['actions']==receipt['charges']['32']['actions'],'oracle')
        for key,r in records.items():
            arm,buyer=key.split('-')
            if buyer!=b:
                continue
            fits=load(arm,b)
            grades=load('grade-'+arm,b)
            check(list(map(m.sha,(x,fits,grades)))==r['archives'] and
                  t[arm]==dict(fit=r['fit'],grade=r['grade']),'stage')
            for method,summary in r['summary'].items():
                tag=b+'-'+method
                names.append(tag)
                for k,metrics in summary.items():
                    s=all_scores[tag][k]
                    first=[[a or 0,h or 0] for a,h in zip(s['freeze']['first'],s['reopen']['first'])]
                    check(m.sha(s['by_group'])==metrics['groups'] and s['hits']==metrics['hits'] and
                          s['solved']==metrics['solved'] and s['failed']==metrics['over'] and
                          m.sha(first)==metrics['first'] and s['absolute']==metrics['mean_error'] and
                          [s[z]['capped'] for z in ('freeze','reopen')]==metrics['capped'] and
                          [s[z]['censored'] for z in ('freeze','reopen')]==metrics['censored'],'totals')
                    p=[(a-h)*100/1024 for a,h in zip(s['hits'],all_scores['challenge-challenge'][k]['hits'])]
                    check(max(abs(a-h) for a,h in zip(p,report['points_minus_challenge'][tag][k]))<1e-10,
                          'contrast')
                    if k in m.LAWS[:3]:
                        continue
                    traces=[]
                    for fit,z,ori in zip(fits,grades,oracle,strict=True):
                        if fit['k']!=k:
                            continue
                        truth=m.world(fit['g'],k)['v']
                        actual=ori['caps']['32']['values']
                        profiles=[]
                        agreements=[]
                        for cap in ('16','32'):
                            model=fit['caps'][cap]['models'][method]
                            mode=model['kind']
                            cd,od=errors(truth,model['v']) if mode in m.LAWS[3:] else (None,None)
                            exact=mode==k and (od if k=='Handoff' else cd)==0
                            profiles.append(dict(mode=mode,right=k==mode,conflict_error=cd,
                                                 directed_error=od,exact=exact))
                        for cap,n in zip(d.CAPS,(16,32,32)):
                            seq=z['caps'][cap][method]['values']
                            agreements.append([sum(a==h for a,h in zip(actual[:n],seq[:n])),
                                               sum(a==h for a,h in zip(actual[32:],seq[n:]))])
                        traces.append(dict(profiles=profiles,agreements=agreements))
                    check(traces==report['decisions'][tag][k],'membership')
    n=len(names)
    comparisons=5*(comb(n,2)+comb(2*n,2))
    r=sqrt(2*log(40*comparisons)/8)
    check(n==report['methods'] and set(names)==set(all_scores) and comparisons==report['M'] and
          report['radius']==r and report['sources']==sources,'comparison count')
    return dict(report=m.sha(path.read_bytes()),methods=n,contrasts=comparisons,radius=r,
                files=len(sources),limits=signatures(folder))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('makespan')
    print(m.canonical(read(folder)).decode())
