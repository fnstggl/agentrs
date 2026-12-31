"""Check checkpoint passage, censoring, and cold Seeker heads on the recorded prefix grid."""
from fractions import Fraction
from pathlib import Path
from collections import Counter
from math import fsum
import json
import sys
if __package__:
    from . import late_math as a
else:
    import late_math as a
h,s,require=a.h,a.s,a.require
GRID=(0,1,2,4,8,16,32)
ARMS={'uniform':'uniform','early':'early','live':'late','shuffled':'late_shuffled'}
THRESHOLD=Fraction(97,100)


def passage(points,x):
    passed=[n for n,q in zip(GRID,points,strict=True) if q>=THRESHOLD]
    k=passed[0] if passed else None
    cost=s.tariff(x[:32 if k is None else k])['actions']
    later=k is not None and any(t>k and q<THRESHOLD for t,q in zip(GRID,points))
    return k,cost,later


def check(folder):
    curves,tapes,goals,locks,grades=[h.read(folder,key) for key in (
        'curve','tapes-seeker','goals','learned-seeker','grade-learned-seeker')]
    summary=json.loads((folder/'curve.json').read_bytes())
    practice=json.loads((folder/'learning.json').read_bytes())
    setup=json.loads((folder/'curve-setup.json').read_bytes())
    require(set(summary)==set(ARMS) and all(set(v)==set(s.LAWS) for v in summary.values()),'tables')
    groups={(m,k):[] for m in ARMS for k in s.LAWS}
    errors=Counter()
    selected={}
    resources={'fit':[],'execute':[],'reused_fit':[],'reused_execute':[]}
    identity={}
    counts=Counter()
    for key,curve in curves.items():
        g,k=key
        x,y=h.check_tape(tapes[key])
        p=practice[g-s.GROUPS.start]
        require(s.sha(p)==locks[key]['practice']==tapes[key]['practice'],'practice source')
        require(curve['sha']==tapes[key]['sha']==locks[key]['sha']==grades[key]['sha'],'purchase')
        w,truth=goals[key]['x'],goals[key]['truth']
        require(goals[key]['digest']==s.sha(w)==grades[key]['goals'] and
                truth==s.site(g,k).prices(w),'goal source')
        require(set(curve['methods'])==set(ARMS),'methods')
        clean=a.exposure(x,y)
        for arm,prior in ARMS.items():
            row=curve['methods'][arm]
            cases=row['curve']
            require(set(cases)==set(map(str,GRID)),'sample points')
            weights=a.m.priors({tag:p['priors'][prior] for tag in a.m.NAMES})[0,a.m.INDEX]
            points=[]
            for n in GRID:
                t=cases[str(n)]
                token=s.sha([p['priors'][prior],x[:n],y[:n]])
                if token not in selected:
                    selected[token]=a.choose(weights,clean[:n],y[:n])[0]['index']
                j=selected[token]
                require(j==t['index'] and t['bill']==s.tariff(x[:n]),'prefix choice and work')
                shift,masks=a.lineage.WORLD[j]
                model=dict(masks=masks,shift=shift,raw=t['program'],hash=t['hash'])
                z,_=a.graph(model,x[:n]+w,j)
                require(z[n:]==t['z'],'goal bits')
                head=s.head(z[:n],y[:n])
                q=s.quality(head,z[n:],truth)[0]
                points.append(q)
                errors['q']=max(errors['q'],abs(float(q)-t['q']))
                errors['head']=max(errors['head'],max(abs(u-float(v)) for u,v in zip(t['head'],head,strict=True)))
                require((t['q']>=.97)==(q>=THRESHOLD),'crossing boundary')
                if n==0:
                    expected=Fraction(1)-sum((10-v)**2 for v in truth)*Fraction(1,256*400)
                    require(head==(Fraction(1,2),)*2 and t['head']==[.5,.5] and q==expected,'prior odds')
                    identity[key]=q
                for field in ('fit','execute'):
                    require(h.eligible(t[field]),'limits')
                    resources[('reused_' if n>=16 else '')+field].append(t[field])
                require(t['reused'] is (n>=16),'charge reuse')
                if n>=16:
                    old=locks[key]['arms'][arm][str(n)]
                    stored=grades[key]['arms'][arm][str(n)]
                    require(t['program']==old['raw'] and old['hash']==stored['hash']==t['hash']
                            and all(t[tag]==stored[tag] for tag in ('head','q','z'))
                            and t['fit']==old['cost'] and t['execute']==stored['cost'],'cold reuse')
                    if n==32:
                        initial=locks[key]['arms'][arm]['16']
                        counts['changed32']+=int(initial['raw']!=t['program'])
                        counts['cold32']+=1
                counts['applications']+=1
            first,bill,later=passage(points,x)
            require(row['first']==first and row['capped_actions']==bill,'first or censored')
            groups[arm,k].append((points,first,bill,later))
    checked={}
    for (arm,k),cases in groups.items():
        expected=summary[arm][k]
        require(len(cases)==8 and expected['caps']==list(GRID),'group membership')
        means=[sum(v[0][i] for v in cases)/8 for i in range(7)]
        hits=[sum(v[0][i]>=THRESHOLD for v in cases) for i in range(7)]
        gain=[q-means[0] for q in means]
        first=[v[1] for v in cases]
        censored=first.count(None)
        charge=sum(v[2] for v in cases)
        require(expected['solved']==hits and expected['first']==first and
            expected['censored']==censored and expected['actions']==charge,'group counts')
        for what,nums in [('q',means),('gain',gain)]:
            errors[what]=max(errors[what],max(abs(float(i)-j)
                        for i,j in zip(nums,expected[what],strict=True)))
        checked.setdefault(arm,{})[k]=dict(means=list(map(float,means)),success=hits,first=first,
            censored=censored,actions=charge,later_below=sum(v[3] for v in cases))
    require(max(errors.values())<1e-12 and len(identity)==40,'grade agreement')
    return dict(curves=s.sha(list(curves.values())),summary=s.sha(summary),caps=GRID,work=counts,
         clocks={k:h.timing(v) for k,v in resources.items()},setup=h.timing(r['cost'] for r in setup),
         groups=checked,peak_error=errors,prior_quality=[float(min(identity.values())),float(max(identity.values()))])


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical(check(folder)).decode())
