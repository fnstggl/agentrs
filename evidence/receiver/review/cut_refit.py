"""Post-replay diagnostic. Separate binary head changes from raw retry effects."""
from collections import Counter
from pathlib import Path
import json
import sys
if __package__:
    from .execution_check import BUYERS,g,p,bound,sha,check
else:
    from execution_check import BUYERS,g,p,bound,sha,check


def decompose(truth,live,cut):
    inv=live['sign']^cut['sign']
    x,z=live['answers'],cut['answers']
    y=[v^inv for v in z]
    lost=sum(a==t!=b for a,t,b in zip(x,truth,y,strict=True))
    gained=sum(a!=t==b for a,t,b in zip(x,truth,y,strict=True))
    correct=sum(a==b for a,b in zip(y,truth,strict=True))
    check(correct==live['hits']+gained-lost,'fixed-head agreement')
    raw=gained+lost
    net=cut['gained']-cut['lost']
    check(cut['hits']==live['hits']+net and
          cut['gained']+cut['lost']==(len(x)-raw if inv else raw),'refitted agreement')
    result=dict(flips=inv,raw_changes=raw,lost_fixed=lost,gained_fixed=gained,
                fixed_delta=gained-lost,refit_delta=cut['hits']-correct,total_delta=net)
    return y,result


def run(root,receipt):
    report={}
    keys=[]
    for b in BUYERS:
        flips=[]
        impact={}
        for gid in range(16):
            a,d,flag=bound.policy(gid)
            goals=list(bound.goals(gid))
            for k in g.KINDS:
                f=f'{gid}-{k}.json'
                tape=g.load(root/'buy'/b/f)[0]['tape']
                data=g.load(root/'construct'/b/f)[0]
                m=data['live-16']['graph']['model']
                previous=None
                if m[1]:
                    t=p.table(m[1])
                    yes={(i,j) for i in range(32) for j in range(32) if t[i,j]}
                    disabled=[bound.raw('latch',yes,yes,w) for w in goals]
                for n in (16,32):
                    deployment=g.load(root/f'execute{n}'/b/f)[0]
                    keys.append([b,gid,k,n,sha(tape),sha(data),sha(deployment)])
                    live=deployment['scores']['live-16']
                    cut=deployment['scores']['cut-16']
                    if not m[1]:
                        check(cut['edit'] is None,'unexpected substitution')
                        continue
                    check(k in g.KINDS[3:],'control edit')
                    truth=[bound.raw(k,a,d,w)^flag for w in goals]
                    check(sha(truth)==deployment['truth'],'goal reference')
                    fixed,out=decompose(truth,live,cut)
                    check(fixed==[v^live['sign'] for v in disabled],'equivalent legal guard')
                    if previous is not None:
                        check(previous==fixed,'fixed-head identity across budgets')
                    previous=fixed
                    impact.setdefault(f'{n}/{k}',Counter()).update(out)
                    if out['flips']:
                        flips.append(dict(group=gid,case=k,n=n,live_paid=live['paid'],
                                          cut_paid=cut['paid'],**out))
        report[b]=dict(impact=impact,flips=flips)
    check(sha(keys)==receipt['content'],'deployment receipt')
    return dict(content=sha(keys),buyers=report)


if __name__=='__main__':
    frozen=json.loads(Path(__file__).with_name('execution_check.json').read_bytes())
    print(json.dumps(run(Path(sys.argv[1]),frozen),sort_keys=True,separators=(',',':')))
