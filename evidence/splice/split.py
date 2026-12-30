"""Exhaustive readout and refit bounds for any refinement by incoming edges."""
from collections import Counter
from pathlib import Path
import json
from lab.graph import check
from work.route import canonical
from .obscured import A,artifact,draw,refit,step,majority
from .access import observed_paths

ROOT=Path(__file__).parent


def incoming(table,w):
    return step(table,w[:-1])*A+w[-1]


def redirect(t,part):
    # The original reset is an additional node without a readout use.
    # A copy's outgoing row is the row of the destination it refines.
    check(len(t)==len(part) and max(part)<15)
    dest={}
    for group,d in zip(part,t,strict=True):
        check(dest.setdefault(group,d)==d)
    check(set(dest)==set(range(len(dest))))
    return [1+part[i*A+x] for i in [0]+[dest[g] for g in range(len(dest))] for x in range(A)]


def run(table,paid,checkset):
    states=len(table)//A
    accessible=set(observed_paths(table,states,A) if states>1 else [0])
    check(len(accessible)==states)
    measured=[(incoming(table,w),y) for w,y in paid]
    scored=[(incoming(table,w),y) for w,y in checkset]
    actual=Counter(scored)
    votes=[Counter(measured[:k]) for k in (16,32)]
    fallback=[int(sum(y for w,y in paid[:k])*2>k) for k in (16,32)]
    def fits(group,j):
        agree=sum(votes[j][z,1]-votes[j][z,0] for z in group)
        seen=sum(votes[j][z,1]+votes[j][z,0] for z in group)
        return int(agree>0) if seen else fallback[j]
    def hits(group,y):
        return sum(actual[z,y] for z in group)
    groupings={key:[] for key in ['early','late','preserve','joint']}
    tested=0
    for d in range(states):
        members=[i for i,r in enumerate(table) if r==d]
        if not members:
            continue
        parent=fits(members,0)
        options=[]
        for bits in range(1<<(len(members)-1)):
            left=[z for j,z in enumerate(members) if bits>>j&1]
            parts=[r for r in (left,[z for z in members if z not in left]) if r]
            same=all(fits(r,0)==parent for r in parts)
            a,b=[sum(hits(r,fits(r,i)) for r in parts) for i in (0,1)]
            options.append((a,b,same,parts))
        tested+=len(options)
        for key,j in [('early',0),('late',1),('preserve',1),('joint',None)]:
            v=max((z for z in options if z[2] or key!='preserve'),
                  key=lambda z:z[j] if j is not None else z[0]+z[1])
            groupings[key].extend(v[3])
    results={'tested':tested,'ceiling':sum(max(actual[i,0],actual[i,1]) for i in range(len(table)))}
    groupings['all']=[[i] for i in range(len(table))]
    goals=[w for w,y in checkset]
    def evaluate(t):
        raw=artifact(t)
        return [sum(y==z for (w,y),z in zip(checkset,refit(raw,paid[:n],goals),strict=True))
                for n in (16,32)]
    results['base']=evaluate(table)
    for key,groups in groupings.items():
        parts=[None]*len(table)
        for i,g in enumerate(groups):
            for z in g:
                parts[z]=i
        t=redirect(table,parts)
        check(all(step(t,w)==1+parts[incoming(table,w)] for w,y in paid+checkset))
        results[key]=evaluate(t)
        check(results[key]==[sum(hits(g,fits(g,i)) for g in groups) for i in (0,1)])
    a,b=results['base']
    check(results['preserve'][0]==a and b<=results['preserve'][1]<=results['late'][1])
    check(a<=results['early'][0]<=results['ceiling'] and results['late'][1]<=results['ceiling'])
    return results


def panel():
    projected=json.loads((ROOT/'projected.json').read_bytes())
    grade=json.loads((ROOT/'projected_grade.json').read_bytes())
    out=[]
    for c,j in zip(projected,grade,strict=True):
        law,i=c['law'],c['index']
        check((law,i)==(j['law'],j['index']))
        h,rows,q=draw('test-pair',law,i)
        t=[int(x,16) for x in c['results'][0]['picks']['prior-project'][0]]
        r=run(t,rows,[(w,h.ask(w)) for w in q])
        check(r['base']==j['grades'][0]['prior-project'][:2])
        out.append(dict(law=law,index=i,score=r))
    return out


if __name__=='__main__':
    print(canonical(panel()).decode())
