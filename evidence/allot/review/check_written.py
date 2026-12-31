"""Replay retained assignment graphs, predecessor interventions and both budget cuts."""
from collections import Counter
from pathlib import Path
import json
import sys
from lab.allot_rule import emit

if __package__:
    from . import check_locked as d
else:
    import check_locked as d

v=d.v
check=v.check
FIRST={'live','initial','early','middle','once','scramble','vote','constant','wrong_rules',
       'no_practice','cut','sham','restore'}
KNOWN={(1,1,1,0,1):'Flexible',(1,1,2,1,2):'Queue'}


def equations(rule,weights,edit,words):
    # Literal scalar truth function on a full 9 by (slots + 1)
    # matrix. Missing request registers always give false matches.
    check(edit in ('none','cut','sham'),'edit')
    checks=[int(sum(w*((key>>i)&1) for i,w in enumerate(rule[:4]))>=rule[4])
            for key in range(16)]
    claim,offer=map(v.projections,weights)
    answers=[]
    for jobs,slots in words:
        left=[claim[j] for j in jobs]+[513]*(8-len(jobs))
        grid=[[0]*(1+len(slots)) for _ in range(9)]
        for i,h in enumerate(left,1):
            for j,u in enumerate(slots,1):
                base=grid[i-1][j-1]
                key=int(offer[u]>=h)+2*(grid[i][j-1]!=base)+8*(base==i-1)
                if edit!='cut' and grid[i-1][j]!=base:
                    key+=4
                grid[i][j]=base+checks[key]
        answers.append(grid[-1][-1])
    return answers


def compile_retained(m):
    a=m['v']
    if m['kind']=='induced':
        check(d.valid('Flexible',a),'weight bounds')
        raw=emit(m['rule'],a,m['edit']).dump().encode()
    else:
        check(d.valid(m['kind'],a),'baseline rule')
        raw=v.build(m['kind'],a).dump().encode()
    check(m['sha']==v.sha(raw) and m['bytes']==len(raw),'bytes')
    return raw


def check_control(models,graphs):
    if 'live' not in models:
        return Counter()
    check({'sham','cut','restore'}<=set(graphs),'controls')
    live=models['live']
    check(models['restore']==live and graphs['restore']==graphs['live'],'restoration')
    if live['kind']!='induced' or not live['rule'][2]:
        check(graphs['live']==graphs['sham']==graphs['cut'],'absent input')
        return Counter(no_edit=1)
    cut,sham=(json.loads(graphs[j]) for j in ('cut','sham'))
    check(live['edit']=='none' and cut['initial']==sham['initial'] and cut['out']==sham['out'],
          'common state')
    for name in ('cut','sham'):
        m=models[name]
        check(m['edit']==name and m['v']==live['v'] and m['rule']==live['rule'],'matched projection')
    ix=[i for i,z in enumerate(sham['nodes']) if z[0]=='affine']
    check(len(ix)==8,'one route per position')
    changed=0
    for i,(a,b) in enumerate(zip(cut['nodes'],sham['nodes'],strict=True)):
        if a==b:
            continue
        check(i in ix and a[0]==b[0]=='affine' and a[2:]==b[2:]==[1,0],'non-routing difference')
        node=sham['nodes']
        j=ix.index(i)
        check(node[a[1]]==['read',(2*j-1 if live['rule'][0] else j-1)] and
              node[b[1]][0]=='combine','predecessor')
        # Sham operand is precisely the pending output of that old cell.
        cell=node[a[1]][1]
        write=next(t for t in node if t[:2]==['write',cell])
        sel=node[write[2]]
        check(sel[0]=='select' and sel[2:]==[b[1],a[1]],'route to current prefix')
        changed+=1
    check(changed==7 and cut['nodes'][ix[0]]==['affine',0,1,0],'boundary')
    delta=len(graphs['sham'])-len(graphs['cut'])
    return Counter(intervened=1,genuine_routes=changed,**{'sham_minus_cut_bytes_'+str(delta):1})


def verify(tape,fit,grades,buyer,names):
    x,y=v.evidence(tape,buyer)
    g,k=tape['g'],tape['k']
    s=v.site(g,k)
    w=v.goals(g)
    truth=v.direct(k,s['v'],w)
    target=v.clean(s,truth)
    words=x+w
    cost=Counter()
    seen={}
    reports={a:[] for a in names}
    worst=0.
    edge=1.
    allowed=v.allowed(tape['cost'],30)
    v.allowed(grades['cost'],float('inf'))
    check(set(fit['caps'])=={'16','32'} and set(grades['caps'])==set(d.STAGES),'stages')
    for n in (16,32):
        row=fit['caps'][str(n)]
        models=row['models']
        check(row['sha']==v.sha([x[:n],y[:n]]) and set(models)==names,'prefix')
        eligible=allowed and v.allowed(row['cost'],15)
        cost.update(fits=1,expired=int(not eligible))
        raw={a:compile_retained(m) for a,m in models.items()}
        cost.update(check_control(models,raw))
        for name,m in models.items():
            specimen=raw[name]
            if specimen not in seen:
                seen[specimen]=v.execute(specimen,words)
                if m['kind']=='induced':
                    match=equations(m['rule'],m['v'],m['edit'],words)
                    if m['edit']!='cut' and tuple(m['rule']) in KNOWN:
                        other=v.direct(KNOWN[tuple(m['rule'])],m['v'],words)
                        check(match==other,'matching semantics')
                else:
                    match=v.direct(m['kind'],m['v'],words)
                check(match==seen[specimen][0],'terminal')
            values,sz=seen[specimen]
            check(m.get('ops',sz['nodes'])==sz['nodes'] and m.get('cells',sz['cells'])==sz['cells'],
                  'D01 size')
            cost.update(exports=1,bytes=sz['bytes'],operations=sz['nodes'])
            for stage,(cap,limit) in d.STAGES.items():
                if cap!=str(n):
                    continue
                r=grades['caps'][stage]
                check(set(r)==names,'graded arms')
                z=r[name]
                check(z['eligible'] is eligible and z['credit']==(z['hits'] if eligible else 0),'cap')
                if stage=='frozen':
                    check(z['sha']==grades['caps']['16'][name]['sha'],'frozen graph')
                err,margin=v.grade(z,m['sha'],values,y[:limit],target)
                worst=max(worst,err)
                edge=min(edge,margin)
                reports[name].append((z['credit'],z['absolute'],sum(u==a for u,a in zip(values[32:],truth))))
                cost.update(grades=1,goals=128,refit=limit)
    for stage,r in grades['caps'].items():
        if 'live' in r:
            check(r['live']==r['restore'] and r['live']==dict(r['sham'],sha=r['live']['sha']),'sham')
            cost['cut_changes_'+stage]+=int(r['cut']['counts']!=r['live']['counts'])
    cost.update(graphs=len(seen),terminals=160*len(seen))
    return reports,cost,worst,edge


def audit(folder,arm,buyer):
    units=[v.archive(folder,key,buyer) for key in ('tapes',arm,'grade-'+arm)]
    names=FIRST if arm=='writer' else set(units[1][0]['caps']['16']['models'])
    summary={k:{name:[] for name in names} for k in v.LAWS}
    clocks={z:[] for z in ('16','32','grading')}
    checks=Counter()
    worst=0.
    edge=1.
    for t,f,z in zip(*units,strict=True):
        r,m,e,g=verify(t,f,z,buyer,names)
        checks.update(m)
        worst=max(worst,e)
        edge=min(edge,g)
        for name,values in r.items():
            summary[t['k']][name].append(values)
        clocks['grading'].append(z['cost'])
        for cap in ('16','32'):
            clocks[cap].append(f['caps'][cap]['cost'])
    totals={k:{a:d.collect(q) for a,q in s.items()} for k,s in summary.items()}
    return dict(archives=[v.sha(q) for q in units],checks=checks,margin=edge,max_error=worst,
                resources={k:v.clocks(t) for k,t in clocks.items()},summary=totals)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    arm=sys.argv[2] if len(sys.argv)>2 else 'writer'
    buyers=sys.argv[3:] or ('blind','blocks','challenge')
    print(v.canonical({b:audit(folder,arm,b) for b in buyers}).decode())
