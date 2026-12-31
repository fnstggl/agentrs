"""Revision two. Replay six complete sets of four assignment programs."""
from collections import Counter
from pathlib import Path
from math import isfinite
from functools import lru_cache
import sys
import json
if __package__:
    from . import check_directions as h
else:
    import check_directions as h

w=h.w
v=h.v
d=w.d
check=v.check
FAMILIES={'live':('trained',10000),'analytic':('analytic',10000),'extended':('analytic',10000),
          'early':('trained',100),'middle':('trained',1000),'scramble':('rotate',10000)}
SOURCES=('blind','blocks','challenge')


def variants(name):
    prefix='' if name=='live' else name+'_'
    return {'live':name,**{t:prefix+t for t in ('cut','sham','restore')}}


NAMES=set().union(*(set(variants(name).values()) for name in FAMILIES))


@lru_cache(None)
def checkpoints(folder):
    terms=json.loads((folder/'discovery.json').read_bytes())['results']['10000']['trained']['rules']
    labels={}
    for name,(arm,n) in FAMILIES.items():
        tag='trained' if arm=='analytic' else arm
        report=json.loads((folder/f'ep-{tag}-{n}.json').read_bytes())
        check(report['n']==n and report['arm']==tag and len(report['epochs'])==6 and
              report['final']==report['epochs'][-1]['steps'][-1],'readout checkpoints')
        labels[name]=report['init' if arm=='analytic' else 'final']
    return terms,labels


def retained(record,selected,equation,control,labels):
    m=record['models']
    b=record['bill']
    check(set(m)==NAMES and set(b['paths'])==set(FAMILIES),'copied arms')
    check(b['total_steps']==78 and b['proposals']==24,'work')
    bodies={}
    effects=Counter()
    for name,(arm,_) in FAMILIES.items():
        info=b['paths'][name]
        check(info['params']==labels[name] and info['adjust'] is (arm!='analytic') and
              info['steps']==(48 if name=='extended' else 6),'checkpoint modes')
        for tag in ('cov','trajectory','retained'):
            field=info[tag]
            check(len(field)==64 and all(q in '0123456789abcdef' for q in field),'path digest')
        mu=info['mean']
        check(len(mu)==16 and all(isfinite(t) for t in mu),'moment')
        pole=max(max(map(abs,mu)),1e-8)
        ints=[round(t*60/pole) for t in mu]
        rule=[ints[:8],ints[8:]]
        if control is None:
            expected=dict(kind='induced',v=rule,rule=equation[selected],edit='none')
        else:
            k,a,_=b['static'][control]
            expected=dict(kind=k,v=a)
        arms={z:m[key] for z,key in variants(name).items()}
        for role,item in arms.items():
            e=expected.copy()
            if 'edit' in e and role in ('cut','sham'):
                e['edit']=role
            check(all(item.get(k)==val for k,val in e.items()),'retained choice')
            check(set(item)==set(e)|{'ops','cells','bytes','sha'},'program fields')
        graphs={}
        for role,item in arms.items():
            sig=v.canonical(item)
            if sig not in bodies:
                bodies[sig]=w.compile_retained(item)
            graphs[role]=bodies[sig]
        effects.update(w.check_control(arms,graphs))
    return effects


def controls(record,x,y,pair,labels):
    b=record['bill']
    e=b['evidence']
    chosen,_,_,gap,diff=h.evidence(x,y,pair,dict(e,rules=pair,sha=e['trace']))
    check(chosen==e['selected'],'local equation')
    tau=1.5 if len(y)==16 else 2.5
    guard=next((key for key in ('base','static') if b['static'][key][2]<=tau),None)
    h.baseline(x,y,dict(b,guard=guard))
    c=retained(record,chosen,pair,guard,labels)
    c.update(steps=78,entries=e['entries'],fallback=e['generic'],paths=6)
    c['selected_'+str(guard)]+=1
    return c,gap,diff


def grades(record):
    tally=Counter()
    for label,data in record['caps'].items():
        for name in FAMILIES:
            q={a:data[k] for a,k in variants(name).items()}
            check(q['restore']==q['live'] and dict(q['sham'],sha=q['live']['sha'])==q['live'],
                  'secondary intervention')
            if q['cut']['counts']!=q['live']['counts']:
                tally['changed_'+label]+=1
    return tally


def audit(folder,buyer):
    rows=[v.archive(folder,key,buyer) for key in ('tapes','sites','grade-sites')]
    pair,labels=checkpoints(folder)
    work=Counter()
    error=[0.,0.,0.]
    edge=1.
    totals={k:{a:[] for a in NAMES} for k in v.LAWS}
    clocks={z:[] for z in ('16','32','grading','acquisition')}
    bills={n:Counter() for n in ('16','32')}
    for t,f,g in zip(*rows,strict=True):
        x,y=v.evidence(t,buyer)
        for n in (16,32):
            a=f['caps'][str(n)]
            check(a['sha']==v.sha([x[:n],y[:n]]),'price prefix')
            q,m,l=controls(a,x[:n],y[:n],pair,labels)
            error[0]=max(error[0],m)
            error[1]=max(error[1],l)
            work.update(q)
            clocks[str(n)].append(a['cost'])
            bills[str(n)].update(t['purchases'][str(n)])
            if t['k'] in v.LAWS[3:]:
                live=a['models']['live']
                correct=w.KNOWN.get(tuple(live.get('rule',())))==t['k']
                work['timing_matches']+=int(correct)
        work.update(grades(g))
        clocks['grading'].append(g['cost'])
        clocks['acquisition'].append(t['cost'])
        r,c,diff,margin=w.verify(t,f,g,buyer,NAMES)
        for key in ('intervened','no_edit','genuine_routes'):
            c.pop(key,None)
        work.update({j:k for j,k in c.items() if not j.startswith(('sham_minus_cut_','cut_changes_'))})
        error[2]=max(error[2],diff)
        edge=min(edge,margin)
        for name,values in r.items():
            totals[t['k']][name].append(values)
    summary={k:{a:d.collect(q) for a,q in s.items()} for k,s in totals.items()}
    return dict(archives=[v.sha(q) for q in rows],checks=work,prices=bills,margin=edge,
                errors=error,resources={k:v.clocks(t) for k,t in clocks.items()},summary=summary)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    print(v.canonical({b:audit(folder,b) for b in sys.argv[2:] or SOURCES}).decode())
