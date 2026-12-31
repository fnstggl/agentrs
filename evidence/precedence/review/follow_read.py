"""Check the public delayed and recipient releases, including fresh sign fits."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
if __package__:
    from .follow_core import m,check,predict,evidence,Judge,OPEN,PROBE
    from .follow_choices import choice,weights,check_layout,retain,menu
    from .precedence_read import rival
else:
    from follow_core import m,check,predict,evidence,Judge,OPEN,PROBE
    from follow_choices import choice,weights,check_layout,retain,menu
    from precedence.review.precedence_read import rival


def purchase(z,g,spec,h,x):
    n=len(x)
    y=evidence(spec,h,x,g).tolist()
    before=[m.sha([x[:i],y[:i],v]) for i,v in enumerate(x)]
    saved=dict(x=x,y=y,before=before,sha=m.sha([x,y]),moves=26*n,replies=24*n,orders=n)
    check(m.canonical(saved)==m.canonical({k:z[k] for k in saved}),'purchase')
    return y


def shape(g,narrow):
    early=[[i]*24 for i in range(16)]
    if narrow:
        early=OPEN+m.rng(g+680000).integers(2,size=(14,24)).tolist()
    actual=PROBE+m.rng(g+380000).integers(30,size=(14,24)).tolist()
    neutral=[[i%30]*24 for i in range(16,32)]
    return {k:early+extra for k,extra in dict(actual=actual,repeat=early,neutral=neutral,
                                             mutate=actual[:8]+neutral[8:]).items()}


def first(bits,start=0):
    where=np.argwhere(bits[start:])
    return [int(where[0,0])+start+1,int(where[0,1])+1] if len(where) else None


def delayed(t,q,prior,stats,narrow):
    g,k=t['g'],t['k']
    spec,h=m.draw(g,k)
    check(t['ok']==m.eligible(t['acquire']),'acquisition')
    tapes=t['tapes']
    orders=shape(g,narrow)
    check(set(tapes)==set(orders)|{'replay'},'branch set')
    for key,x in orders.items():
        purchase(tapes[key],g,spec,h,x)
    x,y=tapes['actual']['x'],tapes['actual']['y']
    check(t['sha']==m.sha([x,y])==q['sha'],'join')
    rx,ry=x[:16]*2,y[:16]*2
    check(tapes['replay']==dict(x=rx,y=ry,orders=16,moves=416,replies=384,sha=m.sha([rx,ry])),
          'repeat vs replay')
    if not narrow:
        check(tapes['repeat']['y']==tapes['neutral']['y'],'matched noise')
    stats.update(purchases=4,materialized_orders=128,materialized_moves=3328,
                 orders_sharing_prefixes=72,moves_sharing_prefixes=1872,
                 replay_new_orders=0,acquire_cpu=t['acquire']['cpu'])
    arms=t['arms']
    roster=dict(frozen=('actual',16,None),held=('actual',24,'frozen'),
                open=('actual',32,'held'),fresh=('actual',32,None),
                rival=('actual',32,None),mutate=('mutate',32,'held'))
    for tag in ('repeat','neutral','replay'):
        roster[tag+'24']=(tag,24,'frozen')
        roster[tag]=(tag,32,tag+'24')
    check(set(roster)==set(q['arms'])==set(q['local'])==set(arms),'late arms')
    judge=Judge(g,spec,h,stats)
    scores={}
    for key,(branch,n,parent) in roster.items():
        z=arms[key]
        check((z['branch'],z['n'],z['previous'])==(branch,n,parent),'branch source')
        a,b=tapes[branch]['x'][:n],tapes[branch]['y'][:n]
        check(z['prefix']==m.sha([a,b]),'branch evidence')
        if key=='rival':
            rival(z,a,b,stats)
            check(z['cost']==z['build'],'rival cost')
        else:
            prev=arms[parent] if parent else None
            if prev:
                baseline=tapes[prev['branch']]
                L=prev['n']
                check(a[:L]==baseline['x'][:L] and b[:L]==baseline['y'][:L],'inherited history')
            cached=retain(prev['work'],1) if prev else {}
            choice(z,a,b,prior,stats,cached)
            check(z['cost']==m.combine(prev['cost'] if prev else t['load'],z['build']),
                  'cumulative release')
        stats.update(release_cpu=z['build']['cpu'],builds=1)
        deadlines=('16','32') if key=='frozen' else ('32',)
        check(set(q['arms'][key])==set(deadlines),'late deadlines')
        for d in deadlines:
            r=q['arms'][key][d]
            scores[key if d=='32' else 'initial']=judge.grade(z,x[:int(d)],y[:int(d)],r,t['ok'])
        scores[key+'_own']=judge.grade(z,a,b,q['local'][key],t['ok'])
        stats.update(local_sign_changes=int(q['local'][key]['head']!=q['arms'][key]['32']['head']))
    clean=predict(spec,x)^h
    base=judge.release(arms['frozen'],x)[0]^q['arms']['frozen']['16']['head']
    fields=dict(firstConflict=first(clean^h),firstError=first(base!=clean),
                firstLateError=first(base!=clean,16))
    check(all(q[field]==v for field,v in fields.items()),'first deviations')
    if k in m.LAWS[3:]:
        item=fields['firstError']
        stats.update(structural_cases=1,delayed=int(bool(item and item[0]>16)),
                     early=int(bool(item and item[0]<=16)),no_error=int(item is None),
                     unchanged_final8=int(arms['open']['sha']==arms['mutate']['sha']),
                     changed_structure=int(arms['open']['sha']!=arms['frozen']['sha']))
    if narrow:
        repaired={}
        if fields['firstError']:
            i,j=fields['firstError']
            for key in ('open','held','fresh','rival','frozen','neutral','repeat','replay','mutate'):
                pred=judge.release(arms[key],x)[0][i-1,j-1]^q['arms'][key]['32']['head']
                repaired[key]=bool(pred==clean[i-1,j-1])
        check(q['repair']==repaired,'repair')
        fields['repaired']=sorted(k for k,v in repaired.items() if v)
    return scores,fields


def fragments(spec):
    if len(spec)==2:
        return 0
    check(spec[0] in (6,7) and 0<=spec[2]<64,'fragment')
    return 1+64*(spec[0]-6)+spec[2]


def recipient(t,q,prior,stats,donors):
    g,k=t['g'],t['k']
    spec=m.draw(g,k)[0]
    h=m.draw(g-100,k)[1]^1
    x=OPEN+PROBE+m.rng(g+740000).integers(30,size=(4,24)).tolist()
    y=purchase(t,g,spec,h,x)
    check(t['sha']==q['sha'] and m.eligible(t['cost'])==t['ok'],'recipient')
    check_layout(t,x,y,prior,stats)
    stats.update(purchases=1,recipient_orders=8,recipient_moves=208,acquire_cpu=t['cost']['cpu'])
    def send(whose,key):
        old=donors[g-100,whose]
        d=t[key]
        check((d['g'],d['k'],d['sha'],d['cost'],d['moves'])==
              (g-100,whose,old['sha'],old['cost'],416),'donor')
        m.eligible(d['encode'])
        stats.update(encoded_cpu=d['encode']['cpu'])
        return fragments(old['spec'])
    intact=send(k,'donor')
    wrong=(intact+64 if intact<=64 else intact-64) if intact else 0
    misleading=send('Promote' if k=='Protect' else 'Protect','misleading')
    packets=dict(none=None,deleted=0,intact=intact,wrong=wrong,
                 restore=intact,mislead=misleading)
    arms=t['arms']
    check(set(arms)==set(packets)==set(q['arms']),'receipt arms')
    judge=Judge(g,spec,h,stats)
    scores={}
    for key,b in packets.items():
        z=arms[key]
        packet=bytes([] if b is None else [b])
        check(z['packet']==packet.hex() and z['size']==len(packet),'wire')
        check(z['prefix']==t['sha'] and set(q['arms'][key])=={'8'},'recipient prefix')
        layout=t['layout']
        cardinality=None
        if b and layout[0]>=2:
            cardinality=((b-1)%64).bit_count()
            layout=[2+(b-1)//64,layout[1]]
        expected=menu(layout,z['menu'],x,y,prior,stats,cardinality)
        check(expected==z['spec'],'recipient assignment')
        check(z['cost']==m.combine(t['prior'],t['fit'],z['bind'],z['emit']),'recipient cost')
        scores[key]=judge.grade(z,x,y,q['arms'][key]['8'],t['ok'])
        stats.update(bind_cpu=z['bind']['cpu'],emit_cpu=z['emit']['cpu'])
    for a,b in (('restore','intact'),('none','deleted')):
        check(arms[a]['raw']==arms[b]['raw'] and scores[a]==scores[b],'identity')
    check(arms['intact']['charge']==arms['wrong']['charge'],'matched charge')
    if t['layout'][0]<2:
        check(len({v['raw'] for v in arms.values()})==1,'recognized lag')
    else:
        stats.update(structural_recipients=1,intact_rebinding=int(bool(intact)),
                     intact_unchanged=int(arms['intact']['sha']==arms['none']['sha']),
                     wrong_unchanged=int(arms['intact']['sha']==arms['wrong']['sha']),
                     mislead_unchanged=int(arms['mislead']['sha']==arms['none']['sha']))
    return scores,dict(donor=intact,wrong=wrong,other=misleading,local=t['layout'][0])


def summarize(rows,basic):
    check(len(rows)==8 and all(set(a)==set(rows[0]) for a in rows),'pairing')
    r={}
    for method in sorted(rows[0]):
        s=np.array([z[method] for z in rows])
        delta=s-np.array([z[basic] for z in rows])
        r[method]=[int(s.sum()),int((20*s>=19*9216).sum()),int((delta>0).sum()),
                   int((delta<0).sum()),int(delta.sum()),int(delta.min())]
    return r


def sources(root):
    locked={}
    for row in m.read(root,'gates-plain'):
        z=row['arms']['gate']
        check(z['source']=='gate' and m.sha(z['raw'].encode())==z['sha'],'donor graph')
        locked[row['g'],row['k']]={k:z[k] for k in ('spec','sha','cost','prefix')}
    for t in m.read(root,'buy-plain'):
        check(locked[t['g'],t['k']]['prefix']==m.sha([t['x'][:16],t['y'][:16]]),'donor lock')
    return locked


def run(root,name,checkpoint):
    start=dict(late=773600,narrow=773700,receive=773500)[name]
    data=m.read(root,name,start)
    grades=m.read(root,'grade-'+name,start)
    send=name=='receive'
    donors=sources(root) if send else {}
    stats=Counter()
    results=defaultdict(list)
    details=defaultdict(list)
    for t,q in zip(data,grades,strict=True):
        g,k=t['g'],t['k']
        try:
            par=weights(root,g-start,checkpoint)
            fn=recipient if send else delayed
            row,d=fn(t,q,par,stats,donors if send else name=='narrow')
        except Exception as error:
            raise ValueError((name,g,k)) from error
        results[k].append(row)
        if k in m.LAWS[-2:]:
            details[k].append(d)
    base='none' if send else 'frozen'
    return dict(stage=name,stats=stats,checkpoints=bool(checkpoint),baseline=base,
                fields='hits met wins losses delta worst'.split(),structural=details,
                laws={k:summarize(v,base) for k,v in results.items()})


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('precedence'))
    p.add_argument('--logs-only',action='store_true')
    p.add_argument('--cache',type=Path,default=Path('work/.cache/precedence'))
    return p


if __name__=='__main__':
    parser=arguments()
    parser.add_argument('stage',choices=['receive','late','narrow'])
    args=parser.parse_args()
    report=run(args.root,args.stage,None if args.logs_only else args.cache)
    print(m.canonical(report).decode())
