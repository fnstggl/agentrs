"""Audit application of retained learned and control graphs, including matched edits."""
from collections import Counter
from itertools import product
from math import fsum, log, sqrt
from pathlib import Path
import sys
if __package__:
    from . import joint_edits as edits, joint_lineage as lineage
else:
    import joint_edits as edits, joint_lineage as lineage
s,h,grades,require=edits.s,edits.h,edits.grades,edits.require
PRIOR=('start','map','project','challenge','oracle')
ARMS=('live','cut','sham','restore','uniform','early','shuffled','untrained_proposal',
      'untrained_ranking','full','random','random_binding','direct','pooled')
EDITS={'cut','sham','restore'}
TAGS=grades.STAGES


def measure(tape,learned,grade,goal,arms):
    x,y=h.check_tape(tape)
    g,k=tape['g'],tape['k']
    site=s.site(g,k)
    w=goal['x']
    truth=site.prices(w)
    clean=site.clean(w)
    require(goal['truth']==truth and grade['goals']==goal['digest']==s.sha(w),'grade target')
    require(abs(grade['sentinel']-(1-sum((20-2*i)**2 for i in truth)/102400))<1e-12,'sentinel')
    require(learned['sha']==grade['sha']==tape['sha'],'paid source')
    require(set(learned['arms'])==set(grade['arms'])==set(arms),'arm coverage')
    out={}
    sizes=Counter()
    for method in arms:
        locks=learned['arms'][method]
        saved=grade['arms'][method]
        require(set(locks)=={'16','32'} and set(saved)==set(TAGS),'stages')
        edit=method if method in EDITS else 'intact'
        values=[]
        for stage in ('16','32'):
            n=int(stage)
            model=locks[stage]
            raw=model['raw']
            base=learned['arms']['live'][stage] if method in EDITS else model
            require(model['shift'] is base['shift'] and model['masks']==base['masks'],'metadata')
            require(model['hash']==s.sha(raw.encode()) and model['within'] is lineage.bound(model,method,base,n,x,y)
                    and model['prefix']==s.sha([x[:n],y[:n]]),'fit prefix')
            valid=bool(model['within'] and tape['within'])
            z,c,readouts=edits.measurement(raw,base,edit,x,y,w,truth,clean,saved,valid,stage)
            require(all(c[key]==model[key] for key in ('nodes','cells','bytes')),'graph bill')
            if method not in EDITS:
                require(max(abs(a-b) for a,b in zip(model['info']['winning_head'],
                        readouts[0]['coeff'],strict=True))<1e-12,'training head readback')
            sizes|=Counter(c)
            exact=bool(site.shift)==model['shift'] and list(site.masks)==edits.effective(edit,model['masks'])
            for point in readouts:
                point.update(model=int(exact),slots=c['entries'])
            values.extend(readouts)
        require(values[0]['raw']==values[1]['raw'],'locked bytes')
        out[method]=values
    for tag in TAGS:
        a=grade['arms']['live'][tag]
        for control in ('restore','sham'):
            b=grade['arms'][control][tag]
            require(all(a[key]==b[key] for key in ('z','fit_z','head')),'faithful intervention')
            if a['within']==b['within']:
                require((a['q'],a['long'])==(b['q'],b['long']),'matched behavior')
    return out,sizes


def compact(rows):
    require(len(rows)==8,'cluster count')
    def group(f):
        return [f([r[t] for r in rows]) for t in range(3)]
    return dict(q=group(lambda a:fsum(x['q'] for x in a)/8),
                long=group(lambda a:fsum(x['long'] for x in a)/8),
                above=group(lambda a:sum(x['q']>=.97 for x in a)),
                same_bits=group(lambda a:sum(x['structure'] for x in a)),
                exact_mask=group(lambda a:sum(x['model'] for x in a)),
                invalid=group(lambda a:sum(not x['eligible'] for x in a)))


def paired(first,second):
    values=[x-y for x,y in zip(first,second,strict=True)]
    return [fsum(values)/8,sum(v>0 for v in values),sum(v==0 for v in values),sum(v<0 for v in values)]


def changed(grade,k):
    data=[]
    for t in TAGS:
        bill=Counter()
        for g in s.GROUPS:
            dom=grade[g,k]['arms']
            live,cut=dom['live'][t],dom['cut'][t]
            for metric in ('fit_z','z','head'):
                bill[metric]+=int(live[metric]!=cut[metric])
            for metric in ('fit_z','z'):
                bill[metric+'_bits']+=sum(a!=b for a,b in zip(live[metric],cut[metric],strict=True))
            bill['harm']+=int(cut['q']<live['q'])
            bill['benefit']+=int(cut['q']>live['q'])
            bill['equal']+=int(cut['q']==live['q'])
        data.append(dict(bill))
    return data


def contrasts(points,buyer,law,prior,methods,rad):
    # Use ordered comparisons, then retain whole-family commitments
    # and the contrasts involving the intact arm in readable form.
    values={}
    for m,t in product(methods,TAGS):
        values[m,t]=[row[TAGS.index(t)]['q'] for row in points[m]] if m in points else [
                prior[g,law]['arms'][m][t]['q'] for g in s.GROUPS]
    scored=[]
    entire=0
    for (a,i),(b,j) in product(values,repeat=2):
        if (i=='16')!=(j=='16') or (a,i)==(b,j):
            continue
        d,w,e,l=paired(values[a,i],values[b,j])
        lo,hi=max(-1.,d-rad),min(1.,d+rad)
        entire+=int(lo==-1. and hi==1.)
        scored.append([buyer,law,a,i,b,j,d,w,e,l,lo,hi])
    view={m:[paired(values['live',t],values[m,t]) for t in TAGS] for m in methods if m!='live'}
    return dict(contrasts=len(scored),unrestricted=entire,all=s.sha(scored),groups=s.sha(
            [[m,t,values[m,t]] for m,t in values]),live=view)


def inspect(folder,buyer,rad,arms=ARMS,fitstage='learned'):
    tape=h.read(folder,'tapes',buyer)
    goal=h.read(folder,'goals')
    prior=h.read(folder,'grade',buyer)
    learned,application=[h.read(folder,m,buyer) for m in (fitstage,'grade-'+fitstage)]
    prior_digest=s.sha(list(prior.values()))
    meters=Counter()
    results={k:{arm:[] for arm in arms} for k in s.LAWS}
    largest=Counter()
    for i in h.KEYS:
        # Use the same rational score for both sides. Comparing a stored
        # binary64 value directly to this reader's rounded fraction could
        # spuriously break a tie between byte-identical programs.
        for method in PRIOR:
            for stage in TAGS:
                point=prior[i]['arms'][method][stage]
                n=16 if stage=='16' else 32
                y=tape[i]['data']['y'][:n]
                head=s.head(point['fit_z'],y)
                q=float(s.quality(head,point['z'],goal[i]['truth'])[0]) if point['within'] else 0.
                require(abs(q-point['q'])<1e-12,'pilot score')
                point['q']=q
        require(prior[i]['sha']==tape[i]['sha'] and prior[i]['goals']==goal[i]['digest']
                and set(prior[i]['arms'])==set(PRIOR),'pilot comparators')
        rows,usage=measure(tape[i],learned[i],application[i],goal[i],arms)
        meters|=usage
        for key,vals in rows.items():
            results[i[1]][key].append(vals)
            for v in vals:
                largest['head']=max(v['error'],largest['head'])
                largest['score']=max(v['delta'],largest['score'])
    out={}
    for k,points in results.items():
        out[k]=dict(methods={m:compact(points[m]) for m in arms},edits=changed(application,k),
                **contrasts(points,buyer,k,prior,(*arms,*PRIOR),rad))
    return dict(laws=out,max_error=largest,max_graph=meters,
         commitments=dict({key:s.sha(list(rows.values())) for key,rows in
            [('learning',learned),('application',application),('tape',tape),('goals',goal)]},prior=prior_digest),
         fit_costs={m:h.timing(l['cost'] for r in learned.values() for l in r['arms'][m].values())
                    for m in arms},
         application=h.timing(v['cost'] for r in application.values() for m in arms
                              for v in r['arms'][m].values()))


def audit(folder,buyers,arms=ARMS,fitstage='learned'):
    methods=len(arms)+len(PRIOR)
    pairs=methods*(methods-1)+2*methods*(2*methods-1)
    count=pairs*len(s.LAWS)*len(s.BUYERS)
    radius=sqrt(2*log(2*count/.05)/len(s.GROUPS))
    profiles={b:inspect(folder,b,radius,arms,fitstage) for b in buyers}
    observed=sum(x['contrasts'] for profile in profiles.values() for x in profile['laws'].values())
    vacuous=sum(x['unrestricted'] for profile in profiles.values() for x in profile['laws'].values())
    require(observed==pairs*len(s.LAWS)*len(profiles),'pair coverage')
    calls=len(h.KEYS)*len(profiles)*len(arms)
    return dict(methods=methods,applications=3*calls,exports=2*calls,goals=3*256*calls,
                family=count,ordered=observed,unrestricted=vacuous,radius=radius,buyers=profiles)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical(audit(folder,sys.argv[2:] or s.BUYERS)).decode())
