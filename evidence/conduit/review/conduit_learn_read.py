"""Read released interaction programs. No search, learning or simulator imports."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from conduit.review import conduit_math as c,conduit_pilot_read as pilot
if __package__:
    from . import conduit_treatment as tr,conduit_forecast as fc
else:
    import conduit_treatment as tr,conduit_forecast as fc

check=c.check
BUYERS=('uniform','design')
NAMES=('initial','frozen','fresh')
ARM={'live','identity','restore','cut','sham','prior0','prior100','prior10000',
     'shift','repeat','random','empirical','ridge','pool','recent'}
RESTART={'live','pool','recent','empirical','ridge'}


def prefix(t,n):
    return c.sha([t['x'][:n],t['y'][:n]])


def grade(t,n,arm,row,paid,goal,truth,stats):
    disagree=int(np.count_nonzero(paid[:n]!=t['y'][:n]))
    sign=int(disagree>4*n)
    forecast=goal^sign
    good=(forecast==truth)
    hits=int(good.sum())
    floor,best=c.floors(goal,truth)
    cost=c.total(arm['cost'],row['fee'])
    c.eligible(row['execution'])
    ok=bool(c.eligible(cost) and t['ok'])
    check(floor<=best<=4096-hits,'collision bound')
    expected=dict(artifact=arm['sha'],prefix=prefix(t,n),head=sign,ok=ok,
                  fee=row['fee'],execution=row['execution'],hits=hits,floor=floor,
                  first=int(good[:128].sum()),tail=int(good[:,8:].sum()),
                  q=hits/4096 if ok else 0.,mask=np.packbits(good.ravel()).tobytes().hex(),
                  feature=c.sha(goal.tobytes()),prediction=c.sha(forecast.tobytes()))
    check(c.dump(expected)==c.dump(row),'grade mismatch')
    stats['grades']+=1
    stats['tied']+=int(disagree==4*n)
    stats['missed_cap']+=int(not ok)
    stats['max_cpu']=max(stats['max_cpu'],cost['cpu'])
    stats['max_kib']=max(stats['max_kib'],cost['kib'])
    return [hits if ok else 0,expected['first'],hits-expected['first'],expected['tail'],floor,best,
            int(20*hits>=19*4096 and ok)]


def read_arms(t,z,v,stats):
    pilot.tape(t)
    check(t['sha']==z['sha']==v['sha'] and not v['extras'],'tape')
    check(set(z['arms'])==set(v['arms']),'coverage')
    c.eligible(v['cost'])
    stats['tapes']+=1
    stats['acquisition_missed']+=int(not t['ok'])
    goals=c.goals(t['g'])
    actual=c.actual(t['g'],t['k'],goals)
    check(v['goal']==c.sha(goals.astype('<i4').tobytes()) and
          v['gold']==c.sha(actual.tobytes()),'out-of-sample data')
    main={label for label in z['arms'] if not label.endswith('-cold')}
    check(main==ARM and set(z['arms'])==ARM|{q+'-cold' for q in RESTART},'fresh roster')
    stored={}
    limits={}
    data={}
    for name,artifact in z['arms'].items():
        try:
            short=name.removesuffix('-cold')
            cold=short!=name
            cap=32 if cold else 16
            stamp=prefix(t,cap)
            check(artifact['prefix']==stamp,'prefix')
            c.eligible(artifact['cost'])
            vm=pilot.validate(artifact)
            check(tr.canonical(artifact["spec"])==artifact["raw"],"independent encoding")
            stats['programs']+=1
            for field in ('nodes','cells','charge','bytes'):
                stats['max_'+field]=max(stats['max_'+field],artifact[field])
            spec=artifact['spec']
            key=artifact['sha'],c.sha(spec)
            if key not in stored:
                stored[key]=tr.replay(artifact,t['x'],goals,stats)
            paid,forecast=stored[key]
            limits[name]=forecast
            marks=v['arms'][name]
            check(set(marks)==({'32'} if cold else {'16','32'}),'head deadlines')
            for age,row in marks.items():
                phase='fresh' if cold else ('initial' if age=='16' else 'frozen')
                data[short,phase]=grade(t,int(age),artifact,row,paid,forecast,actual,stats)
        except Exception as exc:
            raise ValueError(name) from exc
    return data,limits


def events(t,arms,prior,stats):
    x,y=t['x'],t['y']
    rows=arms['live-cold']['events']
    check(len(rows)==30 and arms['identity']['events']==arms['live']['events']==rows[:14],
          'forecast horizon')
    loss=[]
    for j,z in enumerate(rows,2):
        expected=fc.event(x[:j],y[:j],x[j],prior)
        # Supply answer only after the prefix and prediction are fixed.
        q=np.asarray(expected['forecast'])
        expected['reply']=y[j]
        brier=float(np.square(q-y[j]).mean())
        expected['brier']=brier
        check(c.dump(z)==c.dump(expected),('pre-reply',j))
        loss.append(brier)
        stats['online_unique']+=1
        stats['online_single']+=int(expected['selected'][0]==0)
    return loss


def timing(t,arms,weights,charges,stats):
    for label,a in arms.items():
        alias=label.removesuffix('-cold')
        n=32 if label!=alias else 16
        key=alias if alias in weights else 'live'
        w=weights[key]
        if alias in ('empirical','ridge'):
            w=None
        prior=fc.digest(*w) if w is not None else None
        check(a['prior']==prior,'prior')
        if w is None:
            check(a['load'] is None and a['cost']==a['build'],'baseline cost')
        else:
            check(a['cost']==c.total(a['build'],a['load']),'charge')
            k=(t['g'],key if key.startswith('prior') else 'primary')
            check(a['load']==charges.setdefault(k,a['load']),'bundle charge')
        if alias not in ('live','identity'):
            check(not a['events'],'extra forecast')
        stats['online_in_logs']+=len(a['events'])
        operation=alias if alias in ('cut','sham') else 'intact'
        expected=fc.produce(t['x'][:n],t['y'][:n],w,alias,operation)
        check(c.dump(expected)==c.dump((a['spec'],a['work'])),('offers',label))
        if a['spec'][0]==0:
            stats['single']+=1
        else:
            stats['signed']+=1
            stats['reset_suppression']+=int(a['spec'][1][0])
            stats['scored_pairs']+=a['work']['pairs']


def surgery(arms,judgment,limits,stats):
    primary=arms['live']
    for name in ('identity','sham','restore','cut'):
        other=arms[name]
        check(all(primary[k]==other[k] for k in ('cells','nodes','charge','work','prior','prefix')),
              'matched intervention')
        if name in ('identity','restore') or primary['spec'][0]==0:
            check(other['raw']==primary['raw'],'restore')
        if name!='cut':
            check(np.array_equal(limits[name],limits['live']),'restored outputs')
            for n in ('16','32'):
                a,b=[judgment['arms'][tag][n] for tag in ('live',name)]
                check(all(a[k]==b[k] for k in ('feature','prediction','head','mask','q')),
                      'restored grades')
    record=tr.attest(primary,arms['cut'],stats)
    if primary['spec'][0]==5:
        record['changed_goals']=int(np.count_nonzero(limits['live']!=limits['cut']))
        record['edit_cases']=1
        for name in ('live','random'):
            pairs=arms[name]['spec'][1][3]
            record[name+'_across']=sum(int(i<30<=j) for i,j,_ in pairs)
        record['changed_timing_profile']=int(record['live_across']!=record['random_across'])
        record['sham_distinct']=int(arms['sham']['raw']!=primary['raw'])
    for n in ('16','32'):
        a,b=[judgment['arms'][key][n] for key in ('live','cut')]
        record['head_change_'+n]=int(a['head']!=b['head'])
        record['changed_predictions_'+n]=int((int(a['mask'],16)^int(b['mask'],16)).bit_count())
    return record


def run(root,store,buyers):
    all_bundles=fc.load(root,store)
    scores={}
    contrasts={}
    stats=Counter()
    for buyer in buyers:
        entries=defaultdict(list)
        manip=defaultdict(Counter)
        online=defaultdict(list)
        charges={}
        inputs=[c.read(root,label+'-'+buyer) for label in ('buy','learn','grade-learn')]
        for t,z,v in zip(*inputs,strict=True):
            g,k=t['g'],t['k']
            bundle=all_bundles[g]
            try:
                timing(t,z['arms'],bundle,charges,stats)
                online[k].append(events(t,z['arms'],bundle['live'],stats))
                data,limits=read_arms(t,z,v,stats)
                entries[k].append(data)
                manip[k].update(surgery(z['arms'],v,limits,stats))
            except Exception as exc:
                raise ValueError((buyer,g,k)) from exc
        scores[buyer]={k:pilot.grouped(q) for k,q in entries.items()}
        for law,cases in entries.items():
            joined=buyer+'/'+law
            detail=contrasts[joined]=dict(tests=manip[law])
            losses=np.array(online[law])
            detail['brier']=[float(x.mean()) for x in (losses[:,:14],losses[:,14:])]
            for stamp in ('initial','frozen'):
                change=[r['live',stamp][0]-r['cut',stamp][0] for r in cases]
                detail[stamp]=change
        del inputs
    return dict(coverage=stats,effects=contrasts,by_buyer=scores,
                totals=['hits','uniform','persistent','tail','feature_loss','best_flip_loss','served'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--store',type=Path)
    p.add_argument('--buyers',nargs='+',default=BUYERS)
    args=p.parse_args()
    path=args.store or args.root.parent/'work/.cache/conduit/practice'
    print(c.dump(run(args.root,path,args.buyers)).decode())
