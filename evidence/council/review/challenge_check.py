"""Arbitration extension audit of charges, raw programs, refits and awards."""
from collections import Counter
from pathlib import Path
from math import fsum,log,prod
import argparse
from council.review import pilot_check as readback,pilot_orders as orders,pilot_source as s
check=s.check
NAMES=('challenge','challenge-cold')
FIELDS=('slot_steps','double_steps','slots','distinct','flips','policies','endpoints',
        'predictive_frames','search_frames','final_frames','starts','sweeps','coordinates',
        'moves','slot_losses','switches','starts_scored','finalists','trajectories',
        'cells','head_evaluations','coarse','precise','anchor_frames')


def validate_meter(w,base,n):
    q=base['work']
    s.same(w['anchor'],[base['appeal'],base['ranks']],'anchor mapping')
    for field in ('initial','levels','proposals','accepted','draws','local','coarse','precise'):
        s.same(w[field],q[field],'unchanged anchor '+field)
    s.same(w['moves_by_type'],q['moves'],'anchor move counts')
    totals={k:w[k] for k in FIELDS}
    check(all(type(v) is int and v>=0 for v in totals.values()),'nonnegative integer meter')
    check(w['queries']==q['queries']==n and sum(w['draws'])==384,'query count')
    check(w['anchor_frames']==q['goal_frames']==24*(320*(384+w['precise'])+64*w['coarse']),
          'baseline proxy')
    # Original draws are stratified through contiguous family blocks.
    check(all(len(w[k])==4 and all(type(v) is int and v>=0 for v in w[k])
              for k in ('draws','scores')),'per-family meters')
    free=384-w['draws'][0]
    single=w['draws'][1]
    triple=free-single
    joint=2*sum(i%4==0 for i in range(384-triple,384))
    check(w['slot_steps']==48*free and w['double_steps']==joint and
          w['slots']==24*48*free+(576-24)*joint,'resampling work')
    check(w['policies']==2*triple and w['flips']<=w['policies'],'mode work')
    check(24*48*single+48*triple<=w['distinct']<=w['slots'],'distinct slot rows')
    check(w['endpoints']==768 and w['predictive_frames']==768*2304*24,'target frames')
    check(2<=w['starts']<=4 and w['starts_scored']==69 and
          w['starts']<=w['sweeps']<=2*w['starts'],'starts and sweeps')
    check(w['coordinates']==72*w['sweeps'] and w['sweeps']-w['starts']<=w['moves']<=w['coordinates']
          and w['switches']<=23*w['coordinates'] and
          w['slot_losses']==w['switches']+w['coordinates'],'coordinate work')
    full=768*24*(69+w['coordinates'])
    check(w['search_frames']%24==0 and full<=w['search_frames']<=full+768*24*w['switches'],
          'selective replay')
    check(w['finalists']==1+w['starts']+w['sweeps'] and
          w['final_frames']==2304*24*w['finalists'],'finalist work')
    check(0<=w['winner']<w['finalists'] and 0<=w['loss']<=w['anchor_loss']<=1 and
          (w['winner']==0)==(w['anchor_loss']-w['loss']<=1.e-12),'winner ordering')
    # The baseline report and challenger each include one extra terminal
    # head read, for their own selected programs. They cancel on subtraction.
    add=w['distinct']+2*w['policies']+768+69+w['slot_losses']+w['finalists']
    check(sum(w['scores'])==sum(q['scores'])+add and
          w['trajectories']==n*sum(w['scores']),'counted score calls')
    # Seed ratings include the anchor, canceling the earlier terminal read.
    # The single family's conditional rows are all distinct. Search sweeps
    # and moved starts have been lifted to triples.
    delta=[a-b for a,b in zip(w['scores'],q['scores'],strict=True)]
    early=sum(i<w['draws'][0] for i in range(6,384,12))
    middle=sum(w['draws'][0]<=i<w['draws'][0]+single for i in range(6,384,12))
    floor=(2*w['draws'][0]+1+early,(2+24*48)*single+1+middle)
    check(all(delta[k]>=floor[k] for k in range(2)) and
          sum(delta[:2])-sum(floor)<=34 and
          all(delta[k]>=1+w['policies'] for k in range(2,4)), 'family bounds')
    check(18*w['cells']==w['head_evaluations'] and
          q['cells']<=w['cells']<=(4*n+1)**2,'head cells')
    totals.update(additional_score_calls=add,scored=sum(w['scores']),improved_proxy=int(w['winner']>0))
    return totals


def fitted(x,y,model):
    signals=s.signals(x,model['appeal'],model['ranks'])
    truth=s.flatten(y)
    bins=Counter(zip(signals,truth,strict=True))
    counts=[bins[i,j] for i in (0,1) for j in (0,1)]
    total=0
    for f in (3,8,15):
        for m in (3,8,15):
            for a,b in ((f,100-m),(100-f,m)):
                total+=prod(k**v for k,v in zip((100-a,a,100-b,b),counts))
    ll=log(total)-len(truth)*log(100)-log(18)
    head=s.calibration(signals,truth)
    w=model['work']
    h=max(abs(float(a)-b) for a,b in zip(head,w['head'],strict=True))
    l=abs(ll-w['ll'])
    check(h<1.e-12 and l<1.e-10,'selected likelihood')
    return dict(choice_head=h,choice_ll=l)


def buyer(folder,name,goals):
    archives={method:s.read(folder,method+'-'+name) for method in
              ('tapes','fit','strong','competition')}
    peak=Counter()
    errors=Counter()
    totals=Counter()
    readings=[]
    clocks=[]
    details=[]
    seen={}
    raw_uniq=set()
    for key in s.KEYS:
        tape,base,fit,grade=(archives[k][key] for k in ('tapes','fit','strong','competition'))
        orders.verify(tape)
        check(len({m['sha'] for m in (tape,base,fit,grade)})==1,'same paid data')
        check(set(fit['arms'])==set(grade['arms'])==set(NAMES),'same arms')
        for n,tag in ((16,''),(32,'-cold')):
            label='challenge'+tag
            initial=base['arms']['projected'+tag]
            m=fit['arms'][label]
            evidence=m['work']
            totals.update(validate_meter(evidence,initial,n))
            x,y=tape['x'][:n],tape['y'][:n]
            errors|=Counter(fitted(x,y,m))
            if evidence['winner']==0:
                check(m['raw']==initial['raw'],'unchanged bytes')
            prefix=s.digest([x,y])
            check(seen.setdefault(prefix,m['raw'])==m['raw'],'deterministic same prefix')
            record=grade['arms'][label]
            stages,variance,hardware,_=readback.application(tape,goals[key],m,record,label)
            errors|=Counter(variance)
            peak|=Counter(hardware)
            raw_uniq.add(m['raw'])
            readings.append(m['cost'])
            for cap,item in stages.items():
                tag_name='16' if cap=='16' else 'frozen' if n==16 else 'cold'
                details.append((key[0],key[1],tag_name,item))
                clocks.append(record[cap]['cost'])
    grouped={}
    for case in s.CASES:
        line=grouped[case]={}
        for label in ('16','frozen','cold'):
            block=[v for g,k,t,v in details if (k,t)==(case,label)]
            check(len(block)==8,'stratum')
            line[label]={k:fsum(v[k] for v in block)/8 for k in ('q','full','subset','inverse')}
            line[label].update({k:sum(v[k] for v in block) for k in
                        ('failed','wrong_bits','wrong_duels','equivalent','mode_mismatch')})
            line[label]['target']=sum(v['q']>=.97 for v in block)
    return dict(source={k:s.digest(list(row.values())) for k,row in archives.items()},
                coverage=dict(fits=len(readings),applications=len(clocks),held_bits=3072*len(clocks),
                  fitted_bits=40*8*(16+32+32),programs=len(raw_uniq)),
                fit=orders.timing(readings),grading=orders.timing(clocks),work=totals,
                peak=peak,max_error=errors,results=grouped,ledger=s.digest(details))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('council'))
    parser.add_argument('buyers',nargs='*')
    args=parser.parse_args()
    held,metadata=orders.held(args.root)
    print(s.canonical(dict(goals=metadata['archive'],buyers={b:buyer(args.root,b,held)
                    for b in args.buyers or orders.BUYERS})).decode())
