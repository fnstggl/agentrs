"""Verify one transfer experiment and the separate late-disclosure experiment."""
import argparse
from collections import defaultdict,Counter
import gzip
import json
from pathlib import Path
import numpy as np
from intensity.review import intensity_math as m,intensity_grade_read as grade
if __package__:
    from . import secondary_editor_read as editor
else:
    import secondary_editor_read as editor

check=m.check
REMOTE=611400
LATE=611500
BASE=611300
NATIVE={'refined','consensus'}
RECEIVER={'transfer','delete','mislead','wrong','restore','oracle'}
LATER={'frozen','update','fresh','earlier','last_old','old','withheld','swap','restore'}
ALL=('recipient','delay')


def device(g,k):
    sp,h=m.device(g,k)
    if REMOTE<=g<REMOTE+8 and k in m.LAW[2:]:
        prior,head=m.device(g-100,k)
        sp=[[mode,link[1],w] for (mode,_,w),link in zip(sp,prior)]
        if np.signbit(head[1])==np.signbit(h[1]):
            h=-h
        check(h[1]*head[1]<0 and all(ax[-1]!=bx[-1] for ax,bx in zip(sp,prior)),'rebind')
    return sp,h


def schedule(case):
    if case=='recipient':
        return m.OPEN+m.generator(5917).integers(1,4097,(10,8)).tolist()
    pulse=m.generator(10535).integers(1,4097,22)
    dense=m.generator(99171).integers(1,4097,(8,8))
    return m.OPEN+[[int(i),0,0,0,0,0,0,0] for i in pulse]+dense.tolist()


def tape(case,t):
    g,k=t['g'],t['k']
    spec,h=device(g,k)
    x=schedule(case)
    noise=160*m.generator(g+1000000).standard_normal((len(x),8))
    y=(m.expected(spec,h,x)+noise).tolist()
    check(t['x']==x and t['y']==y and t['sha']==m.sha([x,y]),'settings or measurement')
    check(t['seals']==[m.sha([x[:j+1],y[:j]]) for j in range(len(x))],'pre-reply lock')
    check(t['ok']==m.fee(t['cost']) and t['bill']==m.price(len(x)),'billing')


def encode(spec):
    if not any(axis[0] for axis in spec):
        return []
    return [(kind-1)*4+d if kind else 0 for kind,d,_ in spec]


def twist(encoded):
    out=[]
    for code in encoded:
        if not code:
            out.append(0)
            continue
        k,d=editor.ATOMS[code]
        changed=3 if k==2 else 2
        out.append((changed-1)*4+1+d%4)
    return out


def solve(x,y,params,record,released,w,state,stats):
    sp,path=editor.solve(x,y,params,stats,w,state)
    check(path==record and m.sha(path)==m.sha(record),'readout, residual or proposal path')
    check(sp==released['sp'],'selected branches')
    stats['searches']+=1
    stats['steps']+=len(path['path'])
    stats['guarded']+=int(path['keep'])
    for step in path['path']:
        stats['raw_proposals']+=step['raw']
        stats['unique_per_step']+=step['unique']


def donors(root,params,stats):
    history=m.load(root,'buy-design')
    models=m.load(root,'learn-design')
    data={}
    for t,d in zip(history,models,strict=True):
        g,k=t['g'],t['k']
        key=d['logs']['16']
        trace=dict(key['live'])
        src=d['arms']['live']
        check(t['sha']==d['sha'] and
              key['prefix']==m.sha([t['x'][:16],t['y'][:16]]),'donor lock')
        check(trace.pop('prior')==editor.digest(*params[g]),'donor parameter seal')
        solve(t['x'][:16],t['y'][:16],params[g],trace,src,None,None,stats)
        m.validate(src)
        check(src['cost']==m.bill(m.bill(src['fit'],src['compile']),d['setup']),'discovery')
        data[g,k]=src
    return data


def receiver(t,record,priors,source,stats,packets):
    original=t['g']-100
    k=t['k']
    opposite='Window' if k=='Motion' else 'Motion'
    donor,rival=source[original,k],source[original,opposite]
    check(record['donor']==donor['sha'] and record['opposite']==rival['sha'] and
          record['discovery']==donor['cost'],'sender')
    correct=encode(device(t['g'],k)[0])
    payload=encode(donor['sp'])
    channels=dict(transfer=payload,restore=payload,delete=[],wrong=twist(payload),
                  mislead=encode(rival['sp']),oracle=correct)
    arms,logs=record['arms'],record['logs']
    check(set(arms)==RECEIVER|NATIVE and set(logs)==RECEIVER,'receiver coverage')
    for name,message in channels.items():
        log=logs[name]
        check(message==log['message'] and (not message or len(message)==2),'channel')
        # The structural search receives only the two integer codes, its own
        # measured prefix and the recorded public practice weights.
        arm=arms[name]
        solve(t['x'],t['y'],priors[original],log['trace'],arm,message,None,stats)
        check(arm['fit']==m.bill(log['fit'],record['load'],record['encoding']),'receiver fit')
        for second,other in channels.items():
            if message==other:
                check(arms[second]['raw']==arm['raw'] and log['trace']==logs[second]['trace'],
                      'equal payload')
    stats['offered_bytes']+=len(payload)
    stats['transfer_empty']+=int(not payload)
    stats['misleading_empty']+=int(not channels['mislead'])
    packets[k].append([payload,correct,channels['mislead'],encode(arms['transfer']['sp'])])
    check(arms['refined']['fit']==arms['consensus']['fit'],'shared native')


def branches(t,other):
    x,y=t['x'],t['y']
    check(t['k']==other['k'] and x==other['x'],'swapped order')
    return {
        'update':(x,y,32),
        'fresh':(x,y,32),
        'earlier':(x[:24],y[:24],24),
        'last_old':(x[:24]+x[16:24],y[:24]+y[16:24],24),
        'withheld':(x[:16],y[:16],16),
        'old':(x[:16]*2,y[:16]*2,16),
        'swap':(x,y[:24]+other['y'][24:],24),
        'restore':(x,y,32)}


def finalist(pool,x,y):
    choices=pool['table']
    losses=pool['loss']
    layouts=grade.buy.FAMILY*5
    check(len(losses)==len(layouts) and len(pool['path'])==20,'prior')
    idx=sorted(range(len(losses)),key=losses.__getitem__)
    flat=layouts[0]
    kept=[i for j,i in enumerate(idx) if j<6 or layouts[i]==flat]
    check([q['i'] for q in choices]==kept and choices[0]['candidate']==pool['raw'],'finalists')
    for row in choices:
        check([axis[:2] for axis in row['sp']]==layouts[row['i']],'layout')
        grade.buy.near(grade.squared(row['sp'],x,y),row['loss'])
    base=grade.squared(m.BASE,x,y)
    grade.buy.near(pool['base'],base)
    def guarded(rows):
        winner=min(rows,key=lambda d:d['loss'])
        return m.BASE if base<=winner['loss']+24*np.log(np.size(y))*160**2 else winner['sp']
    check(pool['best']==guarded(choices) and min(choices,key=lambda u:u['loss'])['sp']==pool['unguarded']
          and pool['flat']==guarded([u for u in choices if layouts[u['i']]==flat]),'guard')


def delay(t,record,priors,tapes,stats):
    g,k=t['g'],t['k']
    other=tapes[LATE+(g-LATE+1)%8,k]
    check(record['swap_source']==other['g'],'wrong group')
    params=priors[g-200]
    logs,arms=record['logs'],record['arms']
    check(set(arms)==LATER|NATIVE|{'family'} and set(logs)==LATER|{'family','discrete'},'late roster')
    early,run=arms['frozen'],logs['frozen']
    x,y=t['x'],t['y']
    check(run['observed']==run['price']==16 and early['fit']==m.bill(run['fit'],record['load']),
          'initial fee')
    solve(x[:16],y[:16],params,run['trace'],early,None,None,stats)
    for mode,(orders,replies,observed) in branches(t,other).items():
        cold=mode=='fresh'
        v=logs[mode]
        parent=None if cold else early['sp']
        cost=m.bill(record['load'] if cold else early['cost'],v['fit'])
        check(v['observed']==observed and v['price']==32 and
              v['checkpoint']==(None if cold else early['sha']) and cost==arms[mode]['fit'],'late inputs')
        solve(orders,replies,params,v['trace'],arms[mode],None,parent,stats)
    check(arms['update']['raw']==arms['restore']['raw'] and
          logs['update']['trace']==logs['restore']['trace'],'restore')
    check(arms['refined']['fit']==arms['consensus']['fit'],'shared refinement')
    grade.rival_profile(logs['discrete'],dict(peak=arms['refined'],distilled=arms['consensus']),
                        np.asarray(x),np.asarray(y))
    finalist(logs['family'],x,y)
    check(arms['family']['sp']==logs['family']['best'],'conventional binding')


def charge(case,fit):
    # Add the actually measured components only once, including the
    # common native call behind the two returned discrete candidates.
    arms,logs=fit['arms'],fit['logs']
    components=[fit['load'],arms['refined']['fit']]
    components.extend(v['compile'] for v in arms.values())
    if case=='recipient':
        components.append(fit['encoding'])
        names=RECEIVER
    else:
        components.append(arms['family']['fit'])
        names=LATER
    components.extend(logs[n]['fit'] for n in names)
    fee=m.bill(*components)
    check(all(v<=fit['cost'][k]+1e-8 for k,v in fee.items()),'enclosing charge')


def grades(case,t,fit,q,stats):
    check(fit['sha']==q['sha']==t['sha'] and set(q['arms'])==set(fit['arms']),'join')
    m.fee(q['cost'])
    m.fee(fit['cost'])
    charge(case,fit)
    dev,h=device(t['g'],t['k'])
    goal=m.goals(t['g'])
    actual=m.expected(dev,h,goal)
    check(q['goal']==m.sha(goal.astype('<i4').tobytes()) and
          q['gold']==m.sha(actual.astype('<f8').tobytes()),'future data')
    scores={}
    tally=Counter()
    for name,v in fit['arms'].items():
        check(v['cost']==m.bill(v['fit'],v['compile']),'release charge')
        train,f=m.replay(v,t['x'],goal)
        stats['programs']+=1
        stamps=['12'] if case=='recipient' else ['16','32'] if name=='frozen' else ['32']
        check(set(q['arms'][name])==set(stamps),'grade points')
        for stamp in stamps:
            # Every branch receives the actual paid tape for calibration.
            row=q['arms'][name][stamp]
            val=grade.quality(t,v,row,int(stamp),train,f,actual,tally)
            key='initial' if stamp=='16' else name
            scores[key]=[int(val*2048),int(val>=.9),
                         int(sorted(encode(v['sp']))==sorted(encode(dev))),
                         int(grade.identity(v['sp'])==grade.identity(dev))]
    for key,value in tally.items():
        if key.startswith('max'):
            stats[key]=max(stats[key],value)
        else:
            stats[key]+=value
    base='transfer' if case=='recipient' else 'update'
    stamp='12' if case=='recipient' else '32'
    for key in ('mask','prediction','feature','head','q'):
        check(q['arms'][base][stamp][key]==q['arms']['restore'][stamp][key],
              'restored evidence')
    return scores


def separation(tapes,fits):
    result=[]
    for g in range(LATE,LATE+8):
        w,motion=[tapes[g,k] for k in ('Window','Motion')]
        check(w['x']==motion['x'] and w['y'][:24]==motion['y'][:24],'disclosure')
        first=int(np.flatnonzero((np.asarray(w['y'])!=motion['y']).ravel())[0])
        i,j=divmod(first,8)
        pair=[fits[g,k] for k in ('Window','Motion')]
        def same(key):
            return pair[0]['arms'][key]['raw']==pair[1]['arms'][key]['raw']
        for name in ('frozen','earlier','last_old','old','withheld'):
            check(same(name) and pair[0]['logs'][name]['trace']==pair[1]['logs'][name]['trace'],
                  'early twin separation')
        def change(key):
            a,b=[v['logs']['update']['trace']['path'] for v in pair]
            return next((step for step,(x,y) in enumerate(zip(a,b),1) if x[key]!=y[key]),0)
        result.append([i+1,j+1,change('inputs'),change('offers'),change('scores'),
                       change('sp'),int(not same('update'))])
    return result


def outcomes(rows,case):
    def compare(x,y):
        d=x-y
        return [int(d.sum()),int((d>0).sum()),int((d==0).sum()),int((d<0).sum()),int((d<-.02*2048).sum())]
    out={}
    for k,allrows in rows.items():
        raw={key:np.array([u[key] for u in allrows]) for key in allrows[0]}
        scores={name:cols[:,0] for name,cols in raw.items()}
        base='transfer' if case=='recipient' else 'update'
        pairs={name:compare(scores[base],v) for name,v in scores.items() if name not in (base,'restore')}
        if case=='recipient':
            pairs['mislead_minus_delete']=compare(scores['mislead'],scores['delete'])
        out[k]=dict(total={key:v.sum(0).tolist() for key,v in raw.items()},differences=pairs)
        if k in m.LAW[-2:]:
            out[k]['group_hits']={name:v.tolist() for name,v in scores.items() if name!='restore'}
    return out


def run(root,store,stages):
    prior={g:editor.checkpoint(store,g) for g in range(BASE,BASE+8)}
    practice=json.loads(gzip.decompress((root/'practice.json.gz').read_bytes()))
    check([r['g'] for r in practice]==list(prior),'weights membership')
    for row in practice:
        check(editor.digest(*prior[row['g']])==row['snapshots']['1000']['true'],'public weights')
    result={}
    for case in stages:
        start=REMOTE if case=='recipient' else LATE
        tapes,fits,judgments=[m.load(root,q,start) for q in ('buy-'+case,case,'grade-'+case)]
        index={(t['g'],t['k']):t for t in tapes}
        measures=Counter()
        decisions=Counter()
        scores=defaultdict(list)
        diag={}
        if case=='recipient':
            stats=Counter()
            packet=defaultdict(list)
            source=donors(root,prior,stats)
            diag.update(donor=stats,messages=packet)
            diag['unrestricted']={k:[encode(t['arms']['delete']['sp']) for t in fits
                                     if t['k']==k] for k in m.LAW[-2:]}
        else:
            diag.update(first_difference=separation(index,{(q['g'],q['k']):q for q in fits}))
        for t,z,q in zip(tapes,fits,judgments,strict=True):
            try:
                tape(case,t)
                measures.update(orders=len(t['x']),moves=t['bill']['moves'],purchase_missed=int(not t['ok']))
                if case=='recipient':
                    receiver(t,z,prior,source,decisions,packet)
                else:
                    delay(t,z,prior,index,decisions)
                scores[t['k']].append(grades(case,t,z,q,measures))
            except Exception as exc:
                raise ValueError((case,t['g'],t['k'])) from exc
        result[case]=dict(verification=measures,editor=decisions,diagnostics=diag,
                          outcomes=outcomes(scores,case))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--store',type=Path)
    parser.add_argument('--stages',nargs='+',choices=ALL,default=ALL)
    args=parser.parse_args()
    path=args.store or args.root.parent/'work/.cache/intensity/practice'
    print(m.canonical(run(args.root,path,args.stages)).decode())
