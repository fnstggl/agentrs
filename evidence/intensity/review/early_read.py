"""Reconstruct the 1/2/4/8-order launches, anchor equivalence and frozen audit linkage."""
import argparse
from pathlib import Path
import gzip
import json
from collections import Counter
import numpy as np
from intensity.review import intensity_math as m, intensity_grade_read as grade
from intensity.review import secondary_editor_read as edit

check=m.check
BUY=('uniform','design')
PRIORS=dict(live=(1000,'true'),initial=(0,'true'),short=(100,'true'),shift=(1000,'shift'),
            repeat=(1000,'repeat'),long=(10000,'true'))
PRIORS.update({'long-shift':(10000,'shift'),'long-repeat':(10000,'repeat')})
POINTS=(1,2,4,8)


def install(root,store):
    priors={}
    history=json.loads(gzip.decompress((root/'practice.json.gz').read_bytes()))
    for rec in history:
        g=rec['g']
        rng=m.generator([8448,g])
        bundle={'initial':[rng.normal(0,.15,(18,32)),np.zeros(32),rng.normal(0,.03,(32,1))]}
        for n in (100,1000,10000):
            d=json.loads((store/str(g)/f'{n}.json').read_bytes())
            check((d['g'],d['n'])==(g,n),'checkpoint')
            for name,(count,key) in PRIORS.items():
                if count==n:
                    bundle[name]=[np.asarray(row) for row in d['src'][key][0]]
        for label,(n,mode) in PRIORS.items():
            check(edit.digest(*bundle[label])==rec['snapshots'][str(n)][mode],'weights')
        priors[g]=bundle
    check(list(priors)==list(range(611300,611308)),'practice')
    return priors


def check_anchor(x):
    # The only nonzero axis input is on the final tick of the second order.
    check(1<=len(x)<=2 and x==m.OPEN[:len(x)],'opening')
    a,b=edit.regressors(np.asarray(x),edit.ATOMS)
    check(not b.any() and not a[:,:15].any(),'no lag exposure')
    if len(x)==2:
        check(np.all(a[:,15]==1) and m.emissions(m.BASE,x)[1,7,0]==48**2,'impulse span')


def verify(t,build,grades,bundle,searches,stats):
    check(build['sha']==grades['sha']==t['sha']==m.sha([t['x'],t['y']]),'tape')
    check(t['ok']==m.fee(t['cost']),'price')
    goal=m.goals(t['g'])
    truth=m.expected(*m.device(t['g'],t['k']),goal)
    check(int((np.abs(truth)<=160).sum())==grades['zero'],'zero predictions')
    check(set(build['windows'])==set(grades['windows'])==set(map(str,POINTS)),'coverage')
    m.fee(grades['cost'])
    prefix={}
    cache={}
    for n in POINTS:
        x,y=t['x'][:n],t['y'][:n]
        key=m.sha([x,y])
        a=build['windows'][str(n)]
        rows=grades['windows'][str(n)]
        names={'live'} if n<=2 else set(PRIORS)
        check(set(a['arms'])==set(rows)==names and a['bill']==m.price(n) and a['prefix']==key,'roster')
        if n<=2:
            check_anchor(x)
        for name in PRIORS:
            direct=name in names
            arm=a['arms'][name if direct else 'live']
            query=(t['g'],name,key)
            if query not in searches:
                sp,log=edit.solve(x,y,bundle[name],stats)
                trials=sum(row['raw'] for row in log['path'])
                searches[query]=(sp,m.sha(log),trials)
                stats['checks']+=1
                stats['steps']+=len(log['path'])
            sp,trace,trials=searches[query]
            if n<=2:
                check(sp==m.BASE,'guard')
            if not direct:
                stats['implicit_confirmed']+=1
                continue
            check((arm['sp'],arm['trace'],arm['trials'])==(sp,trace,trials),'search')
            check(arm['cost']==m.bill(arm['fit'],arm['compile'],build['load']),'cost')
            m.validate(arm)
            if arm['raw'] not in cache:
                cache[arm['raw']]=m.replay(arm,t['x'][:8],goal)
                stats['distinct_machine_checks']+=1
            train,f=cache[arm['raw']]
            grade.quality(t,arm,rows[name],n,train,f,truth,stats)
            stats['trials']+=trials
            stats['base']+=int(sp==m.BASE)
        prefix[n]=rows
    return prefix


def run(root,store):
    prior=install(root,store)
    searches={}
    stats=Counter()
    receipts=[]
    for buyer in BUY:
        tapes,builds,judgments,services=[m.load(root,p+'-'+buyer) for p in
                                          ('buy','early','grade-early','grade-work')]
        for t,a,b,s in zip(tapes,builds,judgments,services,strict=True):
            try:
                z=verify(t,a,b,prior[t['g']],searches,stats)
                for i,n in enumerate((4,8)):
                    cold=s['multi']['cold'][i]
                    row=z[n]['live']
                    check(cold['n']==n and cold['sha']==row['artifact'] and
                          cold['mask']==row['mask'] and cold['q']==row['q'],'cold linkage')
                    stats['cold_checks']+=1
                receipts.append([buyer,t['g'],t['k'],t['sha'],b['zero'],m.sha(z)])
            except Exception as exc:
                raise ValueError((buyer,t['g'],t['k'])) from exc
    return dict(issued=stats,seal=m.sha(receipts))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--store',type=Path)
    args=parser.parse_args()
    path=args.store or args.root.parent/'work/.cache/intensity/practice'
    print(m.canonical(run(args.root,path)).decode())
