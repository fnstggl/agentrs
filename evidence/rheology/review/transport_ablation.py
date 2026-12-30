"""Post-hoc alternatives on the same eight readings. No new purchases or selection."""
from collections import Counter
import json
import numpy as np

if __package__:
    from . import transport_review as test
else:
    import transport_review as test

check,r,d,f=test.check,test.r,test.d,test.f


def support(donor,key):
    terms=r.coefficients(donor['specs'][key])
    check(r.assembly(terms)[0]==donor['caps']['16']['outputs'][key][0],'sender digest')
    return [j for j,w in terms if j<568]


def recipients(row,donor):
    h,k,flag=row['group'],row['kind'],row['adverse']
    check((h,k)==(donor['group'],donor['kind']),'identity')
    alternatives={name:support(donor,name) for name in
                  ('conditional','uniform','measured','flat','shuffle','analytic','zero')}
    base=alternatives['conditional']
    bits={int(j>=468) for j in base}
    check(len(bits)==1 and len(base)==16,'conditional packet')
    # Decode only the family bit before generating an identical public support
    # for every donor of that family. No access to recipient type in this rule.
    shift=468 if next(iter(bits)) else 0
    dimension=100 if shift else 468
    alternatives['fixed']=[shift+dimension*i//16 for i in range(16)]
    # Replace threshold locations by a series of evenly spaced controls. Each
    # fit is independent. The average below is a diagnostic, never an ensemble.
    for j in range(16):
        alternatives[f'spread{j}']=[shift+dimension*(16*i+j)//256 for i in range(16)]
    paid=row['paid']
    words,y=zip(*paid)
    raw=f.values(words)
    data=raw/f.SCALE
    readings=(1000-np.array(y))/1000
    candidates={name:test.solve(data,readings,indices) for name,indices in alternatives.items()}
    check(candidates['conditional']==row['specs']['conditional_intact'],'intact reproduction')
    # Private responses first enter after every candidate has been fixed.
    goals=d.both(r.goals(881200+h+100*flag))
    gold=np.array(row['results']['gold'])
    quality={}
    counts={}
    for name,candidate in candidates.items():
        output=r.output(candidate,raw,goals,y)
        if name=='conditional':
            check(output==row['results']['outputs']['conditional_intact'],'intact output')
        quality[name]=int((abs(gold-output[3])<=20).sum())
        counts[name]=len(alternatives[name])
    many=[quality.pop(f'spread{j}') for j in range(16)]
    quality['mean_spread']=sum(many)/16
    return quality,dict((name,counts[name]) for name in quality if name in counts)


def ablate():
    rows,donors,checksums=test.sources()
    totals={}
    sizes={}
    paired={}
    for row in rows:
        k=(row['group'],row['kind'])
        result,count=recipients(row,donors['compress'][k])
        key=k[1]+('_adverse' if row['adverse'] else '_related')
        totals.setdefault(key,Counter()).update(result)
        sizes.setdefault(key,Counter()).update(count)
        paired.setdefault(key,[]).append(result)
    return dict(source=checksums,totals=totals,packet_terms=sizes,paired=paired)


if __name__=='__main__':
    print(json.dumps(ablate(),sort_keys=True))
