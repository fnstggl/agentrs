"""Post-hoc onset of an unrepairable readout conflict on active tapes."""
from collections import Counter,defaultdict
import json
from lab.graph import check
from lab.patch_space import base_fit
from lab.patch_search import signature
from .diagnose import read


def audit():
    strata=defaultdict(Counter)
    examples={}
    for h in range(8):
        for x,u in zip(read(f'probe-{h}-active'),read(f'panel-{h}'),strict=True):
            g=x['graphs']['live']
            paid=u['paid'][:12]+x['purchase']['rows']+u['paid'][16:]
            check(signature(paid)==x['paid'])
            check(x['bills']['reopen']['search']['rows']==signature(paid))
            check(x['bills']['omit']['search']['rows']==signature(paid[:24]))
            check(x['bills']['repeat']['search']['rows']==signature(paid[:16]*2))
            onset=next((m for m in range(16,33) if base_fit(dict(graph=g),paid[:m]) is None),33)
            stage='early' if onset==16 else 'middle' if onset<=24 else 'end' if onset<=32 else 'none'
            key=x['kind']+'/'+stage
            counts=strata[key]
            counts.update(cases=1,failed_at_freeze=int(not x['results']['16']['live']['exact']))
            final=x['results']['32']
            for tag in ('live','reopen','omit','repeat','wide_vote32','filtered32'):
                counts[tag]+=int(final[tag]['exact'])
                counts[tag+'_hits']+=final[tag]['correct']
            counts.update(last_eight_change=int(final['reopen']['hash']!=final['omit']['hash']))
            if stage=='end' and final['reopen']['exact'] and not final['omit']['exact'] and key not in examples:
                # A paid witness. Record the first pair colliding at one state.
                visited={}
                for i,(w,ys) in enumerate(paid[:onset],1):
                    s=0
                    for j,lamp in enumerate(ys):
                        if j:
                            s=g[s][w[j-1]]
                        old=visited.setdefault(s,(i,w[:j],lamp))
                        if lamp!=old[-1] and key not in examples:
                            check(i==onset)
                            examples[key]=dict(group=h,case=x['case'],first=old,later=[i,w[:j],lamp],
                                               shared_state=s)
    check(sum(v['cases'] for v in strata.values())==512)
    return dict(strata=strata,first=examples)


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True))
