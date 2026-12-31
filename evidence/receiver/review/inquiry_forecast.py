"""Separate retrospective comparison of recorded forecasts to paired outcomes."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import math
import sys

if __package__:
    from . import inquiry_check as review
else:
    import inquiry_check as review

check=review.check
cold=review.cold


def run(root,weights,report):
    raw=json.loads(Path(report).read_bytes())['buyers']
    _,net=review.load(root,weights)

    @lru_cache(None)
    def inspect(h):
        arrays=review.infer(net,h)
        return review.checksum(*arrays),review.soft_check(*arrays)

    result={}
    errors=[]
    for b in review.POLICIES:
        work=Counter()
        data={}
        for k in cold.KINDS:
            measured=Counter()
            for g in range(16):
                a,t=json.loads((root/'buy'/b/f'{g}-{k}.json').read_bytes())
                tape=a['tape']
                work.update(tape['bill'])
                work.update(acquire=t['acquire'][0],cpu=t['total'][0],wall=t['total'][1])
                for s in ('prior','extended'):
                    work[s]+=t['16'][s]['time'][0]+t['32'][s]['time'][0]
                flag=1-tape['y'][0]
                words=tape['x'][2:16]
                events=tape['events'][2:16]
                observed=tape['y'][2:16]
                if b=='seek' and k!='route':
                    h=()
                    for word,y,row in zip(words,observed,events,strict=True):
                        digest,error=inspect(h)
                        check(digest==row['stats']['forecast'],'forecast checksum')
                        errors.append(error)
                        h+=((cold.CODES[tuple(word)],y^flag),)
                if k not in ('latch','recheck'):
                    continue
                # Only after the forecasts, reconstruct the two reference
                # responses on this identical recorded question sequence.
                device,sign=cold.initial(g,k)
                a=[v^sign for v in cold.replies(device,words)]
                check(sign==flag and a==observed,'structural response')
                other,rev=cold.initial(g,'latch' if k=='recheck' else 'recheck')
                z=[v^rev for v in cold.replies(other,words)]
                check(rev==sign,'reversal pairing')
                measured.update(probes=len(words),forks=sum(len(w)==4 for w in words))
                for y,r,event in zip(a,z,events,strict=True):
                    info=event['stats']
                    p=info['one_units']/info['prior_units']
                    score=info['paired'] if b=='seek' else info['toggle_units']/info['prior_units']
                    measured.update(opportunities=int(y!=r),eligible=int(not info['fallback']),
                                    posterior_squared=(p-y)**2,delta_squared=(score-(y!=r))**2,
                                    predicted=score)
                    if b=='seek' and k!='route':
                        measured['learned_squared']+=(info['learned_unsigned']-(y^sign))**2
            for key,value in measured.items():
                check(math.isclose(value,raw[b]['results'][k][key],rel_tol=1e-13,abs_tol=1e-13),key)
            if measured:
                data[k]=measured
        for key,value in work.items():
            check(math.isclose(value,raw[b]['work'][key],rel_tol=1e-13,abs_tol=1e-13),key)
        result[b]=dict(forecasts=data,buy_work=work)
    result['learned_projections']=dict(visits=len(errors),distinct=inspect.cache_info().currsize,
                                       maximum_absolute=max(errors))
    return result


if __name__=='__main__':
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'receiver/.cache')
    weights=Path(sys.argv[2]) if len(sys.argv)>2 else root
    print(cold.encode(run(root,weights,'receiver/paired_report.json')).decode())
