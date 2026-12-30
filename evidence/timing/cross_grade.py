"""Check the post-hoc comparison and split failure into coverage and ambiguity."""
import json
from .regrade import load, truth, eval_tree
from .run import split,convert,emit,sha
from .cross import assess
from .repair_check import refit
import numpy as np

def key(q):
    return q['seed'], q['kind']

def audit():
    cases={key(r):r for h in range(7110,7118) for r in load(f'timing/{h}.xz.b64')[1:]}
    repairs={key(q):q for q in load('timing/repair.jsonl')}
    cross=load('timing/cross.jsonl')
    assert len(cross)==48 and {key(q) for q in cross}=={k for k in cases if k[1] in ('join','delay','nested')}
    for n in ('16','32'):
        jobs={}
        for i,q in enumerate(cross):
            r=cases[key(q)]
            assert assess(r,repairs[key(q)])==q['live']
            b=q['blind']
            assert key(b)==key(q)
            raw=emit(convert(b['graph']))
            assert sha(raw)==b['vm']
            jobs[str(i)]=[r['start']+r['buy']['blind']['rows']+(r['later'] if n=='32' else []),raw]
        answers=refit(jobs)
        for i,q in enumerate(cross):
            r=cases[key(q)]
            ref=q['blind'][n]
            a,v=answers[str(i)]
            assert ref['head']==a
            prediction=np.rint(a[0]*eval_tree(q['blind']['graph'])+a[1])
            np.testing.assert_array_equal(v,prediction)
            good=prediction==truth(r['seed'])[0][r['kind']]
            assert int(good.sum())==ref['all'] and int(good[split(r['seed'],r['start'])[2]].sum())==ref['correct']
    def group(rows):
        missed=[q['live'] for q in rows if q['live']['unseen_errors']]
        fooled=[v for v in missed if v['fits']]
        return dict(count=len(rows),wrong=len(missed),fit_incorrect=len(fooled),
                    exposed_by_offer=sum(v['distinguishing_offers']>0 for v in fooled),
                    exposed_by_later=sum(v['later_errors']>0 for v in fooled),
                    blind={n:dict(accuracy=sum(q['blind'][n]['correct'] for q in rows)/(1024*len(rows)),
                                  exact=sum(q['blind'][n]['all']==4096 for q in rows)) for n in ('16','32')})
    return {k:group([r for r in cross if r['kind']==k or k=='all']) for k in ('join','delay','nested','all')}

if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
