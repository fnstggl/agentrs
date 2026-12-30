"""Post-selection collision and deployment checks. Run with PYTHONPATH=. from evidence/."""
import base64
from collections import Counter
import json
import lzma
from pathlib import Path

from morphism.review import reader as r


ARMS=('live','reopen','omit','repeat','wide_vote32','filtered32')


def read(stem):
    payload=Path('morphism',stem+'.xz.b64').read_bytes().strip()
    data=lzma.decompress(base64.b64decode(payload,validate=True))
    batch=list(map(json.loads,data.splitlines()))
    r.check(len(batch)==64,'cohort')
    return batch


def collision(g,paid):
    # Each reset-prefix observation pins a single color at the reached state.
    first={}
    for i,(w,y) in enumerate(paid,1):
        for j,(s,lamp) in enumerate(zip(r.path(g,w),y,strict=True)):
            point=[i,w[:j],lamp]
            old=first.setdefault(s,point)
            if old[2]!=lamp:
                return dict(shared_state=s,first=old,later=point)
    return None


def grade(unit,paid,target,name):
    g=unit['graphs'][name]
    out=unit['results'][str(len(paid))][name]
    result=r.grade(g,paid,target)
    hits=int(result['q']*4**9)
    r.check([r.sha(g),result['head'],result['exact'],hits]==
            [out[k] for k in ('hash','labels','exact','correct')],('deployment',name))
    return result['exact'],hits


def audit():
    summary={}
    examples={}
    last=[]
    for h in range(8):
        original=read(f'panel-{h}')
        active=read(f'probe-{h}-active')
        for j,(old,unit) in enumerate(zip(original,active,strict=True)):
            case,kind=j//4,r.KINDS[j%4]
            r.check(unit['buyer']=='active' and all((h,case,kind)==tuple(row[k] for k in
                ('group','case','kind')) for row in (old,unit)),'paired rows')
            paid=old['paid'][:12]+unit['purchase']['rows']+old['paid'][16:]
            r.check(len(paid)==32 and r.sha(paid)==unit['paid'],'active transcript')
            prior=r.sha(unit['purchase']['events'][-1]['updated']['memory'])
            for arm,rows in [('repeat',paid[:16]*2),('omit',paid[:24]),('reopen',paid)]:
                entry=unit['bills'][arm]['search']
                r.check((entry['rows'],entry['previous'])==(r.sha(rows),prior),'revision inputs')
            base,target=r.world(967600+100*h+case,kind)
            r.check(base==old['base'] and r.matches(target['graph'],target['labels'],paid),'labels')
            live=unit['graphs']['live']
            pair=collision(live,paid)
            onset=pair['later'][0] if pair else 33
            before=paid[:onset-1]
            r.check(r.matches(live,r.refit(live,before),before),'earlier fit')
            if pair:
                r.check(not r.matches(live,r.refit(live,paid[:onset]),paid[:onset]),'incompatible')
            stage=next(k for limit,k in ((16,'early'),(24,'middle'),(32,'end'),(33,'none'))
                       if onset<=limit)
            key=kind+'/'+stage
            tally=summary.setdefault(key,Counter())
            frozen,_=grade(unit,paid[:16],target,'live')
            changed=unit['graphs']['reopen']!=unit['graphs']['omit']
            tally.update(cases=1,failed_at_freeze=int(not frozen),last_eight_change=int(changed))
            # All arms receive the full 32-row head refit, including repeat and omit.
            exact={}
            for name in unit['results']['32'] if stage=='end' else ARMS:
                exact[name],hits=grade(unit,paid,target,name)
                if name in ARMS:
                    tally[name]+=int(exact[name])
                    tally[name+'_hits']+=hits
            if stage=='end':
                r.check(not frozen and changed and [exact[k] for k in ARMS]==
                        [False,True,False,False,True,True],'last-eight contrast')
                examples.setdefault(key,dict(group=h,case=case,**pair))
                last.append((h,case,kind,onset,exact))
    r.check(len(last)==6 and sum(x['cases'] for x in summary.values())==512,'coverage')
    return dict(first=examples,strata=summary),last


if __name__=='__main__':
    print(json.dumps(audit()[0],sort_keys=True))
