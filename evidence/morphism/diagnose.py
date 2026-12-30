"""Post-selection coverage at 16. Privileged comparisons never feed back into the editor."""
import base64
import json
import lzma
from pathlib import Path
from time import process_time
from collections import defaultdict
import numpy as np
from lab.patch_search import initial,signature
from lab.patch_editor import Tasks,expand,measure
from lab.patch_space import split
from lab.graph import check
from lab.worlds.patchbay import device
from work.route import canonical,commit_once,digest

ROOT=Path(__file__).parent


def read(name):
    return list(map(json.loads,lzma.decompress(base64.b64decode(
                (ROOT/f'{name}.xz.b64').read_bytes())).splitlines()))


def units():
    for h in range(8):
        rows=read('panel-'+str(h))
        expected=[(h,i,k) for i in range(16) for k in ('compound','nested','keep','relabel')]
        check([(r['group'],r['case'],r['kind']) for r in rows]==expected)
        yield from rows


def exact(bank,e,target,y):
    # This necessary screen is valid because the target produced every paid
    # reply. Check surviving possibilities by finite product reachability.
    predictions=e.head[np.arange(len(bank.count))[:,None,None],e.states]
    viable=np.flatnonzero((bank.count>=len(target['graph']))&
            (~((predictions!=y)&(y>=0))).all((1,2)))
    return [int(i) for i in viable if split(dict(graph=bank.graph(i),
              labels=e.head[i,:bank.count[i]].tolist()),target) is None]


def classify(row):
    target=device(row['key'],row['kind'])[1]
    base=row['base']
    task=Tasks.pack(row['paid'][:16])
    prior=row['path'][-2]['memory']
    record=row['path'][-1]
    check(signature(prior)==record['previous'])
    bank,_=initial(base,prior)
    state=measure(bank,task)
    before=exact(bank,state,target,task.y)
    generated=bool(before)
    kept=bool(before)
    levels=[]
    for detail in record['levels']:
        slate=expand(bank,task,state)
        check(detail['n']==len(slate.parent))
        good=measure(slate.bank,task)
        eligible=slate.bank.edited.sum((1,2))<=3
        emitted=[i for i,p,token,loss,score in detail['selected']]
        for i,p,token,loss,score in detail['selected']:
            check(slate.token(i)==token and int(good.loss[i])==loss and int(slate.parent[i])==p)
        hits=[j for j in exact(slate.bank,good,target,task.y) if eligible[j]]
        survived=[j for j in hits if j in emitted]
        generated|=bool(hits)
        kept|=bool(survived)
        levels.append(dict(proposed=int(eligible.sum()),measured_fit=int(((good.loss==0)&eligible).sum()),
                           exact=hits,survived=survived))
        if not emitted:
            break
        bank=slate.bank.take(emitted)
        state=measure(bank,task)
    answer=row['results']['16']['live']
    check(kept or not answer['exact'])
    stage=('exact' if answer['exact'] else 'ranking' if kept else
           'pruning' if generated else 'absent')
    result=dict(group=row['group'],case=row['case'],kind=row['kind'],before=before,levels=levels,
           best=record['best'],selected=answer['correct'],stage=stage,
           head_limit=not row['results']['16']['reference']['exact'])
    if stage!='exact':
        actual=dict(graph=row['graphs']['live'],labels=answer['labels'])
        result['first_mismatch']=split(actual,target)
    return result


if __name__=='__main__':
    t=process_time()
    out=[]
    tally=defaultdict(int)
    for r in units():
        if r['kind'] in ('compound','nested'):
            entry=classify(r)
            out.append(canonical(entry)+b'\n')
            tally[r['kind'],entry['stage']]+=1
    commit_once(ROOT/'coverage.xz.b64',base64.b64encode(lzma.compress(b''.join(out)))+b'\n')
    print(dict(tally),process_time()-t)
