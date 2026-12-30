"""Read committed selections. Nothing in this module is accessible via the fit API."""
from functools import lru_cache
import json
import numpy as np
from lab.graph import check
from lab.future_fit import values,rerank
from lab.future_pairs import continuations
from work.route import canonical,commit_once,digest
from .obscured import A,draw,artifact,refit,floor
from .paired import ROOT,FOLDER,cases,prepare,SEARCH,ARMS

CROSS=('true','prior','pair','future')
FRESH=('true','once','initial','rotate','within','prior')


def decode(text):
    return [int(x,16) for x in text]


def pair_errors(sig,mask,rows,h):
    suffix=continuations(A)
    known={w:y for w,y in rows}
    observed=np.asarray([[w+s in known for s in suffix] for w,y in rows])
    target=np.asarray([[h.ask(w+s) for s in suffix] for w,y in rows])
    diff=(target[:,None,:]!=target[None,:,:])
    event=np.array([y for w,y in rows])
    same=event[:,None]==event[None,:]
    visible=same&~(diff&observed[:,None,:]&observed[None,:,:]).any(2)
    np.fill_diagonal(visible,False)
    check(np.array_equal(visible,mask))
    local=np.tril(mask,-1)
    truth=diff.any(2)
    errs={}
    for name in FRESH:
        y,p,_=sig[name]
        errs[name]=[float(((y-target)[~observed]**2).sum()),
                    float(((p-truth)[local]**2).sum())]
    return dict(suffix=int((~observed).sum()),pairs=int(local.sum()),
                distinct=int(truth[local].sum()),error=errs)


@lru_cache(maxsize=50000)
def behavior(code,label):
    # Canonical minimal labeled successor graph for nonempty histories.
    table=decode(code)
    state=list(label)
    for _ in range(len(label)):
        keys=[(state[i],*(state[j] for j in table[A*i:A*i+A])) for i in range(len(label))]
        ids={k:v for v,k in enumerate(sorted(set(keys)))}
        state=[ids[k] for k in keys]
    ids={}
    todo=[]
    result=[]
    def append(i):
        for s in table[A*i:A*i+A]:
            if state[s] not in ids:
                ids[state[s]]=len(todo)
                todo.append(s)
            result.append(ids[state[s]])
    append(0)
    for j in todo:
        result.append(label[j])
        append(j)
    return bytes(result)


def all_hits(op,head,goals,truth):
    index=np.arange(len(op))
    hits=np.zeros(len(op),np.int16)
    for word,y in zip(goals,truth,strict=True):
        s=np.zeros(len(op),np.int32)
        for x in word:
            s=op[index,A*s+x]
        hits+=(head[index,s]==y)
    return hits


def grade(name,bank,batch,rows,goals,truth,advantages):
    pool=bank['pool']
    if not pool:
        return dict(hits=0,late=0,full=0,best=0,classes=0,pick=None,
                    cross={k:0 for k in CROSS} if name in CROSS else {})
    table=decode(pool[0])
    raw=artifact(table)
    check(digest(raw.encode())==bank['export'])
    def quality(fit):
        return sum(x==y for x,y in zip(refit(raw,fit,goals),truth,strict=True))
    hits=quality(batch)
    late=quality(rows) if len(batch)<len(rows) else hits
    report=dict(hits=hits,late=late,pick=pool[0])
    if name not in SEARCH:
        return report
    tables=[decode(code) for code in pool]
    op,head,states=values(A,batch,tables)
    scores=all_hits(op,head,goals,truth)
    check(int(scores[0])==hits)
    classes={behavior(code,tuple(bits[:len(code)//A].tolist())) for code,bits in zip(pool,head,strict=True)}
    check(len(set(pool))==len(pool))
    report.update(classes=len(classes),full=len(pool),best=int(scores.max()),
                  winners=int((scores==64).sum()),pruned=bank['work']['pruned'],
                  tried=bank['work']['proposals'],invalid=bank['work']['invalid'])
    if name in CROSS:
        report['cross']={}
        lengths=np.array([len(k) for k in pool])
        for k in CROSS:
            # The primary choice uses original native ordering. Use a fixed
            # 12-decimal tolerance on the diagnostic vector reranking only.
            v=rerank(A,batch,tables,advantages[k])
            if k==name:
                check(v.max()-v[0]<1.e-11)
                ix=0
            else:
                ix=np.lexsort((lengths,-v.round(12)))[0]
            report['cross'][k]=int(scores[ix])
    return report


def result(law,i,cert,vote):
    h,rows,goals=draw('test-pair',law,i)
    truth=[h.ask(w) for w in goals]
    record=[]
    check(vote['law']==law and vote['index']==i)
    for j,n in enumerate((16,32)):
        row=json.loads((FOLDER/f'{law}-{i}-{n}.json').read_bytes())
        r=row['results']
        batch=rows[:n]
        check(r['input']==digest(canonical(batch)) and cert[j]==row['sha']==digest(canonical(r)))
        mask=np.array(r['mask'],bool)
        sig={k:(np.array(y),np.array(p),mask) for k,(y,p) in r['signals'].items()}
        err=pair_errors(sig,mask,batch,h)
        c=prepare(batch,sig)
        grades={k:grade(k,r['bank'][k],batch,rows,goals,truth,c) for k in ARMS}
        votes={}
        for k,v in vote['by'][j].items():
            pred=v if k=='mix' else v['pred']
            votes[k]=None if pred is None else sum(x==int(y) for x,y in zip(truth,pred,strict=True))
        record.append(dict(n=n,error=err,grades=grades,votes=votes,events=sum(len(w) for w,y in batch)))
    return dict(law=law,index=i,data=record)


def report(data):
    for k in ARMS:
        print(k,*[sum(x['data'][i]['grades'][k][field] for x in data)
                  for i,field in [(0,'hits'),(0,'late'),(1,'hits')]],
                [sum(x['data'][i]['grades'][k]['best'] for x in data) for i in (0,1)]
                if k in SEARCH else '',flush=True)
    print('mixture',[sum(x['data'][i]['votes']['mix'] or 0 for x in data) for i in (0,1)])
    for k in FRESH:
        print(k,[round(sum(x['data'][i]['error']['error'][k][j] for x in data)/
                       sum(x['data'][i]['error'][field] for x in data),5)
             for i in (0,1) for j,field in enumerate(['suffix','pairs'])],flush=True)


if __name__=='__main__':
    inputs=json.loads((ROOT/'selection.json').read_bytes())
    decisions=json.loads((ROOT/'votes.json').read_bytes())
    results=[]
    for (law,i),(kind,index,*cert),vote in zip(cases(),inputs,decisions,strict=True):
        check((law,i)==(kind,index))
        results.append(result(law,i,cert,vote))
        if i==31:
            print(law)
            report(results[-32:])
    commit_once(ROOT/'outcomes.json',canonical(results))
    print('all')
    report(results)
