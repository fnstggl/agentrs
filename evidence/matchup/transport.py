"""Rebind unsigned slots to fresh roles and compare independent new choices."""
import base64
import json
import lzma
from pathlib import Path
from random import Random
import resource
import sys
from time import process_time,monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from .archive import read,HISTORIES
from .compile import encode
from . import host,opposition
from .experiment import cpu
from .held import grade
from .relay import recipient,transmit,unrestricted
from .question import sha

ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
CONDITIONS=('aligned','misleading')


def counterpart(h,k,side):
    key=f'handoff/recipient/{h}/{k}/{side}'
    rng=Random(key)
    names=rng.sample(range(8),8)
    if names==list(range(8)):
        names=names[1:]+names[:1]
    p=h if side=='aligned' else 400000+h
    roles=[edge[:3] for edge in host.draw(p)[k][0]]
    truth=[]
    for i,j,d in roles:
        i,j=names[i],names[j]
        if not d and i>j:
            i,j=j,i
        truth.append([i,j,d,rng.choice([-1,1])])
    a=host.stream(key,'first',1)[0][0]
    offers=[[a,a]]+host.stream(key,'eight',7,balanced=True)
    paid=[[u,v,host.answer(truth,1,u,v)] for u,v in offers]
    return key,truth,names,paid,canonical(sorted(roles))


def unit(source,rival,side):
    start,t=cpu(),monotonic()
    check(sha(rival)==source['rivals'])
    h,k=source['group'],source['kind']
    donor=source['data']['16']
    check(sha(donor)==source['lock'])
    a,b=donor['graphs']['rolling'],rival['cap']['16']['graphs']['compressed']
    draft=transmit(a)
    alternative=transmit(b)
    seal=digest(draft)
    key,truth,names,paid,privileged=counterpart(h,k,side)
    wrong=names[1:]+names[:1]
    schedule={'transfer':(names,draft),'delete':(names,b'[]'),'wrong':(wrong,draft),
              'restore':(names,bytes.fromhex(draft.hex())),'cold':(names,None),
              'posterior':(names,alternative)}
    graphs={'start':[]}
    stats={}
    for tag,(binding,wire) in schedule.items():
        tick=process_time()
        graphs[tag],info=recipient(paid,binding,wire)
        stats[tag]=dict(info,cpu=process_time()-tick)
    tick=process_time()
    graphs['full'],i=unrestricted(paid)
    stats['full']=dict(global_steps=i,cpu=process_time()-tick)
    check(digest(draft)==seal)
    check(graphs['transfer']==graphs['restore'] and graphs['delete']==graphs['cold'])
    lock=sha(graphs)
    # Privileged support runs after public exports, solely a diagnostic.
    tick=process_time()
    upper,note=recipient(paid,names,privileged)
    stats['support']=dict(note,cpu=process_time()-tick)
    check(sha(graphs)==lock)
    graphs.update(support=upper,reference=truth)
    exports=opposition.seal(graphs)
    requests=host.stream(key,'primary',512,10)+host.stream(key,'balanced',512,10,True)
    check(len({sha(v) for v in requests})==1024)
    test=[[encode(u,v),host.answer(truth,1,u,v)] for u,v in requests]
    score,bill=grade({8:(paid,graphs)},test)
    score=score['8']
    check(all(v['hash']==exports[tag] for tag,v in score.items()))
    check(score['reference']['iid']==score['reference']['equal']==512)
    check(score['transfer']==score['restore'] and score['delete']==score['cold'])
    return dict(group=h,kind=k,condition=side,names=names,truth=truth,
           wire=json.loads(draft),alternative=json.loads(alternative),seal=seal,source=source['lock'],
           competitor=rival['cap']['16']['exports']['compressed'],input=paid,lock=lock,graphs=graphs,
           exports=exports,stats=stats,judge=bill,test=sha(test),score=score,
           cpu=cpu()-start,wall=monotonic()-t,peak=resource.getrusage(0).ru_maxrss)


def run(i):
    check(i in HISTORIES)
    path=ROOT/f'transfer-{i}.xz.b64'
    stored=[]
    for donor,rival in zip(read('held',i),read('rivals',i),strict=True):
        h,k=donor['group'],donor['kind']
        if k not in ('same','handoff'):
            continue
        for side in CONDITIONS:
            p=TMP/f'transfer-{h}-{k}-{side}.json'
            if not p.exists():
                commit_once(p,canonical(unit(donor,rival,side)))
            r=json.loads(p.read_bytes())
            check((r['group'],r['kind'],r['condition'],r['source'])==(h,k,side,donor['lock']))
            stored.append(canonical(r)+b'\n')
    check(len(stored)==16)
    commit_once(path,base64.b64encode(lzma.compress(b''.join(stored)))+b'\n')
    print(i,len(stored),flush=True)


if __name__=='__main__':
    for i in sys.argv[1:]:
        run(int(i))
