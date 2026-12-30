"""All 128 prior recipient tasks. No interim model selection."""
import base64
import lzma
import json
import resource
import sys
from time import monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import reserve,host,opposition
from .archive import TMP,ROOT,HISTORIES,read
from .transport import counterpart
from .compile import encode
from .experiment import cpu
from .held import grade
from .question import sha
from .fit import configure


def send(researcher,source,previous):
    check(previous['group']==source['group'] and previous['kind']==source['kind'])
    wires,meta=reserve.transmit(source['paid'][:16],*researcher)
    wires.update(delete=b'[]',none=b'[]',wrong=wires['learned'],
            restore=bytes.fromhex(wires['learned'].hex()),
            old=canonical(previous['wire']),compressed=canonical(previous['alternative']))
    check(previous['seal']==digest(wires['old']))
    return dict(payload={k:json.loads(v) for k,v in wires.items()},meta=meta)


def unit(sender,previous):
    t,start=cpu(),monotonic()
    h,k,side=previous['group'],previous['kind'],previous['condition']
    raw={k:canonical(v) for k,v in sender['payload'].items()}
    key,truth,names,paid,_=counterpart(h,k,side)
    check((truth,names,paid)==(previous['truth'],previous['names'],previous['input']))
    check((raw['old'],raw['compressed'])==(canonical(previous['wire']),canonical(previous['alternative'])))
    graphs,detail=reserve.receive(raw,paid,names)
    lock=sha(graphs)
    exports=opposition.seal(graphs)
    tests=host.stream(key,'primary',512,10)+host.stream(key,'balanced',512,10,True)
    goals=[[encode(a,b),host.answer(truth,1,a,b)] for a,b in tests]
    check(sha(goals)==previous['test'])
    scores,bill=grade({8:(paid,graphs)},goals)
    score=scores['8']
    check(lock==sha(graphs))
    for k0,k1 in [('hard_old','transfer'),('hard_compressed','posterior'),('hard_delete','delete')]:
        check(score[k0]==previous['score'][k1])
    check(all(score[t]['hash']==s for t,s in exports.items()))
    for prefix in ['soft_','hard_']:
        check(score[prefix+'learned']==score[prefix+'restore'])
        check(score[prefix+'none']==score[prefix+'delete'])
    return dict(group=h,kind=k,condition=side,target=sha(previous),sender=sender,
            detail=detail,lock=lock,graphs=graphs,exports=exports,score=score,judge=bill,
            cpu=cpu()-t,wall=monotonic()-start,peak=resource.getrusage(0).ru_maxrss)


def run(i):
    check(i in HISTORIES)
    researcher=reserve.networks(i)
    sources={(r['group'],r['kind']):r for r in read('rivals',i)}
    data=[]
    for r in read('transfer',i):
        h,k,side=r['group'],r['kind'],r['condition']
        d=TMP/f'wire-{h}-{k}.json'
        if not d.exists():
            commit_once(d,canonical(send(researcher,sources[h,k],r)))
        sender=json.loads(d.read_bytes())
        check(sender['meta']['rows']==sha(sources[h,k]['paid'][:16]))
        p=TMP/f'uncertain-{h}-{k}-{side}.json'
        if not p.exists():
            commit_once(p,canonical(unit(sender,r)))
        a=json.loads(p.read_bytes())
        check(a['target']==sha(r) and a['sender']==sender and sha(a['graphs'])==a['lock'])
        data.append(canonical(a)+b'\n')
    check(len(data)==16)
    commit_once(ROOT/f'uncertain-{i}.xz.b64',base64.b64encode(lzma.compress(b''.join(data)))+b'\n')
    print(i,len(data),flush=True)


if __name__=='__main__':
    configure()
    for i in sys.argv[1:]:
        run(int(i))
