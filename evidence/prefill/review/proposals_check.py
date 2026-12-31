"""Rebuild cold binding proposals first. Evaluate their sampled coverage separately."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import json
import sys
import numpy as np
from lab.prefill import build

ROOT = Path(sys.modules[build.__module__].__file__).resolve().parents[1]
BUYERS = ('fixed','cluster','information')
KINDS = ('keep','invert','route','last','total')
ARMS = ('local','random')
LINES = (6,0,0,6,0,0,0)
OPEN = [[1],[1,12]]
B = 128


def check(condition,section):
    if not condition:
        raise ValueError(section)


def encode(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(v):
    return sha256(v if isinstance(v,bytes) else encode(v)).hexdigest()


def same(a,b,section):
    check(encode(a)==encode(b),section)


def op(f,a,b):
    return (min(a,b),max(a,b),min(a+b,6),max(a-b,0),abs(a-b),(a+b)//2,6-abs(a-b))[f%7]


def trial(w):
    r = w[-1]-154
    check(w[0]==0 and 0<=r<21 and w[-2]==LINES[r%7] and 4<=len(w)<=6 and
          all(7<=b<154 for b in w[1:-2]),'probe')
    return r,[divmod(b-7,7) for b in w[1:-2]]


def loglinks(probes,target,total):
    """Integrate all legal subsets of distinct linked keys in each question."""
    links = np.zeros((21,21))
    p = 1/7
    for (r,words),want in zip(probes,target,strict=True):
        keys = list(dict.fromkeys(b for b,_ in words))
        a,b = {k:[] for k in keys},{k:[] for k in keys}
        for bits in product((0,1),repeat=len(keys)):
            member = dict(zip(keys,bits[::-1]))
            values = [v for k,v in words if member[k]]
            default = min(sum(values),6) if total else (values[-1] if values else 0)
            if op(r,LINES[r%7],default)!=want:
                continue
            prob = 1.
            for k in keys:
                prob *= p if member[k] else 1-p
            for k in keys:
                (a if member[k] else b)[k].append(prob)
        for k in keys:
            odds = (np.sum(a[k])/p+1.e-10)/(np.sum(b[k])/(1-p)+1.e-10)
            links[k,r] += max(-6.,min(6.,np.log(odds)))
    return np.clip(links,-10,10)


def affinity(links):
    # Ratio of one shared marginal to two independent marginals.
    marg = np.log((6+np.exp(links))/7).sum(axis=0)
    both = np.log((6+np.exp(links[:,:,None]+links[:,None,:]))/7).sum(axis=0)
    return both-(marg[:,None]+marg)


def group(rng,size,assoc):
    noise = rng.gumbel(size=(7,3,size,21))
    reader = np.full((size,21),-1,dtype=np.int8)
    rows = np.arange(size)
    for label,block in enumerate(noise):
        used = 0
        for draw in block:
            draw += used
            draw[reader!=-1] = -np.inf
            k = np.argmax(draw,axis=1)
            reader[rows,k] = label
            used = used+assoc[k]
    return reader


def assign(rng,reader,weight):
    n = len(reader)
    shared = reader[:,:,None]==np.arange(7)
    score = np.einsum('nrj,wr->nwj',shared,weight,optimize=False)
    score += rng.gumbel(size=score.shape)
    writer = score.argmax(2).astype(np.int8)
    count = (writer[:,:,None]==np.arange(7)).sum(1)
    repairs = int((count==0).sum())
    for label in range(7):
        holes = np.nonzero(count[:,label]==0)[0]
        if not len(holes):
            continue
        # Recompute costs and capacities on the current, possibly repaired, board.
        orig = writer[holes]
        delta = score[holes[:,None],np.arange(21),orig]-score[holes,:,label]
        delta[count[holes[:,None],orig]<2] = np.inf
        ix = delta.argmin(1)
        count[holes,writer[holes,ix]] -= 1
        writer[holes,ix] = label
        count[holes,label] += 1
    check(count.min()>=1 and (shared.sum(1)==3).all(),'legal slots')
    return writer,repairs


def ids(w,r):
    earliest = np.full((len(w),7),21,dtype=np.uint8)
    row = np.arange(len(w))[:,None]
    np.minimum.at(earliest,(row,r),np.arange(21))
    return earliest[row,np.concatenate([w,r],axis=1)]


def ratings(w,r,spec,total):
    """For every candidate read its own terminal slot along the timeline."""
    keys,values,read = spec
    slot = r[:,read]
    z = np.zeros_like(slot)
    for col,v in zip(keys,values,strict=True):
        hit = (w[:,col]==slot)&(col>=0)
        if total:
            z += hit*v
        else:
            np.copyto(z,np.broadcast_to(v,z.shape),where=hit)
    np.minimum(z,6,out=z)
    reverse = (read%7==3)|(read%7==6)
    z[:,reverse] = 6-z[:,reverse]
    z[:,read%7==5] //= 2
    return z


def pack(probes):
    depth = max(len(w) for _,w in probes)
    keys = np.full((depth,len(probes)),-1,dtype=np.int8)
    values = np.zeros_like(keys)
    for j,(_,ops) in enumerate(probes):
        keys[:len(ops),j],values[:len(ops),j] = zip(*ops)
    return keys,values,np.array([k for k,_ in probes])


def stage(probes,y,total,local,scores=None):
    target = np.array(y[2:])
    edge = loglinks(probes,target,total)
    weight = edge if local else np.zeros_like(edge)
    similar = affinity(weight)
    if scores is not None:
        weight,similar = scores
    rng = np.random.default_rng(16596350+int(total))
    rows = np.arange(B)
    incumbents = rows.copy()
    spec = pack(probes)
    seen,rounds,stack = set(),[],[]
    for step in range(9):
        if step==0:
            r = group(rng,B,similar)
        else:
            r = bank.copy()
            r[:32] = group(rng,32,similar)
            a,b = rng.integers(21,size=(2,64))
            for j,l,h in zip(range(32,96),a,b,strict=True):
                r[j,l],r[j,h] = r[j,h],r[j,l]
        w,repairs = assign(rng,r,weight)
        code = ids(w,r)
        old = len(seen)
        seen.update(map(bytes,code))
        duplicate = B+old-len(seen)
        pred = ratings(w,r,spec,total)
        loss = np.abs(pred-target).sum(1)
        tie = np.where(w[:,:,None]==r[:,None,:],edge,0.).reshape(B,441).sum(1)
        if step==0:
            take = np.ones(B,dtype=bool)
            bank,err,agr = r.copy(),loss.copy(),tie.copy()
        else:
            take = (rows<32)|(loss<err)|((loss==err)&(tie>agr))
            bank[take],err[take],agr[take] = r[take],loss[take],tie[take]
            incumbents[take] = step*B+rows[take]
        rounds.append(dict(choices=sha(code.tobytes()),price=sha(loss.astype('<i4').tobytes()),
                           fit=int((loss==0).sum()),accepted=int(take.sum()),repairs=repairs,
                           duplicate=duplicate,best=int(loss.min())))
        stack.append((w,r,loss,tie,pred,take))
    w,r,c,t,p,a = (np.concatenate(col) for col in zip(*stack,strict=True))
    final = np.zeros(len(w),dtype=bool)
    final[incumbents] = True
    check((c[incumbents]==err).all() and (r[incumbents]==bank).all(),'survival')
    index = min(range(len(c)),key=lambda i:(c[i],-t[i]))
    record = dict(rounds=rounds,paid=int(c[index]),tie=-float(t[index]),location=list(divmod(index,B)))
    return record,(w,r,c,t,p,a,final)


def replay(x,y,arm,scores=None):
    check(x[:2]==OPEN and len(x)==len(y) and y[0] in (1,5),'opening')
    reverse = y[0]==5
    need = [6-t if reverse else t for t in y]
    shift = next(j for j in range(7) if op(j,1,5)==need[1])
    probes = list(map(trial,x[2:]))
    base = sum(abs(op(j+shift,LINES[j%7],0)-v) for (j,_),v in zip(probes,need[2:],strict=True))
    data = dict(prefix=sha([x,y]),flag=reverse,shift=shift,flat=base,cost=base,history=[])
    if shift or not base:
        check(base==0,'flat')
        return ['flat',shift,[],[]],data,None
    banks=[]
    for total in (False,True):
        record,pool = stage(probes,need,total,arm=='local',scores)
        data['history'].append(record)
        banks.append(pool)
    w,r,loss,tie,z,accepted,final = (np.concatenate(v) for v in zip(*banks,strict=True))
    result = int(np.flatnonzero((loss==loss.min())&(tie==tie[loss==loss.min()].max()))[0])
    data['cost'] = int(loss[result])
    model = ['last' if result<9*B else 'total',0,w[result].tolist(),r[result].tolist()]
    code = np.concatenate([np.tile([[1,1]],(len(w),1)),z],axis=1)
    paid = np.stack([np.abs(v-y).sum(1) for v in (code,6-code)],axis=1)
    check((paid[:,int(reverse)]==loss).all(),'coded losses')
    head = paid[:,1]<paid[:,0]
    return model,data,(w,r,loss,tie,head,accepted,final,result)


def freeze(model):
    g = build(model)
    raw = g.dump().encode()
    return dict(model=model,sha=sha(raw),size=len(raw),nodes=len(g.ops),cells=len(g.initial))


def verify(root):
    stamp = json.loads((root/'buy'/BUYERS[0]/'key').read_bytes())
    for file in ('lab/bindings.py','lab/prefill.py','prefill/screen.py','prefill/plan.md'):
        same(stamp[file],sha((ROOT/file).read_bytes()),file)
    payload = {}
    totals = {arm:Counter() for arm in ARMS}
    seals = []
    for buyer in BUYERS:
        same(json.loads((root/'buy'/buyer/'key').read_bytes()),stamp,'buy sources')
        for g,k in product(range(16),KINDS):
            data,bill = json.loads((root/'buy'/buyer/f'{g}-{k}.json').read_bytes())
            lock = data['locks']
            tag = sha(lock)
            seals.append(tag)
            entries = {}
            for n,arm in product((16,32),ARMS):
                x,y = (data['tape'][f][:n] for f in ('x','y'))
                run = lock[str(n)]
                model,record,bank = replay(x,y,arm)
                key = f'{buyer} {g} {k} {n} {arm}'
                same(record,run['stats'][arm],key+' trace')
                same(record['prefix'],run['prefix'],key+' inputs')
                graph = freeze(model)
                same(graph,run['graphs'][arm],key+' winner')
                cpu,wall = bill[str(n)][arm]
                check(0<=cpu<1.e12 and 0<=wall<1.e12,'timer')
                entries[n,arm]=(graph,bank)
                stats=totals[arm]
                stats.update(fits=1,screened=int(bank is not None),zero=int(record['cost']==0),
                             flat=int(bank is None),seconds=cpu)
                for branch in record['history']:
                    for row in branch['rounds']:
                        stats.update(rounds=1,candidates=B,
                                     **{p:row[p] for p in ('accepted','repairs','fit','duplicate')})
            payload[buyer,g,k]=(tag,data['tape']['x'],data['tape']['y'],entries)
    for row in totals.values():
        row['seconds']=round(row['seconds'],6)
    return payload,dict(sources=sha(stamp),locks=sha(seals),stats=totals)


# Evaluation-only code. No answers for the fresh goals enter verify().
def material(g,k):
    rng=Random(16396350+g)
    while True:
        writers=[rng.randrange(7) for _ in range(21)]
        if len(set(writers))==7:
            break
    left=list(range(7))*3
    readers=[]
    while left:
        at=rng.randrange(len(left))
        readers.append(left[at])
        left[at]=left[-1]
        left.pop()
    flag=bool(rng.randrange(2))
    shift=rng.randrange(1,7)
    if k in ('last','total'):
        return [k,0,writers,readers],flag
    return ['flat',shift if k=='route' else 0,[],[]],flag if k=='route' else k=='invert'


def queries(g):
    rng=Random(16496350+g)
    expressions=[]
    for q in (5,7,9,10):
        for _ in range(32):
            w = [rng.randrange(7)]
            w.extend(7*rng.randrange(21)+7+rng.randrange(7) for _ in range(q))
            r=rng.randrange(21)
            expressions.append(w+[LINES[r%7],154+r])
    return expressions


def execute(model,words,flag=False):
    t,shift,w,r=model
    ans=[]
    for word in words:
        score=word[0]
        memory=[0]*7
        for item in word[1:]:
            if item<7:
                score=item
                continue
            if item<154:
                key,v=divmod(item-7,7)
                if t=='last':
                    memory[w[key]]=v
                elif t=='total':
                    memory[w[key]]=min(6,memory[w[key]]+v)
            else:
                key=item-154
                v=0 if t=='flat' else memory[r[key]]
            score=op(key+shift,score,v)
        ans.append(6-score if flag else score)
    return ans


def overlaps(model):
    return {(j,k) for j,v in enumerate(model[2]) for k,u in enumerate(model[3]) if u==v}


def grade(graph,x,y,tests,truth,device):
    model=graph['model']
    pred=execute(model,x)
    loss=[sum(abs((6-z if rev else z)-a) for z,a in zip(pred,y,strict=True)) for rev in (False,True)]
    flag=loss[1]<loss[0]
    ans=execute(model,tests,flag)
    err=[abs(a-b) for a,b in zip(ans,truth,strict=True)]
    target,proposed=overlaps(device),overlaps(model)
    return dict(sha=graph['sha'],flag=flag,paid=loss,answers=ans,hits=err.count(0),loss=sum(err),
                correct=len(target&proposed),extra=len(proposed-target),missing=len(target-proposed),
                mode=model[0]==device[0])


COLUMNS = ('selected','best_tied','best_paid','best_pool','best_accepted','best_final',
           'paid_cost','n_paid','n_tied','n_exact','n_flipped','correct_links','max_links','mode')


def coverage(bank,tests,truth,device,head,selected):
    if bank is None:
        # One flat candidate, including structural cases indistinguishable on the tape.
        return [selected['hits']]*6+[0,1,1,1,0,0,0,int(selected['mode'])]
    w,r,loss,tie,rev,accepted,final,index=bank
    spec=pack([(a[-1]-154,[divmod(b-7,7) for b in a[1:-2]]) for a in tests])
    pred=np.vstack([ratings(w[i:i+9*B],r[i:i+9*B],spec,i>0) for i in (0,9*B)])
    pred[rev]=6-pred[rev]
    same(pred[index].tolist(),selected['answers'],'proposal simulation')
    hit=(pred==truth).sum(1)
    keep=(loss==loss.min())
    exact_tie=keep&(tie==tie[keep].max())
    check(index==np.nonzero(exact_tie)[0][0],'final tie order')
    target=overlaps(device)
    link=np.zeros(len(w),dtype=np.int16)
    for j,k in target:
        link+=w[:,j]==r[:,k]
    check(link[index]==selected['correct'],'incidence')
    return list(map(int,(hit[index],hit[exact_tie].max(),hit[keep].max(),hit.max(),hit[accepted].max(),
                         hit[final].max(),loss.min(),keep.sum(),exact_tie.sum(),(loss==0).sum(),
                         (rev!=head).sum(),link[index],link.max(),selected['mode'])))


def evaluate(root,payload,receipt):
    records={}
    totals=Counter()
    for phase,buyer in product(('16','32'),BUYERS):
        same(sha(json.loads((root/phase/buyer/'key').read_bytes())),receipt['sources'],'grade key')
    for (buyer,g,k),(tag,x,y,entries) in payload.items():
        tests=queries(g)
        device,reverse=material(g,k)
        same(execute(device,x,reverse),y,'terminal replies')
        truth=execute(device,tests,reverse)
        for n in (16,32):
            row=json.loads((root/str(n)/buyer/f'{g}-{k}.json').read_bytes())[0]
            same([row['truth'],row['lock']],[sha(truth),tag],'fresh lock')
            for (when,arm),(frozen,bank) in entries.items():
                if when>n:
                    continue
                got=grade(frozen,x[:n],y[:n],tests,truth,device)
                same(got,row['scores'][arm+'-'+str(when)],'selected grade')
                totals.update(grade_records=1,grade_replies=len(truth))
                if when==n and k in ('last','total'):
                    metrics=coverage(bank,tests,truth,device,reverse,got)
                    key=f'{buyer}.{n}.{arm}.{k}'
                    records.setdefault(key,[]).append(metrics)
                    totals.update(counterfactual_pools=1,
                                  simulated_replies=len(truth)*(1 if bank is None else 18*B))
    return dict(receipt=receipt,totals=totals,columns=COLUMNS,by_group=records)


def run(root):
    payload,receipt=verify(root)
    return evaluate(root,payload,receipt)


if __name__=='__main__':
    print(encode(run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'prefill/.cache')).decode())
