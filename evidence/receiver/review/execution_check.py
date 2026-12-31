"""Reconstruct receiver executions, pending-state edits and retained ranks."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import json
import sys

import numpy as np

from receiver.review import grade_check as g, preflight_check as p, prefix_limit as bound
from receiver.review.preflight_check import check,sha,wire


BUYERS=('seek','toggle','fixed','entropy')
ARMS=('initial','hundred','thousand','live','single','blind','shuffled','answer','equal','random')
EDITS=('cut','sham','restored')
NETS=set(ARMS[:8])
ALL=(1<<32)-1


@lru_cache(8192)
def guard_mask(key):
    clauses=json.loads(key)
    if not clauses:
        return (0,)*8
    indices=[v for term in clauses for v in term[::2]]
    check(sorted(clauses)==clauses and len(clauses)==3 and len(set(indices))==6 and
          all(0<=i<j<8 and b in (0,1) and c in (0,1) for i,b,j,c in clauses),'pool guard')
    return tuple(sum(1<<p for p in range(32) if any(
        (p^v)&s==0 for s,v in compile_mask(key,q))) for q in range(8))


@lru_cache(256)
def compile_mask(key,q):
    # Across p, author and section compare to zero. The other three
    # proposal flags are fixed within this block.
    out=[]
    for i,b,j,c in json.loads(key):
        mask=want=0
        for index,bit in ((i,b),(j,c)):
            if index in (3,5,7):
                if (q>>(3-index//2)&1)!=bit:
                    break
            else:
                m=16>>index if index<2 else 1<<(3-index//2)
                mask|=m
                if bit^(index<2):
                    want|=m
        else:
            out.append((mask,want))
    return tuple(out)


@lru_cache(16384)
def semantics(raw):
    mode,a,d=json.loads(raw)
    check(mode in ('linear','route','latch','recheck') and
          bool(a)==bool(d)==(mode in ('latch','recheck')),'model')
    return mode,guard_mask(wire(a)),guard_mask(wire(d))


@lru_cache(32768)
def equivalent(candidate,reference):
    """Two local retry machines on one stale dot. Inspect all reachable status pairs."""
    m,a,d=semantics(candidate)
    n,b,e=semantics(reference)
    if a!=b or (m=='route')!=(n=='route'):
        return False,False
    full=True
    for yes,u,v in zip(a,d,e):
        no=ALL^yes
        allow1,allow2=(ALL if m=='latch' else u),(ALL if n=='latch' else v)
        # Both have refused a new stale dot. A bit in each pair denotes
        # pending rather than permanently consumed.
        todo=[(i,j,1) for i,j in ((0,1),(1,0),(1,1))
              if no & (u if i else ~u) & (v if j else ~v)]
        seen=set()
        for i,j,steps in todo:
            if (i,j) in seen:
                continue
            seen.add((i,j))
            left,right=allow1*i,allow2*j
            if yes & (left^right):
                if steps==1:
                    return False,False
                full=False
            # Same committed revision is attainable before a retry via a
            # child change. Only denied attempts preserve a pending dot.
            if i and j and no & left & ~right:
                todo.append((1,0,steps+1))
            if i and j and no & right & ~left:
                todo.append((0,1,steps+1))
    return True,full


def ranks(pool,reference):
    check(1<=len(pool)<=8 and len({wire(m) for _,m in pool})==len(pool) and
          sorted(pool,key=lambda row:(-row[0],row[1]))==pool,'recorded pool order')
    result=dict(exact=[],short=[],full=[])
    for index,(_,candidate) in enumerate(pool,1):
        short,full=equivalent(wire(candidate),wire(reference))
        if candidate==reference:
            result['exact'].append(index)
        if short:
            result['short'].append(index)
        if full:
            result['full'].append(index)
    return result


def edit_graph(raw,edit):
    check(edit in EDITS,'edit')
    tree=json.loads(raw)
    ops=tree['nodes']

    def child(i,op='select'):
        check(ops[i][0]==op,'data-flow shape')
        return ops[i][1:]
    # Follow the displayed output back through commit, open, readiness,
    # direct-child and pending checks to the uncommitted rejection branch.
    commit,_,_=child(tree['out'])
    update,yes=child(commit,'compare')
    _,decision,_=child(update)
    _,when_ready,status=child(decision)
    _,choice,stale=child(when_ready)
    pending_test,_,fresh=child(stale)
    target,one=child(pending_test,'compare')
    _,accepted,denial=child(fresh)
    eligibility,wait,dead=child(denial)
    lhs,rhs=child(eligibility,'compare')
    check(target==status and yes==choice==accepted and wait==one==rhs and
          [child(j,'constant') for j in (wait,yes,dead)]==[[1],[2],[3]],'status literals')
    if edit=='sham':
        at=eligibility
        ops[at]=['compare',rhs,lhs]
    else:
        at=denial
        ops[at]=['select',eligibility,dead,dead]
    changed=wire(tree)
    previous=json.loads(raw)
    check([j for j,(a,b) in enumerate(zip(previous['nodes'],ops,strict=True)) if a!=b]==[at],
          'single substitution')
    if edit=='restored':
        # Recover the original pending tag from the pending test, without
        # taking the selected instruction from the original byte array.
        inverse=json.loads(changed)
        inverse['nodes'][denial][2]=inverse['nodes'][pending_test][2]
        changed=wire(inverse)
        check(changed==raw,'restoration')
    return changed,at


@lru_cache(64)
def graph(model,edit):
    code,_,info,cost,a,d=p.machine(model)
    raw=wire(code)
    check(len(raw)==info['size'] and sha(raw)==info['sha'],'wire identity')
    at=None
    if edit and json.loads(model)[1]:
        raw,at=edit_graph(raw,edit)
        code,new_cost=p.program(raw)
        check(new_cost==cost,'resource change')
    tables={i:np.asarray(op[2],dtype=np.int64) for i,op in enumerate(code['nodes']) if op[0]=='gather'}
    return code,tables,a,d,at,len(raw),sha(raw)


@lru_cache(64)
def columns(words):
    # Ignore padding beyond each word. Its repeated last delivery remains
    # a legal event. Record each prediction at the exact terminal write.
    t=np.asarray([len(w)-1 for w in words])
    width=max(t)+1
    batch=np.array([w+(w[-1],)*(width-len(w)) for w in words],dtype=np.int64)
    return batch.T,t,np.arange(len(words))


@lru_cache(1024)
def responses(model,edit,words):
    code,tables,a,d,_,_,_=graph(model,edit)
    mode=json.loads(model)[0]
    cmds,end,rows=columns(words)
    cells=np.broadcast_to(np.array(code['initial'])[:,None],(10,len(rows))).copy()
    shadow=cells.copy()
    result=np.empty(len(rows),dtype=np.int64)
    for step,cmd in enumerate(cmds):
        after=cells.copy()
        data=[]
        for j,node in enumerate(code['nodes']):
            op=node[0]
            if op=='input':
                value=cmd
            elif op=='constant':
                value=node[1]
            elif op=='read':
                value=cells[node[1]]
            elif op=='write':
                after[node[1]]=data[node[2]]
                value=None
            elif op=='compare':
                value=data[node[1]]==data[node[2]]
            elif op=='combine':
                value=data[node[1]]+data[node[2]]
            elif op=='select':
                value=np.where(data[node[1]],data[node[2]],data[node[3]])
            elif op=='gather':
                index=data[node[1]]
                check(np.min(index)>=0 and np.max(index)<len(tables[j]),'table bounds')
                value=tables[j][index]
            elif op=='affine':
                value=data[node[1]]*node[2]+node[3]
            else:
                raise ValueError('unknown instruction')
            data.append(value)
        cells=after
        who,parent=np.divmod(cmd//64,7)
        meta=cmd//2%32
        status=shadow[3+who,rows]
        ready=(shadow[3+parent,rows]==2)&(status<2)
        approve=a[shadow[2],meta]
        retain=d[shadow[2],meta]
        retry=status==1
        commit=ready&((parent==shadow[0]) | (approve&(~retry | (mode=='latch') | retain)))
        wait=ready&~commit&np.where(retry, (mode=='latch')|retain, retain&(edit!='cut'))
        shadow[3+who,rows]=np.where(commit,2,np.where(wait,1,np.where(ready,3,status)))
        shadow[0,commit]=who[commit]
        shadow[1,commit]=(cmd[commit]&1)^((mode=='route')&((meta[commit]&2)==0))
        shadow[2,commit]=meta[commit]
        check(np.array_equal(shadow,cells) and np.array_equal(shadow[1],data[code['out']]),
              'graph state or display')
        done=end==step
        result[done]=shadow[1,done]
    return result.tolist()


def assess(key,edit,words,n,y,truth,focus):
    at,size,tag=graph(key,edit)[4:]
    pred=responses(key,edit,words)
    costs=[sum((r^f)!=z for r,z in zip(pred[:n],y[:n],strict=True)) for f in (0,1)]
    sign=costs.index(min(costs))
    out=[z^sign for z in pred[32:]]
    hit=[a==b for a,b in zip(out,truth,strict=True)]
    return dict(sha=tag,size=size,sign=sign,paid=costs,hits=sum(hit),
                focus=sum(hit[j] for j in focus),parts=[sum(hit[j:j+64]) for j in range(0,256,64)],
                answers=out),at


def witness(gid,k,x,y):
    a,d,t=bound.policy(gid)
    sign=int(k=='invert') if k in g.KINDS[:2] else t
    target,expected_sign=p.source(gid)[k]
    q=tuple(bound.goals(gid))
    check(expected_sign==sign and len(q)==256 and
          [bound.raw(k,a,d,w)^sign for w in x]==y,'reference or paid data')
    truth=[bound.raw(k,a,d,w)^sign for w in q]
    focus=[]
    if k in g.KINDS[3:]:
        alt='latch' if k=='recheck' else 'recheck'
        focus=[j for j,w in enumerate(q) if (bound.raw(alt,a,d,w)^sign)!=truth[j]]
    return target,sign,tuple(map(tuple,x))+q,truth,focus


def reproduce(gid,k,tape,data):
    x,y=tape['x'],tape['y']
    check(len(x)==len(y)==32 and x[:2]==g.OPEN and wire(p.charges(x))==wire(tape['bill']),'tape')
    check(set(data)=={f'{name}-{i}' for name in ARMS for i in (16,32)},'selections')
    target,sign,words,truth,focus=witness(gid,k,x,y)
    result={n:dict(prefix=sha([x[:n],y[:n]]),source=sha(data),truth=sha(truth),
                   split=len(focus),scores={}) for n in (16,32)}
    for label,rec in data.items():
        m=int(label.split('-')[1])
        model=rec['graph']['model']
        check(rec['prefix']==result[m]['prefix'] and rec['pool'][0][1]==model,'prefix or first choice')
        key=wire(model)
        check(wire(rec['graph'])==wire(dict(model=model,**p.machine(key)[2])),'model bytes')
        ranks_now=ranks(rec['pool'],target)
        for n in sorted({m,32}):
            scores=result[n]['scores']
            score,at=assess(key,'',words,n,y,truth,focus)
            check(at is None and score['sha']==rec['graph']['sha'],'deployment digest')
            if m==n:
                check(score['sign']==sign and min(score['paid'])==0,'construction fit')
            score.update(approval=model[1]==target[1],eligibility=model[2]==target[2],
                         law=model[0]==target[0],ranks=ranks_now)
            scores[label]=score
            if label!='live-16':
                continue
            for edit in EDITS:
                changed,ix=assess(key,edit,words,n,y,truth,focus)
                a,b=score['answers'],changed['answers']
                lost=sum(u==z!=v for u,z,v in zip(a,truth,b))
                gained=sum(u!=z==v for u,z,v in zip(a,truth,b))
                check(changed['hits']==score['hits']+gained-lost,'hit transition')
                if edit!='cut' or not model[1]:
                    check(a==b and score['paid']==changed['paid'] and not lost+gained,'control edit')
                if edit=='restored' or not model[1]:
                    check(score['sha']==changed['sha'],'rollback')
                changed.update(edit=ix,lost=lost,gained=gained)
                scores[edit+'-16']=changed
    return result


def stamp(root,b):
    home=Path(g.__file__).resolve().parents[2]
    key=g.load(root/'construct'/b/'key')
    check(set(key['nets'])==NETS and key['nets']['live']==key['files']['learned'],'training tags')
    for path,h in key['files'].items():
        if path!='learned':
            check(sha((home/path).read_bytes())==h,'source '+path)
    for path,h in g.load(root/'buy'/b/'key').items():
        check(key['files'][path]==h,'buy provenance')
    current=dict(earlier=key,deploy=sha((home/'receiver/deploy.py').read_bytes()))
    for n in (16,32):
        check(g.load(root/f'execute{n}'/b/'key')==current,'execution provenance')
    files={f'{i}-{k}.json' for i in range(16) for k in g.KINDS}
    for d in ('buy','construct','execute16','execute32'):
        check({f.name for f in (root/d/b).glob('*.json')}==files,'coverage '+d+'/'+b)
    return sha(current)


def match(actual,expected):
    check(wire(actual)==wire(expected),'execution mismatch')


def run(root):
    receipt=[]
    graph_locks={}
    totals=Counter()
    sources=set()
    report={}
    for b in BUYERS:
        hits=defaultdict(lambda:[0]*5)
        retention=defaultdict(Counter)
        impact=defaultdict(Counter)
        deltas=Counter()
        for gid in range(16):
            for i,k in enumerate(g.KINDS):
                f=f'{gid}-{k}.json'
                tape=g.load(root/'buy'/b/f)[0]['tape']
                data=g.load(root/'construct'/b/f)[0]
                out=reproduce(gid,k,tape,data)
                for label,z in data.items():
                    key=(z['prefix'],label)
                    check(graph_locks.setdefault(key,sha(z))==sha(z),'matched prefix')
                    totals['positions']+=len(z['pool'])
                    totals['locks']+=1
                    if i>=3:
                        r=out[int(label.split('-')[1])]['scores'][label]['ranks']
                        for typ,indices in r.items():
                            retention[label][typ]+=int(bool(indices))
                            retention[label][typ+'_first']+=int(1 in indices)
                for n,z in out.items():
                    actual=g.load(root/f'execute{n}'/b/f)[0]
                    match(actual,z)
                    receipt.append([b,gid,k,n,sha(tape),sha(data),sha(z)])
                    totals['grades']+=len(z['scores'])
                    for label,item in z['scores'].items():
                        hits[str(n)+'/'+label][i]+=item['hits']
                    live=z['scores']['live-16']
                    cut=z['scores']['cut-16']
                    if cut['edit'] is not None:
                        kk=impact[str(n)+'/'+k]
                        kk['applied']+=1
                        kk['sign_changes']+=int(live['sign']!=cut['sign'])
                        kk['lost']+=cut['lost']
                        kk['gained']+=cut['gained']
                        kk['changed']+=cut['lost']+cut['gained']
                        kk['focus_net_loss']+=live['focus']-cut['focus']
                        if n==16:
                            for edit in EDITS:
                                delta=z['scores'][edit+'-16']['size']-live['size']
                                deltas[edit+'_'+str(delta)]+=1
                    else:
                        totals['skipped']+=1
        sources.add(stamp(root,b))
        report[b]=dict(hits=hits,retained_structural=retention,cut=impact,byte_deltas=deltas)
    check(len(sources)==1 and len(receipt)==640 and totals['grades']==11520,'record count')
    return dict(stamp=sources.pop(),content=sha(receipt),cases=len(receipt)//2,counts=totals,
                unique_locks=len(graph_locks),order=g.KINDS,buyers=report)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,separators=(',',':')))
