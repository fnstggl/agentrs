"""Development replay of sensor calibration. Shared dependency is the C++ inverse."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import base64
import json
import lzma
import numpy as np

KINDS=('delay','smooth','keep','recode')
BUYERS=('fixed','passive','active')
ARMS=('library','beam','random','local','inverse','vote')
METRICS=('exact','perfect','frames','absolute')
VOCAB=tuple(product(range(1,5),range(4),range(4)))
COST=('extensions','interval_checks','pruned','solutions','stop','transition_images',
      'reach_images','reach_rows','impossible_classes','nodes','reserved','partial')


def require(ok,why):
    if not ok:
        raise ValueError(why)


def wire(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(b):
    return sha256(b).hexdigest()


def tag(obj):
    return sha(wire(obj))


def match(a,b,why):
    if wire(a)!=wire(b):
        fields=[k for k in sorted(set(a)|set(b)) if wire(a.get(k))!=wire(b.get(k))]
        k=fields[0]
        raise ValueError((why,k,str(a.get(k))[:320],str(b.get(k))[:320]))


def archive(h):
    raw=Path(f'cascade/pilot-{h}.xz.b64').read_bytes()
    content=lzma.decompress(base64.b64decode(raw.strip(),validate=True))
    records=list(map(json.loads,content.splitlines()))
    require([r['kind'] for r in records]==list(KINDS),'archive order')
    return records,sha(content)


def draw(h):
    r=Random(h+1830602)
    operations=list((0,2)*4)
    lag=[0]*3+[1]*2+[2]*3
    r.shuffle(operations)
    r.shuffle(lag)
    delay=[[r.randrange(1,5),m,op+r.randrange(2)] for op,m in zip(operations,lag)]
    smooth=[[c,(0,1,3)[m],op] for c,m,op in delay]
    old,offset,translation=[r.randrange(-8,9) for _ in range(3)]
    while old==translation:
        translation=r.randrange(-8,9)
    return [(delay,offset),(smooth,offset),([],old),([],translation)]


def stimuli(h):
    def sequence(part,size,frames=6):
        r=Random('sensor/development/'+str(h)+'/'+part)
        return [[[r.randrange(5)-2 for _ in range(5)] for _ in range(frames)] for _ in range(size)]
    initial=sequence('prefix',8)
    for row in initial[0][:-1]:
        row[1:]=[0]*4
    preset=[]
    for c in range(1,5):
        for pattern in ((0,2,0,-2,0,0),(2,2,2,0,0,-2)):
            tape=[[v,0,0,0,0] for v in (1,2,1,-1,-2,-1)]
            for row,q in zip(tape,pattern):
                row[c]=q
            preset.append(tape)
    offers=[sequence('menu'+str(i),32) for i in range(8)]
    design=sequence('design',64,12)
    goals=sequence('goals',128,12)
    require(len(set(map(wire,design+goals)))==192,'design and held motions')
    return [initial,preset,offers,sequence('late',16)],design,goals


def even(n,d):
    # Floor division handles negative inputs. Choose the upper integer at a tie
    # exactly when the lower one is odd.
    q,r=divmod(n,d)
    return q+((2*r>d)|((2*r==d)&((q%2)==1)))


def transform(op,u,v):
    signed=u if op in (0,2) else -u
    z=v+signed if op<2 else even(v*(8+signed),8)
    return max(-12,min(12,z))


OPS=tuple(tuple(transform(op,u,v) for v in range(-12,13) for u in range(-8,9))
          for op in range(4))
TABLE=np.asarray(OPS,dtype=np.int8).reshape(4,25,17).transpose(0,2,1)


def serialize(tokens):
    return [list(VOCAB[i]) for i in tokens]


def code(program):
    out=[]
    for c,m,op in program:
        require((c,m,op) in VOCAB and all(type(x) is int for x in (c,m,op)),'stage')
        out.append((c-1)*16+m*4+op)
    require(len(out)<=8,'stage budget')
    return tuple(out)


class Frames:
    def __init__(self,tapes):
        x=np.asarray(tapes,dtype=np.int32)
        self.shape=x.shape[:2]
        require(x.ndim==3 and x.shape[-1]==5 and np.abs(x).max()<=2,'record dimensions')
        self.inputs=((x+2)@np.array([1,5,25,125,625])).astype(np.int32)
        self.root=(x[...,0]*4).ravel()
        z=x[...,1:]*2
        prior=np.concatenate([z[:,:1]*0,z[:,:-1]],axis=1)
        avg=np.zeros_like(z)
        for j in range(1,z.shape[1]):
            avg[:,j]=even(avg[:,j-1]+prior[:,j],2)
        self.terms=np.stack((z,z-prior,prior,avg),axis=-1).reshape(-1,16)
        self.position=np.arange(self.root.size)
        ids=np.arange(64)
        maps=TABLE[ids[:,None]%4,self.terms[:,ids//4].T+8]
        self.maps=np.concatenate([maps,np.broadcast_to(np.arange(-12,13,dtype=np.int8),
                                (1,self.root.size,25))])
        self.bill=Counter(frames=self.root.size,entries=maps.size,steps=0,candidates=0)

    def paths(self,paths):
        width=max(map(len,paths))
        size=len(paths)
        self.bill.update(steps=width*size*len(self.root),candidates=size)
        padded=np.full((size,width),64,dtype=np.int16)
        for i,p in enumerate(paths):
            padded[i,:len(p)]=p
        state=np.broadcast_to(self.root,(size,len(self.root)))
        for op in padded.T:
            state=self.maps[op[:,None],self.position,state+12]
        return state.astype(np.int32)

    def predict(self,bank):
        ys=[self.paths([code(g) for g in bank[k:k+512]]) for k in range(0,len(bank),512)]
        return np.concatenate(ys).reshape(len(bank),*self.shape)

    def signals(self,g,b):
        out=self.predict([g])[0]+b
        return np.pad(out,((0,0),(1,0)),constant_values=b).tolist()


@lru_cache(5)
def decode_table(j):
    return tuple((i//(5**j)%5-2)*(4 if j==0 else 2) for i in range(3125))


@lru_cache(1024)
def assemble(tokens):
    # Reproduce instruction order and reuse of structurally equal expressions.
    nodes=[]
    memo={}
    cells={}
    def add(op,*args):
        k=(op,*args)
        if k in memo and op!='write':
            return memo[k]
        i=len(nodes)
        nodes.append(k)
        memo[k]=i
        return i
    x=add('input')
    v=add('gather',x,decode_table(0))
    for j in tokens:
        c,m,op=VOCAB[j]
        u=add('gather',x,decode_table(c))
        if m:
            key=(c,m==3)
            if key not in cells:
                i=len(cells)
                prior=add('read',i)
                cells[key]=prior
                nxt=u
                if m==3:
                    total=add('combine',prior,u)
                    index=add('affine',total,1,8)
                    nxt=add('gather',index,tuple(even(n,2) for n in range(-8,9)))
                add('write',i,nxt)
            previous=cells[key]
            u=add('combine',u,add('affine',previous,-1,0)) if m==1 else previous
        high=add('affine',v,17,212)
        index=add('combine',high,u)
        v=add('gather',index,OPS[op])
    return wire(dict(initial=[0]*len(cells),nodes=nodes,out=v))


def execute(raw,inputs):
    obj=json.loads(raw)
    require(wire(obj)==raw,'canonical program')
    state=obj['initial']
    result=[]
    lookups={i:np.asarray(op[2],dtype=np.int32)
             for i,op in enumerate(obj['nodes']) if op[0]=='gather'}
    require(len(state)<=32 and len(obj['nodes'])<=256 and
            sum(map(len,lookups.values()))+len(obj['nodes'])<=65536,'program budget')
    for sample in inputs.T:
        future=state.copy()
        values=[]
        for i,(op,*a) in enumerate(obj['nodes']):
            if op=='input':
                v=sample
            elif op=='read':
                v=state[a[0]]
            elif op=='write':
                future[a[0]]=values[a[1]]
                v=None
            elif op=='combine':
                v=values[a[0]]+values[a[1]]
            elif op=='affine':
                v=values[a[0]]*a[1]+a[2]
            elif op=='gather':
                address=values[a[0]]
                require(np.all((address>=0)&(address<len(lookups[i]))),'lookup bounds')
                v=lookups[i][address]
            else:
                raise ValueError(op)
            values.append(v)
        state=future
        result.append(values[obj['out']])
    return np.stack(result,axis=1),len(obj['nodes']),len(state)


def grade(program,head,trial,target,cache):
    raw=assemble(code(program))
    k=sha(raw)
    if k not in cache:
        computed,nodes,cells=execute(raw,trial.inputs)
        require(np.array_equal(computed,trial.predict([program])[0]),'compiled response')
        cache[k]=(computed,nodes,cells)
    out,nodes,cells=cache[k]
    pred=out+head
    err=np.abs(target-pred)
    return dict(hash=k,bytes=len(raw),head=head,nodes=nodes,cells=cells,
                exact=int((err[:,-1]==0).sum()),perfect=int((err.max(1)==0).sum()),
                frames=int((err==0).sum()),absolute=int(err.sum()),
                output=sha(np.asarray(pred+32,dtype=np.uint8).tobytes()))


def observed(rows):
    answers=np.asarray([y for x,y in rows],dtype=np.int32)
    require(np.all(answers[:,0]==answers[0,0]),'reset reading')
    return Frames([x for x,y in rows]),(answers[:,1:]-answers[:,:1]).ravel()


@lru_cache(64)
def backward(raw):
    # Deliberate shared dependency. Repack all features and counters here.
    from cascade.invert import _library
    data=np.frombuffer(raw,dtype=np.int8).reshape(-1,18).copy()
    result=np.empty((32768,8),dtype=np.uint8)
    stats=np.zeros(len(COST),dtype=np.int64)
    rc=_library().recover(len(data),data.ctypes.data,result.ctypes.data,len(result),
                          stats.ctypes.data,60_000_000)
    require(rc==0,'inverse call')
    counters=dict(zip(COST,map(int,stats)))
    return result[:counters['solutions']].copy(),counters


def inverse(rows):
    trial,y=observed(rows)
    payload=np.column_stack((trial.root+12,y+12,trial.terms)).astype(np.int8).tobytes()
    tokens,stats=backward(payload)
    control=bool(np.array_equal(trial.root,y))
    bank=[[]] if control else []
    if len(tokens):
        for line in tokens:
            path=serialize(line)
            modes=Counter(m for c,m,op in path)
            require(modes[0]==3 and modes[1]==2 and max(modes[2],modes[3])==3 and
                    sum(op>=2 for c,m,op in path)==4,'stage inventory')
            bank.append(path)
    info=dict(stats,control=int(control),complete=int(stats['stop']==0),capped=int(stats['stop']>0),
              survivors=len(bank),empty=int(not bank),limit=60_000_000,capacity=32768,
              work=stats['extensions']+stats['interval_checks'],signature=tag(bank))
    if bank:
        ys=trial.predict(bank).reshape(len(bank),-1)
        require(np.all(ys==y),'candidate inconsistent')
        info['check']=dict(trial.bill)
    return bank,info


def sse(ys,y):
    return ((ys.astype(np.int32)-y)**2).sum(axis=1)


def extend(trial,old):
    # Children of each prefix are ordered by increasing public stage number.
    operators=np.tile(np.arange(64),len(old))
    values=np.repeat(old,64,axis=0)
    trial.bill.update(steps=values.size,candidates=len(values))
    return trial.maps[operators[:,None],trial.position,values+12]


def library(trial,y):
    level=extend(trial,trial.root[None,:])
    next_level=extend(trial,level)
    trial.bill['candidates']+=1
    error=sse(np.vstack((trial.root,level,next_level)),y)
    i=int(error.argmin())
    selected=() if i==0 else (i-1,) if i<65 else divmod(i-65,64)
    return serialize(selected),dict(members=len(error),index=i,cost=int(error[i]),
                                    slate=sha(error.astype('<i4').tobytes()))


def search(trial,y,randomize):
    rng=np.random.default_rng(274322)
    level=[()]
    point=trial.root[None,:]
    stages=[]
    saved=[]
    for _ in range(8):
        out=extend(trial,point)
        loss=sse(out,y)
        ranks=rng.random(len(out)) if randomize else loss
        keep=np.lexsort((np.arange(len(out)),ranks))[:16]
        level=[level[i//64]+(int(i%64),) for i in keep]
        errors=loss[keep].tolist()
        stages.append(dict(error=errors,paths=level))
        saved.extend(zip(errors,level))
        point=out[keep]
    return sorted(saved,key=lambda item:item[0]),stages


def variants(p):
    seen={}
    for j in range(len(p)):
        less=p[:j]+p[j+1:]
        seen[less]=None
        for q in range(64):
            seen[p[:j]+(q,)+p[j+1:]]=None
        for pos in range(len(p)):
            seen[less[:pos]+(p[j],)+less[pos:]]=None
        for pos in range(j):
            seen[p[:pos]+(p[j],)+p[pos+1:j]+(p[pos],)+p[j+1:]]=None
    if len(p)<8:
        for j in range(len(p)+1):
            for q in range(64):
                seen[p[:j]+(q,)+p[j:]]=None
    seen.pop(p,None)
    return list(seen)


def forward(rows):
    trial,y=observed(rows)
    initial=int(((trial.root-y)**2).sum())
    info=dict(initial=initial)
    if initial==0:
        bank=[[]]
        graphs={m:[] for m in ARMS[:4]}
    else:
        selected,info['library']=library(trial,y)
        graphs=dict(library=selected)
        for arm in ('random','beam'):
            ordered,info[arm]=search(trial,y,arm=='random')
            graphs[arm]=serialize(ordered[0][1])
        seeds={}
        for cost,p in ordered:
            seeds.setdefault(tuple(sorted(p)),(cost,p))
        traces=[]
        finalists=[]
        for cost,p in list(seeds.values())[:4]:
            log=[(cost,p)]
            for _ in range(12):
                if cost==0:
                    break
                choices=variants(p)
                loss=sse(trial.paths(choices),y)
                j=int(loss.argmin())
                log.append((int(loss[j]),choices[j],len(choices)))
                if loss[j]>=cost:
                    break
                cost,p=int(loss[j]),choices[j]
            traces.append(log)
            finalists.append((cost,p))
        best=sorted(finalists+ordered,key=lambda pair:pair[0])
        unique=dict.fromkeys(p for _,p in best)
        bank=[serialize(p) for p in list(unique)[:16]]
        graphs['local']=bank[0]
        info.update(climb=traces,loss=best[0][0])
    info.update(work=dict(trial.bill),bank=tag(bank))
    return graphs,info


def no_clock(stats):
    return {k:v for k,v in stats.items() if k!='cpu'}


def focus(bank):
    require(0<len(bank)<=512,'this review covers uncapped nonempty pilot banks')
    return bank


def purchase(data,buyer,path):
    initial,fixed,options,late=data
    paid=path['paid']
    require(len(paid)==32 and [x for x,y in paid[:8]]==initial and
            [x for x,y in paid[16:]]==late,'starting and passive requests')
    session=path['session']
    bank,stats=inverse(paid[:8])
    match(stats,session['prefix'],'common support')
    cost=Counter()
    counters=Counter(questions=0,offers=0,forecasts=0)
    require(len(session['commits'])==8,'commit count')
    for j,claim in enumerate(session['commits']):
        words={'fixed':[fixed[j]],'passive':options[j][:1],'active':options[j]}[buyer]
        trial=Frames(words)
        pred=trial.predict(focus(bank))
        cost.update(trial.bill)
        split=[]
        for replies in pred.transpose(1,0,2):
            split.append(int(np.any(replies[:,None]!=replies[None],axis=-1).sum()))
        i=split.index(max(split))
        event=dict(prefix=tag(paid[:8+j]),bank=tag(bank),sample=tag(bank),
                   n=len(bank),menu=tag(words),scores=split,j=i,tape=words[i],
                   forecasts=sha(pred.astype(np.int8).tobytes()))
        match(dict(event,seal=tag(event)),claim,('forecast',j))
        counters.update(questions=1,offers=len(words),forecasts=len(bank)*len(words),
                        nonzero=int(max(split)>0),alternate=int(i!=0))
        actual,reply=paid[8+j]
        require(actual==words[i],'chosen tape')
        delta=np.asarray(reply[1:])-reply[0]
        bank=[g for g,y in zip(bank,pred[:,i,:]) if np.array_equal(y,delta)]
    require(tag(bank)==session['bank'] and len(bank)==session['count'],'support after purchases')
    match(cost,session['work'],'question work')
    return counters


def solve(rows,design,declared,claims):
    selected,stats=forward(rows)
    match(stats,no_clock(claims['forward']),'forward path')
    bank,info=inverse(rows)
    selected['inverse']=focus(bank)[0]
    choice=0
    if len(bank)>1:
        trial=Frames(design)
        terminals=trial.predict(bank)[:,:,-1]
        votes=np.count_nonzero(terminals[None]==terminals[:,None],axis=(1,2))
        choice=int(votes.argmax())
        info.update(design=dict(trial.bill),votes=votes.tolist())
    info.update(choice=choice,sample=tag(bank))
    selected['vote']=bank[choice]
    match(info,no_clock(claims['inverse']),'inverse fit')
    match(selected,declared,'selected programs')
    counts=Counter(solves=1,survivors=len(bank),plural=int(len(bank)>1),
                   capped=info['capped'],solver_candidates=stats['work']['candidates'],
                   solver_steps=stats['work']['steps'],inverse_work=info['work'])
    return counts,bank


def run_case(row,target,b,data,design,words):
    h,k=row['group'],row['kind']
    require((target,b)==(row['host'],row['head']),'law and offset')
    require(tag(data)==row['source'] and tag(design)==row['design'],'streams')
    require(set(row['paths'])==set(BUYERS),'buyers')
    check=Counter(cases=1)
    banks=[]
    scores={}
    for buyer in BUYERS:
        p=row['paths'][buyer]
        paid=p['paid']
        x=Frames([t for t,y in paid])
        require(x.signals(target,b)==[y for t,y in paid],'host transcript')
        require(tag(p['frozen'])==p['lock'],'frozen lock')
        check.update(purchase(data,buyer,p))
        check.update(paid=len(paid),readings=sum(len(y) for t,y in paid))
        for n,entry in ((16,'frozen'),(32,'rebuilt')):
            cost,bank=solve(paid[:n],design,p[entry],p['solves'][str(n)])
            require(target in bank,'true program retention')
            check.update(cost)
            banks.append((h,k,buyer,n,target,bank,p[entry]))
    # No descriptor of the held motions enters a solver.
    trial=Frames(words)
    truth=trial.signals(target,b)
    require(tag(list(zip(trial.inputs.tolist(),truth)))==row['goals'],'held target')
    y=np.asarray(truth)[:,1:]
    for n in (16,32):
        cache={}
        fits=0
        for buyer in BUYERS:
            p=row['paths'][buyer]
            header,reported=p['paid'][0][1][0],p['scores'][str(n)]
            require(all(v[0]==header for _,v in p['paid'][:n]),'head fit')
            deploy=dict(start=[],reference=target,**p['frozen'])
            if n==32:
                deploy.update({name+'32':g for name,g in p['rebuilt'].items()})
            require(set(reported)==set(deploy),'deployment coverage')
            for arm,g in deploy.items():
                result=grade(g,header,trial,y,cache)
                match(result,reported[arm],(h,k,buyer,n,arm))
                if arm=='reference':
                    require(result['perfect']==128 and result['head']==b,'reference')
                if n==32 and arm in p['scores']['16']:
                    match(result,p['scores']['16'][arm],'frozen deployment')
                scores[buyer+'/'+str(n)+'/'+arm]=[result[q] for q in METRICS]
                fits+=1
                check.update(graded_tapes=len(words),bytes=result['bytes'])
        counts=dict(fits=fits,programs=len(cache),steps=len(cache)*trial.root.size)
        recorded=row['judge'][str(n)]
        match(counts,{q:recorded[q] for q in counts},'judge counts')
        check.update(counts)
    return check,banks,scores


def run_cases():
    work=Counter()
    refs=[]
    records=[]
    report={}
    for h in range(8):
        data,design,words=stimuli(h)
        units,d=archive(h)
        refs.append(d)
        a,z=(row['paths']['fixed']['paid'][:8] for row in units[:2])
        require(a[0]==z[0],'initial twin equality')
        work.update(positive_prefix_differs=int(a!=z))
        for kind,row,(g,b) in zip(KINDS,units,draw(h),strict=True):
            require((h,kind)==(row['group'],row['kind']),'unit')
            done,banks,scores=run_case(row,g,b,data,design,words)
            work.update(done)
            records.extend(banks)
            for name,v in scores.items():
                slot=report.setdefault(kind,{})
                slot[name]=[a+b for a,b in zip(slot.get(name,[0]*4),v)]
    require(work['cases']==32 and work['solves']==192 and work['fits']==2112,'total units')
    return dict(sources=refs,checks=work,columns=METRICS,grades=report),records


def support():
    """Enumerate all six-sample paths of one side channel, then check closure."""
    histories=np.array(list(product((-4,-2,0,2,4),repeat=6)),dtype=int)
    avg=np.zeros(len(histories))
    for v in histories[:,:5].T:
        avg=np.rint((avg+v)*.5)
    tuples=set()
    for (r,z),a in zip(histories[:,-2:].tolist(),avg.astype(int).tolist()):
        tuples.add((z,z-r,r,a))
    for q in range(-4,5,2):
        require((q,q,0,0) in tuples,'initial feature')
        for z,d,r,a in tuples:
            require((q,q-z,z,even(z+a,2)) in tuples,'reachable closure')
    return sorted(tuples)


def project(bank,all_terms):
    # Project only onto components used by any program in this bank. Products
    # across channels are legal since the five sensor columns are independent.
    used={(c,m) for g in bank for c,m,op in g}
    val={}
    shape=[]
    for c in range(1,5):
        modes=[m for m in range(4) if (c,m) in used]
        distinct=sorted({tuple(x[m] for m in modes) for x in all_terms})
        shape.append(len(distinct))
        for j,m in enumerate(modes):
            layout=[1]*4
            layout[c-1]=len(distinct)
            val[c,m]=np.asarray([x[j] for x in distinct],dtype=np.int16).reshape(layout)
    return tuple(shape),val


def terminal(g,primary,feature):
    v=primary
    for c,m,op in g:
        side=feature[c,m]*(-1 if op%2 else 1)
        if op<2:
            v=v+side
        else:
            # All possible eighths and halves are exactly represented.
            v=np.rint(v*(8+side)*.125).astype(np.int16)
        v=np.clip(v,-12,12)
    return v


def partition(bank,all_terms):
    shape,features=project(bank,all_terms)
    # Refine a partition as each primary sample is added. Exact array
    # comparisons avoid assuming that equal syntax or dimensions are necessary.
    categories=[0]*len(bank)
    for main in (-8,-4,0,4,8):
        representatives=[]
        next_labels=[]
        for old,g in zip(categories,bank):
            outcome=np.broadcast_to(terminal(g,main,features),shape)
            index=next((i for i,(prior,v) in enumerate(representatives)
                        if prior==old and np.array_equal(v,outcome)),len(representatives))
            if index==len(representatives):
                representatives.append((old,outcome))
            next_labels.append(index)
        categories=next_labels
    return categories,5*int(np.prod(shape))


def prove(records):
    source=json.loads(Path('cascade/complete.json').read_text())
    proof={(x['group'],x['kind'],x['buyer'],x['n']):x for x in source['results']}
    require(len(proof)==len(source['results'])==len(records),'proof census')
    all_terms=support()
    require(len(all_terms)==125==source['reach'],'side tuples')
    memo={}
    checks=Counter()
    exceptions=[]
    for h,k,buyer,n,g,bank,selected in records:
        unit=proof[h,k,buyer,n]
        ref=tag([g,bank])
        require(unit['ref']==ref,'proof bank')
        if ref not in memo:
            obj=source['banks'][ref]
            labels,size=partition(bank,all_terms)
            require(labels==obj['labels'] and len(set(labels))==obj['classes'],'partition')
            correct=[a==labels[bank.index(g)] for a in labels]
            checks.update(banks=1,distinct_program_slots=len(bank),joint_tuples=size,
                          plural_behaviors=int(len(set(labels))>1))
            for candidate,item,expected in zip(bank,obj['evaluated'],correct,strict=True):
                require(item['equal']==expected,'full-domain status')
                if not expected:
                    tape=item['witness']
                    require(len(tape)==6,'witness tape')
                    trial=Frames([tape])
                    values=[]
                    for program in (g,candidate):
                        actual=trial.predict([program])[0]
                        vm,_,_=execute(assemble(code(program)),trial.inputs)
                        require(np.array_equal(actual,vm),'witness VM')
                        values.append(int(vm[0,-1]))
                    require(values==item['outputs'] and values[0]!=values[1],'witness outputs')
                    checks.update(witnesses=1)
            memo[ref]=correct
        flags={m:memo[ref][bank.index(selected[m])] for m in ('inverse','vote')}
        require(unit['correct']==flags,'selected equivalence')
        checks.update(solves=1,inverse=int(flags['inverse']),vote=int(flags['vote']))
        if not all(flags.values()):
            exceptions.append([h,k,buyer,n,flags])
    require(set(memo)==set(source['banks']),'proof coverage')
    return dict(checks=checks,exceptions=exceptions)


def audit():
    report,records=run_cases()
    report['semantic']=prove(records)
    return report


if __name__=='__main__':
    print(wire(audit()).decode())
