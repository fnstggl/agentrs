"""Integer-matrix replay of the arm pilot. Reads archived records only."""
import base64
import json
import lzma
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import numpy as np


KINDS=('coupled','play','keep','recode')
BUYERS=('fixed','passive','feedback')
METHODS=('first','vote','library','beam','random')
AXES=(1,-1,2,-2,3,-3)
PAIRS=list(combinations(range(6),2))
OPTIONS=[(a,d,b) for a in AXES for d in PAIRS for b in range(2)] + [
         (a,(m,),b) for a in AXES for m in range(6) for b in range(2)]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(x):
    return sha256(x).hexdigest()


def tag(x):
    return digest(encode(x))


def packed(a):
    return digest(np.asarray(a,dtype='<i2').tobytes(order='C'))


def archive(h):
    raw=lzma.decompress(base64.b64decode(
        Path(f'armature/pilot-{h}.xz.b64').read_bytes().strip(),validate=True))
    cases=[json.loads(line) for line in raw.splitlines()]
    check([x['kind'] for x in cases]==list(KINDS),'case order')
    return cases,digest(raw)


def generate(h):
    rng=Random(6127351+h)
    def triple(limit):
        return [rng.randrange(-limit,limit+1) for _ in range(3)]
    def chain(mounts):
        result=[]
        exclude=0
        for motors in mounts:
            options=[a for a in sorted(AXES) if abs(a)!=exclude]
            axis=options[rng.randrange(len(options))]
            v=triple(4)
            while v==[0,0,0]:
                v=triple(4)
            result.append([axis,v,motors,0])
            exclude=abs(axis)
        return result
    old=chain([[m] for m in range(6)])
    ring=rng.sample(range(6),6)
    drives=[sorted(pair) for pair in zip(ring,ring[1:]+ring[:1])]
    rng.shuffle(drives)
    changed=chain(drives)
    loss=deepcopy(changed)
    for j in rng.sample(range(6),3):
        loss[j][-1]=1
    first,other,camera=triple(10),triple(10),triple(10)
    while camera==first:
        camera=triple(10)
    return old,[(changed,other),(loss,other),(old,first),(old,camera)]


def stimuli(h):
    def draw(name,n=32,k=6,m=12):
        stream=Random('arm-dev/'+str(h)+'/'+name)
        return [[stream.randrange(m) for _ in range(k)] for _ in range(n)]
    start=[[j]*6 for j in range(6)]+draw('positive',2,m=6)
    fixed=[[(j+i//2)%6+6*(i%2) for i in range(6)] for j in range(6)]
    fixed.extend([[j+6*((j+b)%2) for j in range(6)] for b in (0,1)])
    data=dict(start=start,fixed=fixed,options=[draw('buy/'+str(j)) for j in range(8)],
              late=draw('late',16),design=draw('design',k=12))
    goals=draw('goals',128,12)
    check(len(set(map(tuple,goals+data['design'])))==160,'disjoint motion sets')
    return data,goals


# Explicit rotations acting from the left on local column vectors.
TURN=np.array([[[1,0,0],[0,0,-1],[0,1,0]],
               [[0,0,1],[0,1,0],[-1,0,0]],
               [[0,-1,0],[1,0,0],[0,0,1]]],dtype=np.int64)
POWER=np.asarray([[np.linalg.matrix_power(axis,i) for i in range(4)] for axis in TURN])


def valid(g):
    check(len(g)==6,'chain size')
    for a,v,d,b in g:
        check(a in AXES and b in (0,1) and len(v)==3 and max(map(abs,v))<=4,'link')
        check(len(d) in (1,2) and d==sorted(set(d)) and 0<=d[0]<=d[-1]<6,'motors')
        check(all(type(x) is int for x in [a,b,*v,*d]),'integers')


class Motion:
    """Recover phases from the most recent nonzero command index. No host imports."""
    def __init__(self,tapes):
        cmd=np.asarray(tapes,dtype=np.int64)
        check(cmd.ndim==2 and np.all((cmd>=0)&(cmd<12)),'pulses')
        self.motor=cmd%6
        self.sign=np.where(cmd<6,1,-1)
        self.rotations={}

    def matrix(self,a,d,b):
        k=a,tuple(d),b
        if k not in self.rotations:
            mask=np.isin(self.motor,d)
            delta=self.sign*mask
            if b:
                hit=mask*np.arange(1,mask.shape[1]+1)
                # Shift the prefix maxima by one to avoid seeing the current pulse.
                prev=np.maximum.accumulate(np.pad(hit[:,:-1],((0,0),(1,0))),axis=1)
                prior=np.take_along_axis(np.pad(delta,((0,0),(1,0))),prev,axis=1)
                delta=np.where(prior*delta<0,0,delta)
            turns=np.pad(np.cumsum(delta,axis=1),((0,0),(1,0)))
            if a<0:
                turns=-turns
            self.rotations[k]=POWER[abs(a)-1,turns%4]
        return self.rotations[k]

    def points(self,g):
        valid(g)
        tip=np.zeros(3,dtype=np.int64)
        for a,v,d,b in g[::-1]:
            tip=(self.matrix(a,d,b)@(tip+v)[...,None])[...,0]
        return tip

    def relative(self,g):
        xyz=self.points(g)
        return xyz[:,1:]-xyz[:,:1]


def assemble(links):
    """Reconstruct the archived node order independently, including shared subexpressions."""
    valid(links)
    nodes=[]
    ids={}
    cells=[]
    def emit(op,*args):
        key=(op,*args)
        if key in ids and op!='write':
            return ids[key]
        i=len(nodes)
        ids[key]=i
        nodes.append(key)
        return i
    def register():
        idx=len(cells)
        cells.append(0)
        return idx,emit('read',idx)
    command=emit('input')
    zero=emit('constant',0)
    point=[zero]*3
    for axis,v,drives,play in reversed(links):
        lookup=tuple((1 if m<6 else -1)*int(m%6 in drives) for m in range(12))+(0,)
        amount=emit('gather',command,lookup)
        if play:
            cell,last=register()
            hold=emit('compare',amount,zero)
            update=emit('select',hold,last,amount)
            emit('write',cell,update)
            reversed_input=emit('compare',amount,emit('affine',last,-1,0))
            amount=emit('select',reversed_input,zero,amount)
        cell,state=register()
        shifted=emit('affine',emit('combine',state,amount),1,1)
        emit('write',cell,emit('gather',shifted,(3,0,1,2,3,0)))
        for col,length in enumerate(v):
            if length:
                point[col]=emit('affine',point[col],1,length)
        i=(abs(axis)-1)
        x,y=((i+1)%3,(i+2)%3) if axis>0 else ((i+2)%3,(i+1)%3)
        u,w=point[x],point[y]
        mu,mw=emit('affine',u,-1,0),emit('affine',w,-1,0)
        tests=[emit('compare',state,emit('constant',k)) for k in range(1,4)]
        for col,choices in ((x,(mw,mu,w)),(y,(u,mw,mu))):
            for cond,yes in reversed(list(zip(tests,choices))):
                point[col]=emit('select',cond,yes,point[col])
    x,y,z=point
    high=emit('combine',emit('affine',x,64,2080),y)
    result=emit('combine',emit('affine',high,64,32),z)
    check(len(nodes)<=171 and len(cells)<=12,'D01 bounds')
    return encode(dict(nodes=nodes,initial=cells,out=result))


def execute(raw,goals):
    """Interpret the recovered instruction bytes in parallel across independent tapes."""
    program=json.loads(raw)
    check(raw==encode(program),'canonical bytes')
    state=program['initial']
    tapes=np.asarray(goals,dtype=np.int64)
    words=np.pad(tapes,((0,0),(0,1)),constant_values=12)
    output=[]
    for command in words.T:
        values=[]
        later=state[:]
        for op,*a in program['nodes']:
            if op=='input':
                z=command
            elif op=='constant':
                z=a[0]
            elif op=='read':
                z=state[a[0]]
            elif op=='write':
                later[a[0]]=values[a[1]]
                z=None
            elif op=='affine':
                z=values[a[0]]*a[1]+a[2]
            elif op=='combine':
                z=values[a[0]]+values[a[1]]
            elif op=='compare':
                z=values[a[0]]==values[a[1]]
            elif op=='select':
                z=np.where(values[a[0]],values[a[1]],values[a[2]])
            elif op=='gather':
                k=values[a[0]]
                check(np.all((0<=k)&(k<len(a[1]))),'lookup')
                z=np.asarray(a[1])[k]
            else:
                raise ValueError(op)
            values.append(z)
        state=later
        output.append(np.broadcast_to(values[program['out']],(len(goals),)))
    high=np.stack(output,axis=1)
    xyz=high[:,:,None]//np.array([4096,64,1])%64-32
    check(np.abs(xyz).max()<=24,'encoded coordinate')
    return xyz


def goals_for(program,offset,words):
    machine=Motion(words)
    expected=machine.points(program)+offset
    return machine,expected,[[w,y] for w,y in zip(words,expected.tolist())]


def evaluate(g,rows,goal_words,goal,expected,cache):
    raw=assemble(g)
    name=digest(raw)
    if name not in cache:
        trajectory=goal.points(g)
        check(np.array_equal(execute(raw,goal_words),trajectory),'matrix vs program')
        cache[name]=(raw,trajectory)
    source,xyz=cache[name]
    check(source==raw,'byte equality')
    displacement=np.sum([v for _,v,_,_ in g],axis=0)
    rests=np.asarray([y[0] for _,y in rows])
    head=rests[0]-displacement
    check(np.all(rests-displacement==head) and np.all(xyz[:,0]==displacement),'rest')
    actual=xyz+head
    diff=actual-expected
    match=(diff==0).all(axis=-1)
    end=np.abs(diff[:,-1])
    return dict(hash=name,bytes=len(raw),head=head.tolist(),predictions=packed(actual),
                positions=int(match[:,1:].sum()),perfect=int(match.all(axis=1).sum()),
                exact=int(match[:,-1].sum()),correct=int((end<=1).all(axis=1).sum()),
                total_distance=int(end.max(axis=1).sum()))


def strip_cpu(d):
    return {k:v for k,v in d.items() if k!='cpu'}


def payment(rows):
    y=np.asarray([r[1] for r in rows])
    return Motion([r[0] for r in rows]),y[:,1:]-y[:,:1]


def verify_bank(info,old,observed,bank):
    motion,y=payment(observed)
    keep=np.array_equal(motion.relative(old),y)
    check(keep==info['keep'] and info['count']==len(bank) and tag(bank)==info['bank'],
          'candidate bank')
    for member in bank:
        check(np.array_equal(motion.relative(member),y),'incompatible member')
    slots=len(OPTIONS)+6+6*len(bank)*int(not keep)
    check(info['steps']==slots*len(observed)*6,'calibration work')
    work=info['join']
    if keep:
        check(bank==[old] and work==dict(capped=0,work=0),'old calibration')
    else:
        categories=('pair_trials','join_checks','axial_trials','offset_trials','orders',
                    'pulses','play_trials')
        check(sum(work.get(k,0) for k in categories)==work['work']<=work['limit']==500000,
              'join arithmetic')
        check(work['complete'] and not work['capped'] and work['accepted']==len(bank),
              'join status')


def acquisition(old,target,camera,buyer,data,path):
    paid=path['paid']
    order=[w for w,_ in paid]
    check(len(paid)==32 and order[:8]==data['start'] and order[16:]==data['late'],'paid schedule')
    matrices=Motion(order)
    check((matrices.points(target)+camera).tolist()==[y for _,y in paid],'paid trajectories')
    # Reconstruct the *recorded* prefix bank from a post-selection geometry witness.
    # This does not establish when or how that geometry was found.
    g=path['frozen']['first']
    if old==g:
        bank=[old]
    else:
        bank=[[[a,v,d,int(j in mask)] for j,(a,v,d,_) in enumerate(g)]
              for mask in [()]+list(combinations(range(6),3))]
    bill=path['session']
    verify_bank(bill['prefix'],old,paid[:8],bank)
    check(len(bill['commits'])==8,'purchase count')
    work=0
    count=Counter()
    for i,entry in enumerate(bill['commits']):
        offers=data['options'][i]
        words=offers if buyer=='feedback' else offers[:1] if buyer=='passive' else [data['fixed'][i]]
        motion=Motion(words)
        pred=np.stack([motion.relative(x) for x in bank])
        scores=[]
        for predictions in np.swapaxes(pred,0,1):
            rows=predictions.reshape(len(bank),18)
            scores.append(int(np.any(rows[:,None]!=rows[None,:],axis=2).sum()))
        pick=scores.index(max(scores))
        expected=dict(rows=tag(paid[:8+i]),bank=tag(bank),n=len(bank),words=tag(words),
                      scores=scores,pick=pick,word=words[pick],forecasts=packed(pred))
        check(entry==dict(expected,seal=tag(expected)),'forecast and commitment')
        check(order[i+8]==words[pick],'question choice')
        n=len(bank)
        work+=(len(OPTIONS)+6*n)*len(words)*6
        count.update(questions=1,forecasts=n*len(words),offers=len(words))
        report=np.asarray(paid[8+i][1])
        bank=[g for g,y in zip(bank,pred) if np.array_equal(y[pick],report[1:]-report[0])]
        check(bank,'empty buyer bank')
    check((len(bank),bill['n'],bill['bank'])==(1,1,tag(bank)) and bank[0]==g,'survivor')
    check(work==bill['steps'],'purchase work')
    # Diagnostic only. A constant rest translation cannot resolve two different
    # target outputs for the same old endpoint (including any matching prefixes).
    previous={}
    collision=False
    far=False
    for old_path,(_,new_path) in zip(matrices.points(old),paid):
        for v,y in zip(old_path,new_path):
            old_values=previous.setdefault(tuple(v),set())
            point=tuple(y)
            if point not in old_values:
                collision |= bool(old_values)
                far |= any(max(abs(x-z) for x,z in zip(point,p))>2 for p in old_values)
                old_values.add(point)
    count.update(collisions=int(collision),separated=int(far))
    return count


def direct_library(old):
    bank=[old]
    for j,(axis,v,motors,play) in enumerate(old):
        for a in AXES:
            if a!=axis:
                g=deepcopy(old)
                g[j][0]=a
                bank.append(g)
        for i in range(6):
            if i not in motors:
                g=deepcopy(old)
                g[j][2]=sorted([i]+motors)
                bank.append(g)
        g=deepcopy(old)
        g[j][-1]=1-play
        bank.append(g)
    return bank


@lru_cache(2048)
def extensions(prefix,allow_play):
    earlier=[OPTIONS[i] for i in prefix]
    used=[pair for a,pair,b in earlier]
    degrees=Counter(x for pair in used for x in pair)
    active=sum(b for a,d,b in earlier)
    previous=abs(earlier[-1][0]) if prefix else 0
    legal=set()
    for a,b in PAIRS:
        if degrees[a]==2 or degrees[b]==2 or (a,b) in used:
            continue
        connected={a}
        for _ in range(5):
            for u,v in used:
                if u in connected or v in connected:
                    connected.update((u,v))
        if b not in connected or len(prefix)==5:
            legal.add((a,b))
    return [i for i,(a,d,b) in enumerate(OPTIONS[:180])
            if abs(a)!=previous and d in legal and
            (active+b==0 or (allow_play and active+b<=3<=active+b+5-len(prefix)))]


def fit_tail(motion,path,y):
    # For every joint compute the two varying columns of the change in world basis.
    prior=np.eye(3,dtype=np.int64)
    columns=[]
    for code in path:
        a,d,b=OPTIONS[code]
        now=prior@motion.matrix(a,d,b)[:,1:]
        columns.extend((now-prior)[...,j].reshape(-1) for j in range(3) if j!=abs(a)-1)
        prior=now
    design=np.array(columns).T
    coefs=np.linalg.lstsq(design,y,rcond=1.e-8)[0]
    gap=design@coefs-y
    return coefs,float(gap@gap)


def integer_solution(path,values):
    # Optimize each of the three independent suffix-coordinate chains. Only
    # four grid steps in either direction can represent a legal link.
    grid=np.arange(-24,25)
    diff=grid[:,None]-grid[None,:]
    penalty=np.where(abs(diff)<=4,1.e-8*diff**2,np.inf)
    costs=np.full((49,3),np.inf)
    costs[24]=0
    choices=[]
    for j in range(5,-1,-1):
        score=costs[None,:,:]+penalty[:,:,None]
        choices.append(score.argmin(axis=1))
        costs=score.min(axis=1)
        cols=[i for i in range(3) if i!=abs(OPTIONS[path[j]][0])-1]
        costs[:,cols]+=(grid[:,None]-values[2*j:2*j+2])**2
    best=costs.argmin(axis=0)
    program=[]
    for code,next_point in zip(path,choices[::-1]):
        a,d,b=OPTIONS[code]
        rest=next_point[best,np.arange(3)]
        program.append([a,(best-rest).tolist(),list(d),b])
        best=rest
    check(np.all(best==24),'terminal suffix')
    return program


def beam_check(rows,record,g,motion,y,randomized):
    live=[()]
    proposals=0
    rng=np.random.default_rng(185192)
    allow_play=any(max(w)>=6 for w,_ in rows)
    leaf=[]
    for depth,stage in enumerate(record['levels'],1):
        candidates=[]
        options={p:extensions(p,allow_play) for p in live}
        proposals+=sum(map(len,options.values()))
        check(proposals==stage['tested'],'expansion work')
        live=[tuple(p) for p in stage['paths']]
        check(len(live)==len(set(live))==len(stage['residual'])==12,'level cardinality')
        if randomized:
            for p,indices in options.items():
                candidates.extend((s,p+(i,)) for s,i in zip(rng.random(len(indices)),indices))
            check(live==[p for s,p in sorted(candidates)[:12]],'random paths')
        for p,loss in zip(live,stage['residual']):
            check(len(p)==depth and p[-1] in options[p[:-1]],'legal path')
            values,error=fit_tail(motion,p,y.ravel())
            check(abs(error-loss)<1.e-4,'beam residual')
            if depth==6:
                links=integer_solution(p,values)
                e=int(((motion.relative(links)-y)**2).sum())
                leaf.append((e,p,links))
    check(len(leaf)==12 and record['slate']==tag([x[2] for x in leaf]),'leaf digest')
    e,p,winner=min(leaf,key=lambda x:x[:2])
    check((record['error'],record['choice'],g)==(e,list(p),winner),'projection winner')
    check(record['tested']==proposals and
          record['steps']==(len(OPTIONS)+proposals+12*len(leaf))*len(rows)*6,'beam cost')


def selection(old,rows,bank,info):
    check(set(bank)==set(METHODS),'arm membership')
    verify_bank(info,old,rows,[bank['first']])
    check(bank['first']==bank['vote'] and info['vote']==dict(i=0,steps=0),'singleton vote')
    if info['keep']:
        for name in METHODS[2:]:
            check(old==bank[name] and strip_cpu(info[name])==dict(steps=0),'base shortcut')
        return Counter(shortcuts=1)
    motion,y=payment(rows)
    library=direct_library(old)
    losses=[int(np.sum((motion.relative(g)-y)**2)) for g in library]
    pick=losses.index(min(losses))
    check(bank['library']==library[pick] and strip_cpu(info['library'])==dict(loss=losses,
          selected=pick,steps=(len(OPTIONS)+6*len(library))*6*len(rows)),'library selection')
    for name in ('beam','random'):
        beam_check(rows,info[name],bank[name],motion,y,name=='random')
    return Counter(searches=1,local_candidates=len(library),checked_paths=144,integer_leaves=24)


METRICS=('correct','exact','positions','perfect','total_distance')


def verify_case(row,old,target,camera,data,words):
    h,k=row['group'],row['kind']
    check((row['old'],row['target'],row['offset'])==(old,target,camera),'fixture')
    check(tag(data)==row['inputs'] and set(row['paths'])==set(BUYERS),'source')
    motion,expected,test=goals_for(target,camera,words)
    check(tag(test)==row['goals'],'evaluation targets')
    cache={}
    counts=Counter(cases=1,goals=len(words),goal_positions=int(np.prod(expected.shape[:2])))
    scores={}
    for buyer in BUYERS:
        path=row['paths'][buyer]
        rows=path['paid']
        counts.update(acquisition(old,target,camera,buyer,data,path))
        counts.update(tapes=len(rows),pulses=sum(len(w) for w,_ in rows),
                      readings=sum(len(y) for _,y in rows),buyers=1)
        frozen=path['frozen']
        check(tag(frozen)==path['lock'],'16-row lock')
        onset={a:assemble(g) for a,g in frozen.items()}
        emitted={'start':old,'reference':target,**frozen}
        scores[buyer]={}
        for n,source in ((16,'frozen'),(32,'rebuilt')):
            claims=path['scores'][str(n)]
            counts.update(selection(old,rows[:n],path[source],path['solves'][str(n)]))
            counts.update(solves=1,selected_programs=len(path[source]))
            if n==32:
                emitted.update({a+'32':g for a,g in path[source].items()})
                counts.update(identical_rebuilds=sum(assemble(g)==onset[a]
                               for a,g in path[source].items()))
            check(claims.keys()==emitted.keys(),'deployment set')
            for arm,g in emitted.items():
                result=evaluate(g,rows[:n],words,motion,expected,cache)
                check(result==claims[arm],('grade',h,k,buyer,n,arm,result,claims[arm]))
                if arm=='reference':
                    check(result['head']==camera and result['perfect']==128,'camera and reference')
                if n==32 and arm in path['scores']['16']:
                    check(result==path['scores']['16'][arm],'frozen predictions changed')
                    if arm in onset:
                        check(onset[arm]==assemble(g),'frozen bytes')
                scores[buyer][str(n)+'/'+arm]=[result[col] for col in METRICS]
                counts.update(fits=1,bytes=result['bytes'],graded_motions=len(words))
    work=dict(fits=counts['fits'],programs=len(cache),steps=len(cache)*sum(len(w)+1 for w in words))
    check(strip_cpu(row['judge'])==work,'judge meter')
    counts.update(cache_programs=len(cache),vm_steps=work['steps'],vm_tapes=len(cache)*len(words))
    return counts,scores


def audit():
    summary={}
    totals=Counter()
    kinds={k:Counter() for k in KINDS}
    raw=[]
    for h in range(8):
        records,sha=archive(h)
        raw.append(sha)
        old,cases=generate(h)
        data,words=stimuli(h)
        for buyer in BUYERS:
            positive=[r['paths'][buyer]['paid'][:8] for r in records[:2]]
            check(positive[0]==positive[1],'positive twin identity')
        for row,kind,(target,camera) in zip(records,KINDS,cases,strict=True):
            check(row['group']==h and row['kind']==kind,'case')
            work,scores=verify_case(row,old,target,camera,data,words)
            totals.update(work)
            kinds[kind].update(work)
            for buyer,s in scores.items():
                bucket=summary.setdefault(kind+'/'+buyer,{})
                for name,v in s.items():
                    bucket[name]=[x+y for x,y in zip(bucket.get(name,[0]*len(v)),v)]
    check(totals['cases']==32 and totals['fits']==1824,'coverage')
    return dict(sources=raw,checks=totals,counts=kinds,columns=METRICS,grades=summary)


if __name__=='__main__':
    print(encode(audit()).decode())
