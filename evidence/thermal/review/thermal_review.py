"""Independent mechanical and statistical checks of the eight-zone development records."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations,product
from pathlib import Path
from random import Random
import base64
import json
import lzma
import math
import numpy as np


KINDS=('mix','lag','keep','recode')
BUYERS=('fixed','passive','feedback')
COLUMNS=('exact','perfect','points','absolute')
ZONES=range(8)
OLD=[[i,i,0] for i in ZONES]
TRIPLES=np.asarray([[(p,q,d) for d in (0,1) for p in ZONES for q in ZONES
                     if i!=p and i!=q and p!=q] for i in ZONES],dtype=np.int16)
TRIPLES=TRIPLES.reshape(-1,3)
ROWS=np.repeat(np.arange(8),84)
ROUND=tuple(divmod(n,8)[0]+int(n%8>4 or (n%8==4 and (n//8)%2)) for n in range(-64,65))
LOOKUP=np.asarray(ROUND,dtype=np.int16)
NLL=np.log(6/np.array([6.,4.,1.]))


def check(cond,label):
    if not cond:
        raise ValueError(label)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(b):
    return sha256(b).hexdigest()


def sha(obj):
    return digest(canonical(obj))


def fingerprint(x,fmt='<f8'):
    return digest(np.asarray(x,dtype=fmt).tobytes(order='C'))


def match(a,b,label):
    if canonical(a)==canonical(b):
        return
    for k in sorted(set(a)|set(b)):
        if canonical(a.get(k))!=canonical(b.get(k)):
            raise ValueError((label,k,str(a.get(k))[:280],str(b.get(k))[:280]))
    raise ValueError(label)


def plain(x):
    return {k:v for k,v in x.items() if k!='cpu'}


def archive(h):
    path=Path(f'thermal/pilot-{h}.xz.b64')
    data=lzma.decompress(base64.b64decode(path.read_bytes().strip(),validate=True))
    return [json.loads(v) for v in data.splitlines()],digest(data)


def conditions(h):
    rng=Random(5234123+h)
    w=[i//2+1 for i in ZONES]
    rng.shuffle(w)
    mix=[]
    for i in ZONES:
        ab=rng.sample(list(range(i))+list(range(i+1,8)),2)
        mix.append(ab+[0])
    slow=set(rng.sample(range(8),3))
    lag=[[p,q,int(i in slow)] for i,(p,q,_) in enumerate(mix)]
    old,changed,moved=[rng.randrange(17)-8 for _ in range(3)]
    while old==moved:
        moved=rng.randrange(17)-8
    return w,dict(mix=(mix,changed),lag=(lag,changed),keep=(OLD,old),recode=(OLD,moved))


def disturbances(h,noisy):
    rng=Random('heat/noise/'+str(h))
    result=[]
    for _ in range(32):
        line=[]
        for t in ZONES:
            n=rng.getrandbits(4)
            line.append(sum((n>>j)&1 for j in range(4))-2 if noisy else 0)
        result.append(line)
    return result


def commands(h):
    def draw(name,count,length=8):
        r=Random('heat/control/'+str(h)+'/'+name)
        return [[[r.randrange(3)-1 for i in ZONES] for t in range(length)] for j in range(count)]
    first=draw('opening',8)
    first[0]=[[0]*8 for _ in range(7)]+[first[0][-1]]
    pulses=[1,1,1,0,-1,-1,0,0]
    fixed=[[[v*int(i==j) for j in ZONES] for v in pulses] for i in ZONES]
    offers=[draw(f'options/{j}',24) for j in ZONES]
    return [first,fixed,offers,draw('late',16)],draw('goals',128,16)


def simulate(graphs,weights,tapes):
    """Batch reset recurrences. Older and present temperatures occupy separate rows."""
    bank=np.asarray(graphs,dtype=np.int16)
    t=np.asarray(tapes,dtype=np.int16)
    n=len(bank)
    check(bank.shape==(n,8,3) and t.ndim==3 and t.shape[-1]==8,'shapes')
    p,q,d=bank.transpose(2,0,1)
    check(np.all((bank>=0)&(bank<8)) and np.max(d)<=1 and np.max(np.abs(t))<=1,'ranges')
    idx=np.arange(n)[:,None]
    primary=idx+n*d
    w=np.asarray(weights,dtype=np.int16)[None,:,None]
    state=np.zeros((2*n,8,len(t)),dtype=np.int16)
    response=[]
    for heat in 16*t.transpose(1,2,0):
        numerator=state[:n]*3+heat
        numerator+=2*state[primary,p]
        numerator+=state[idx,q]
        # Every lookup uses only pre-update values, including self feeds.
        state[n:]=state[:n]
        state[:n]=LOOKUP[numerator+64]
        response.append((state[:n]*w).sum(1,dtype=np.int16))
    return np.stack(response,axis=2)


def fitted_loss(delta,noisy):
    v=np.abs(delta.astype(np.int32))
    sq=np.square(v).sum(axis=(1,2))
    if noisy:
        unsupported=(v>2).any(axis=(1,2))
        near=NLL[v.clip(max=2)].sum(axis=(1,2))
        return np.where(unsupported,1_000_000+sq,near)
    return sq+1_000_000*(sq!=0)


class Trial:
    def __init__(self,paid,w,noisy):
        self.w=w
        self.noisy=noisy
        self.tapes=[x for x,y in paid]
        y=np.array([v for x,v in paid],dtype=np.int32)
        check(np.all(y[:,0]==y[0,0]),'rest offsets')
        self.y=y[:,1:]-y[:,0:1]
        self.size=0

    def test(self,graphs):
        self.size+=len(graphs)
        delta=simulate(graphs,self.w,self.tapes)-self.y
        return fitted_loss(delta,self.noisy),delta

    def costs(self):
        return dict(proposals=self.size,frames=self.size*self.y.size)


def singles(g,revert=False):
    n=680 if revert else 672
    choices=np.tile(g,(n,1,1))
    choices[np.arange(672),ROWS]=TRIPLES
    if revert:
        choices[672+np.arange(8),np.arange(8)]=OLD
    return choices


def walk(trial):
    current=np.asarray(OLD,dtype=np.int16)
    library=current
    baseline=float(trial.test([current])[0][0])
    events=[]
    record=dict(origin=baseline,last=baseline,steps=events,stop=baseline<1e6)
    if baseline<1e6:
        return current,library,[current],record
    for j in range(13):
        variants=singles(current,True)
        values,_=trial.test(variants)
        order=np.lexsort((np.arange(len(values)),values))
        i=int(order[0])
        best=float(values[i])
        events.append(dict(now=record['last'],score=best,index=i,choice=variants[i].tolist(),
                           costs=fingerprint(values)))
        if best>=record['last'] or j==12:
            break
        current=variants[i]
        record['last']=best
        if j==0:
            library=current
    diverse={current.tobytes():current}
    for j in order:
        diverse.setdefault(variants[j].tobytes(),variants[j])
        if len(diverse)==32:
            break
    return current,library,list(diverse.values()),record


def pairs(trial,g):
    baseline=float(trial.test([g])[0][0])
    variants=singles(g)
    costs,_=trial.test(variants)
    options=[]
    for zone in ZONES:
        relevant=[i for i in range(84*zone,84*(zone+1)) if not np.array_equal(TRIPLES[i],g[zone])]
        options.append(sorted(relevant,key=costs.__getitem__)[:4])
    edits=[(a,b) for l,r in combinations(options,2) for a in l for b in r]
    both=np.tile(g,(len(edits),1,1))
    for j,(u,v) in enumerate(edits):
        both[j,u//84]=TRIPLES[u]
        both[j,v//84]=TRIPLES[v]
    values,_=trial.test(both)
    i=int(values.argmin())
    improve=values<baseline
    rescue=improve & np.all(costs[np.asarray(edits)]>=baseline,axis=1)
    record=dict(origin=baseline,one=fingerprint(costs),options=options,edits=sha(edits),
                both=fingerprint(values),n=len(edits),improve=int(sum(improve)),
                rescue=int(sum(rescue)),best=i,chosen=bool(improve[i]),
                loss=min(baseline,float(values[i])))
    return (both[i] if improve[i] else g),record,variants,both,edits,rescue


def opportunity(trial,g,record,variants,both,edits,rescue):
    singles_used=sorted(set(x for pair in edits for x in pair))
    arms=np.vstack((g[None],variants[singles_used],both))
    delta=simulate(arms,trial.w,trial.tapes)-trial.y
    returns=-(np.sum(delta.astype(np.int64)**2,axis=(1,2))/trial.y.size)
    original=returns[0]
    by_opcode=dict(zip(singles_used,returns[1:]))
    joint=returns[1+len(singles_used):]
    gain=joint-original
    interaction=[]
    useful=[]
    for j,(a,b) in enumerate(edits):
        interaction.append(float(joint[j]-by_opcode[a]-by_opcode[b]+original))
        useful.append(joint[j]>original>=max(by_opcode[a],by_opcode[b]))
    picked=record['best']
    result=dict(gain=gain.tolist(),singles=returns[1:33].tolist(),old=float(original),
                interaction=interaction,frames=delta.size,selected=float(gain[picked])
                if record['chosen'] else 0.,joint=int(sum(useful)),best=float(gain.max()))
    counts=Counter(records=1,tested=len(edits),paid=int(rescue.sum()),later=result['joint'],
                   overlap=int(np.sum(rescue&np.asarray(useful))),
                   has_paid=int(rescue.any()),has_later=int(any(useful)),
                   any_gain=int(gain.max()>0),chosen=int(record['chosen']),
                   helped=int(result['selected']>0),hurt=int(result['selected']<0))
    return result,counts


def acquisition(data,paid,w,noisy,buyer,claimed):
    first,fixed,menus,late=data
    require_order=[cmd for cmd,_ in paid]
    check(len(paid)==32 and require_order[:8]==first and require_order[16:]==late,'input order')
    trial=Trial(paid[:8],w,noisy)
    _,_,bank,log=walk(trial)
    match(log,claimed['walk'],'opening descent')
    check(np.array_equal(bank,claimed['bank']),'initial alternatives')
    _,residual=trial.test(bank)
    match(trial.costs(),claimed['cost'],'opening cost')
    count=Counter(sessions=1)
    check(len(claimed['commits'])==8,'number of commitments')
    for j,(pool,commit) in enumerate(zip(menus,claimed['commits'])):
        offers={'fixed':[fixed[j]],'passive':pool[:1],'feedback':pool}[buyer]
        pred=simulate(bank,w,offers)
        cost=fitted_loss(residual,noisy)
        gap=cost-min(cost)
        mass=np.exp(-gap/max(1.,np.median(gap)))
        mass/=mass.sum()
        mean=np.einsum('i,ijk->jk',mass,pred)
        score=np.einsum('i,ijk->j',mass,(pred-mean)**2)
        index=int(score.argmax())
        item=dict(options=sha(offers),history=sha(paid[:j+8]),loss=cost.tolist(),
                  weights=mass.tolist(),scores=score.tolist(),pick=index,
                  word=offers[index],pred=fingerprint(pred,'<i2'))
        match(dict(item,seal=sha(item)),commit,('commitment',j))
        # Independent variance identity from two draws with replacement.
        two_draws=0.5*np.sum((pred[:,None].astype(float)-pred[None])**2*
                           (mass[:,None]*mass[None,:])[:,:,None,None],axis=(0,1,3))
        check(np.allclose(two_draws,score,rtol=1.e-12,atol=1.e-10),'weighted variance')
        cmd,y=paid[8+j]
        check(cmd==offers[index],'selected offer')
        delta=pred[:,index,:].astype(np.int32)-np.asarray(y[1:])+y[0]
        residual=np.column_stack((residual,delta[:,None,:]))
        count.update(questions=1,forecasts=len(bank)*len(offers),frames=pred.size,
                     offered=len(offers),noninitial=int(index>0),zero=int(np.max(two_draws)==0))
    check(count['frames']==claimed['frames'],'forecast cost')
    return count


def join_status(receipt):
    # stopped is a numeric reason. Code four means the refinement cap was reached.
    reason=receipt['stopped']
    check(reason in range(5) and receipt['complete']==int(not reason and not receipt['old_match']),
          'join termination')
    if reason==4:
        check(receipt['refinements']//64>=receipt['limit'],'refinement cap')
    return Counter(joins=1,join_stops=int(reason!=0),join_complete=receipt['complete'],
                   join_old=receipt['old_match'])


def check_optimizers(trial,selected,s):
    labels=list(selected)
    cost,delta=trial.test(list(selected.values()))
    match(dict(zip(labels,cost.tolist())),s['loss'],'selected costs')
    check(s['audit_frames']==delta.size,'audit frames')
    temper=s['tempered']
    err=np.abs(delta[labels.index('tempered')])
    graph=selected['tempered']
    if graph==OLD:
        family='old'
    else:
        check(all(i!=p and i!=q and p!=q for i,(p,q,d) in enumerate(graph)),'selected topology')
        delays=sum(edge[2] for edge in graph)
        check(delays in (0,3),'lag inventory')
        family='delayed' if delays else 'immediate'
    bad=int((err>(2 if trial.noisy else 0)).sum())
    one,two=int((err==1).sum()),int((err==2).sum())
    best=temper['best']
    statistics=dict(family=family,sse=int((err**2).sum()),ones=one,twos=two,violations=bad)
    match(statistics,{k:best[k] for k in statistics},'selected likelihood')
    if bad:
        check(best['log_likelihood'] is None and temper['support']==0,'fallback')
    else:
        if trial.noisy:
            probs=np.array([6.,4.,1.])/16
            ll=float(np.log(probs[err]).sum())
        else:
            ll=0.
        check(abs(best['log_likelihood']-ll)<1.e-9 and temper['support']>0,'supported likelihood')
    check(bool(bad)==bool(temper['fallback']) and not temper['complete'],'solver flags')
    sums=Counter()
    for q in temper['by_family'].values():
        check(q['simulations']==q['starts']+q['transfers']+q['profile_simulations']+
              q['proposals']-q['self'],'simulation count')
        sums.update(q)
    check(temper['simulations']==sums['simulations'] and temper['frames']==sums['simulations']*err.size
          and sums['proposals']==temper['proposals'] and sums['retained_support']==temper['support']
          and sums['distinct_support']==temper['support_seen'],'family totals')
    counts=Counter(solves=1,fallback=temper['fallback'],multiple=temper['support']>1,
                   archive_capped=temper['archive_capped'],profile_capped=temper['profile_capped'],
                   cycles_capped=temper['cycles_capped'])
    if not trial.noisy:
        receipt=s['join']
        check(receipt['count']==1 and receipt['selected']==0 and receipt['design_steps']==0,
              'singleton join')
        check(sha([selected['join']])==receipt['support'] and s['loss']['join']==0,
              'join response')
        check(bool(receipt['old_match'])==(selected['join']==OLD),'join shortcut')
        counts.update(join_status(receipt))
    return counts


def proposals(paid,w,noisy,path):
    counts=Counter()
    for n,key in ((16,'frozen'),(32,'rebuilt')):
        claim=path['solves'][str(n)]
        selected=path[key]
        methods={'start','greedy','pair','tempered','library'}
        if not noisy:
            methods.add('join')
        check(set(selected)==methods,'reconstruction set')
        trial=Trial(paid[:n],w,noisy)
        g,lib,_,route=walk(trial)
        match(route,claim['walk'],'steepest descent')
        result,record,one,both,edits,rescue=pairs(trial,g)
        match(record,claim['pair'],'joint edit')
        match(trial.costs(),claim['meter'],'local accounting')
        counts.update(local_proposals=trial.size,local_frames=trial.size*trial.y.size,
                      edit_trials=len(edits))
        local=dict(start=OLD,greedy=g.tolist(),pair=result.tolist(),library=lib.tolist())
        match(local,{a:selected[a] for a in local},'chosen edits')
        counts.update(check_optimizers(trial,selected,claim))
        if n==16:
            late=Trial(paid[n:],w,noisy)
            report,opportunities=opportunity(late,g,record,one,both,edits,rescue)
            match(report,plain(path['opportunity']),'later utility')
    return counts,opportunities


@lru_cache(8)
def heater(i):
    return tuple(16*((j//(3**i))%3-1) for j in range(3**8))


@lru_cache(128)
def lower(graph,w):
    """Independent D01 byte assembler for the specified network lowering."""
    cells=[0]*8
    nodes=[]
    memo={}
    delays={}
    def emit(op,*args):
        k=(op,*args)
        if k in memo and op!='write':
            return memo[k]
        j=len(nodes)
        memo[k]=j
        nodes.append(k)
        return j
    command=emit('input')
    current=[emit('read',i) for i in ZONES]
    y=emit('constant',0)
    for i,(p,q,d) in enumerate(graph):
        check(0<=p<8 and 0<=q<8 and d in (0,1),'link fields')
        source=current[p]
        if d:
            if p not in delays:
                j=len(cells)
                cells.append(0)
                delays[p]=emit('read',j)
                emit('write',j,source)
            source=delays[p]
        local=emit('affine',current[i],3,64)
        feed=emit('combine',emit('affine',source,2,0),current[q])
        rest=emit('combine',local,feed)
        address=emit('combine',rest,emit('gather',command,heater(i)))
        value=emit('gather',address,ROUND)
        emit('write',i,value)
        y=emit('combine',y,emit('affine',value,w[i],0))
    return canonical(dict(initial=cells,nodes=nodes,out=y))


def program(g,w):
    return lower(tuple(map(tuple,g)),tuple(w))


def run(raw,commands):
    obj=json.loads(raw)
    check(canonical(obj)==raw,'program round trip')
    state=obj['initial']
    code=obj['nodes']
    lookups={j:np.asarray(q[2],dtype=np.int32) for j,q in enumerate(code) if q[0]=='gather'}
    check(len(state)<=32 and len(code)<=256 and len(code)+sum(map(len,lookups.values()))<=65536,
          'instruction budget')
    values=[]
    for cmd in commands.T:
        future=state.copy()
        outputs=[]
        for j,(op,*args) in enumerate(code):
            if op=='input':
                result=cmd
            elif op=='constant':
                result=args[0]
            elif op=='read':
                result=state[args[0]]
            elif op=='write':
                future[args[0]]=outputs[args[1]]
                result=None
            elif op=='affine':
                result=outputs[args[0]]*args[1]+args[2]
            elif op=='combine':
                result=outputs[args[0]]+outputs[args[1]]
            elif op=='gather':
                x=outputs[args[0]]
                check(np.all((x>=0)&(x<len(lookups[j]))),'table bounds')
                result=lookups[j][x]
            else:
                raise ValueError(op)
            outputs.append(result)
        values.append(np.broadcast_to(outputs[obj['out']],(len(commands),)))
        state=future
    return np.stack(values,axis=1),len(code),len(state)


def score(g,w,b,words,tokens,y,cache):
    raw=program(g,w)
    name=digest(raw)
    if name not in cache:
        out,nodes,cells=run(raw,tokens)
        independent=simulate([g],w,words)[0]
        check(np.array_equal(independent,out),'D01 and recurrence')
        cache[name]=out,nodes,cells
    values,nodes,cells=cache[name]
    pred=values+b
    gap=np.abs(y-pred)
    return dict(hash=name,head=b,bytes=len(raw),nodes=nodes,cells=cells,
                exact=int((gap[:,-1]==0).sum()),perfect=int((gap.max(1)==0).sum()),
                points=int((gap==0).sum()),absolute=int(gap.sum()),pred=fingerprint(pred,'<i2'))


def verify(row,w,g,b,source,goals,noise):
    noisy=row['noisy']
    check((w,g,b)==(row['weights'],row['graph'],row['offset']),'assigned system')
    check(sha(source)==row['public'] and sha(noise)==row['error'],'public streams')
    work=Counter(cases=1)
    summaries={}
    opportunities={}
    check(set(row['paths'])==set(BUYERS),'buyers')
    for buyer in BUYERS:
        path=row['paths'][buyer]
        paid=path['paid']
        words=[x for x,y in paid]
        truth=simulate([g],w,words)[0]
        measured=np.array([v for x,v in paid])
        check(np.all(measured[:,0]==b) and np.array_equal(measured[:,1:],b+truth+np.asarray(noise)),
              'paid receipts')
        check(path['lock']==sha(path['frozen']),'freeze')
        exports={arm:digest(program(links,w)) for arm,links in path['frozen'].items()}
        match(exports,path['exports'],'byte commitments')
        work.update(acquisition(source,paid,w,noisy,buyer,path['session']))
        counts,opportunities[buyer]=proposals(paid,w,noisy,path)
        work.update(counts)
        work.update(resets=len(paid),commands=truth.size,scalar_inputs=8*truth.size,
                    measurements=measured.size)
        for horizon,part in ((16,'frozen'),(32,'rebuilt')):
            chosen=path[part]
            work['tempered_true_'+str(horizon)]+=int(chosen['tempered']==g)
            if not noisy:
                work['join_true_'+str(horizon)]+=int(chosen['join']==g)
    # Held goals and latent output are opened after all buyer checks.
    tokens=(np.asarray(goals)+1)@(3**np.arange(8))
    target=simulate([g],w,goals)[0]+b
    check(sha(list(zip(tokens.tolist(),target.tolist())))==row['goals'],'held set')
    for n in (16,32):
        cache={}
        fits=0
        for buyer in BUYERS:
            path=row['paths'][buyer]
            observed=path['paid'][:n]
            head=observed[0][1][0]
            check(all(y[0]==head for _,y in observed),'fit')
            graphs=dict(reference=g,**path['frozen'])
            if n==32:
                graphs.update({arm+'32':z for arm,z in path['rebuilt'].items() if arm!='start'})
            recorded=path['scores'][str(n)]
            check(set(recorded)==set(graphs),'grade membership')
            for arm,links in graphs.items():
                result=score(links,w,head,goals,tokens,target,cache)
                match(result,recorded[arm],('grade',row['group'],buyer,n,arm))
                if n==32 and arm in path['scores']['16']:
                    match(result,path['scores']['16'][arm],'frozen refit')
                if arm=='reference':
                    check(result['perfect']==128 and result['head']==b,'offset and reference')
                fits+=1
                summaries[buyer+'/'+str(n)+'/'+arm]=[result[j] for j in COLUMNS]
        bill=dict(fits=fits,programs=len(cache),frames=len(cache)*target.size)
        match(bill,{k:row['judge'][str(n)][k] for k in bill},'judge counts')
        work.update(fits=fits,programs=len(cache),vm_frames=bill['frames'],graded_tapes=128*fits)
    return work,summaries,opportunities


def aggregate(cases):
    counters={}
    results={}
    pairs={}
    overall=Counter()
    original=[]
    for h,k,noisy,row,sha_group in cases:
        w,assignments=conditions(h)
        g,b=assignments[k]
        data,goals=commands(h)
        eps=disturbances(h,noisy)
        check((h,k,noisy)==(row['group'],row['kind'],row['noisy']),'record key')
        check(type(row['noisy']) is bool,'condition')
        key=('noisy' if noisy else 'clean')+'/'+k
        counts,grades,op=verify(row,w,g,b,data,goals,eps)
        counters.setdefault(key,Counter()).update(counts)
        overall.update(counts)
        board=results.setdefault(key,{})
        for name,v in grades.items():
            board[name]=[a+b for a,b in zip(board.get(name,[0]*4),v)]
        for buyer,v in op.items():
            pairs.setdefault(key+'/'+buyer,Counter()).update(v)
        if not noisy and k=='mix':
            original.append(sha_group)
    check(overall['cases']==64 and overall['sessions']==192 and overall['solves']==384 and
          overall['fits']==3360 and len(original)==8,'coverage')
    return dict(archives=original,checks=overall,conditions=counters,columns=COLUMNS,
                grades=results,pairs=pairs)


def records():
    for h in range(8):
        data,source=archive(h)
        expected=list(product((False,True),KINDS))
        check(len(data)==8,'archive size')
        for (noisy,k),row in zip(expected,data,strict=True):
            if k=='lag':
                for buyer in BUYERS:
                    check(row['paths'][buyer]['paid'][0]==mix['paths'][buyer]['paid'][0],
                          'commissioning twin')
            if k=='mix':
                mix=row
            yield h,k,noisy,row,source


if __name__=='__main__':
    print(canonical(aggregate(records())).decode())
