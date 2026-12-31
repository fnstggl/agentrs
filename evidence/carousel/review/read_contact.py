"""Local check of nominations from paid words, retained parents and practice states."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import gzip
import json
import numpy as np

PUBLIC=Path('carousel')
LOCAL=Path('work/.cache/carousel/training')
KINDS=('Keep','Code','Direct','Yield','Dwell')
DESIGNS=('plain','pulse','pairs','mixed','rival','single')
TRIALS=[(g,k) for g in range(1046400,1046408) for k in KINDS]
BASE=[[1,-1,1,-1,1,-1,0] for _ in range(6)]
LEVEL={'zero':0,'early':1,'middle':10,'learned':100,'exchange':100,
       'marginal':100,'identity':100}
ARMS=tuple(LEVEL)+('random','paid','none','stationary','cut','restore','sham')
# Edge zero is a dummy. Indices 1 and 2 are cancel and delay for movers 0 and 1.
EDGE=[(0,0,0)]+[(a,b,m) for a,b in combinations(range(6),2) for m in (1,2)]
OPTIONS=[(j,0) for j in range(31)]+[(a,b) for a,b in combinations(range(1,31),2)
                                   if EDGE[a][:2]!=EDGE[b][:2]]
U,V=np.array(OPTIONS).T
ALL=np.array(EDGE)[np.array(OPTIONS)]


def ensure(test,why):
    if not test:
        raise ValueError(why)


def canonical(a):
    return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(a):
    return sha256(a if isinstance(a,bytes) else canonical(a)).hexdigest()


def public(name):
    return json.loads(gzip.decompress((PUBLIC/(name+'.json.gz')).read_bytes()))


def data(name,design):
    v=public(name+'-'+design)
    ensure([(r['g'],r['k']) for r in v]==TRIALS,'roster')
    return v


def terms(bank):
    return digest({k:v.tobytes().hex() for k,v in bank.items()})


@lru_cache(None)
def history(h):
    source=public('practice-'+str(h))
    ensure(source['h']==h,'practice pairing')
    out={}
    for level in (0,1,10,100):
        blob=(LOCAL/str(h)/f'{level}.json').read_bytes()
        old=json.loads(blob)
        ensure((old['h'],old['b'])==(h,level),'checkpoint identity')
        ensure(digest(old['state'])==old['stat'],'checkpoint digest')
        if level:
            event=source['events'][level-1]
            ensure(event['stat']==old['stat'] and event['parameter']==old['parameter'],'public seal')
        if level==100:
            ensure(digest(blob)==source['end'],'final state')
        coeff={}
        for key in ('joint','single'):
            a=np.frombuffer(bytes.fromhex(old['state'][key]),'<f8').reshape(39,41)
            if not level:
                ensure(not np.any(a),'zero state')
            gram=a[:,:39]+np.eye(39)
            rhs=a[:,39:]
            w=np.linalg.solve(gram,rhs)
            ensure(np.max(np.abs(gram@w-rhs))<1e-7,'normal equations')
            coeff[key]=w
        seal=terms(coeff)
        ensure(seal==old['parameter']==source['params'][str(level)],'coefficient digest')
        out[level]=(coeff,seal)
    return out


def physical(rows,words,links=OPTIONS):
    """Compute all contact programs using incidence masks on proposals."""
    ids=np.asarray(links)
    edges=np.asarray(EDGE)[ids]
    phases=edges[:,:,2]
    # Mark each of the two movers for each active gate.
    incidence=np.zeros((len(ids),2,6),bool)
    cases=np.arange(len(ids))[:,None]
    for end in (0,1):
        incidence[cases,np.arange(2),edges[:,:,end]]=phases>0
    code=np.zeros((8,6),np.int16)
    code[1:]=np.array(rows).T
    commands=np.asarray(words)
    initial=np.arange(0,12,2,dtype=np.int16)
    loc=np.broadcast_to(initial,(len(ids),len(commands),6))
    hold=np.zeros_like(loc,bool)
    for c in commands[:,:-1].T:
        attempt=(loc+code[c]*(~hold))%13
        meet=attempt[cases, :, edges[:,:,0]]==attempt[cases, :, edges[:,:,1]]
        impact=meet[...,None]&incidence[:,:,None,:]
        stop=(impact&(phases==1)[:,:,None,None]).any(1)
        future=(impact&(phases==2)[:,:,None,None]).any(1)
        loc=np.where(stop,loc,attempt)
        hold=future&~hold
    return (((loc-commands[None,:,-1,None])%13)<4).sum(2,dtype=np.int8)


def refit(raw,y):
    n=len(raw)
    c=7*np.arange(n)[:,None]+(y-raw)%7
    tally=np.bincount(c.ravel(),minlength=7*n).reshape(n,7)
    head=tally.argmax(1).astype(np.int8)
    return head,(raw+head[:,None])%7


def features(a,y):
    n=len(y)
    f=np.empty((len(a),39))
    def rate(v):
        return np.count_nonzero(v,axis=1)/n
    ok=a==y
    fit=rate(ok)
    old=a[0]
    gain=fit-fit[0]
    f[:,0]=1
    f[:,1]=fit[0]
    f[:,2]=fit
    f[:,3]=gain
    d=abs(y-a)
    f[:,4]=np.minimum(d,7-d).sum(1)/n
    f[:,5]=rate(a!=old)
    f[:,6]=rate(ok&~ok[0])
    f[:,7]=rate(~ok&ok[0])
    ways=ALL[:,:,2]
    lengths=2*(ALL[:,:,1]-ALL[:,:,0])
    gap=np.minimum(lengths,13-lengths)/6
    f[:,8]=(ways==1).sum(1)
    f[:,9]=(ways==2).sum(1)
    f[:,10]=gap.sum(1)
    f[:,11]=(gap*(ways==2)).sum(1)
    f[:,12]=(V!=0)&(ways[:,0]==ways[:,1])
    f[:,13]=[bool(v and set(EDGE[u][:2])&set(EDGE[v][:2])) for u,v in OPTIONS]
    f[:,14]=np.minimum(gain[U],gain[V])
    f[:,15]=np.maximum(gain[U],gain[V])
    f[:,16]=gain[U]*gain[V]
    delta=a-old
    f[:,17]=rate((delta[U]!=0)&(delta[V]!=0))
    f[:,18]=rate((a!=a[U])&(a!=a[V]))
    f[:,19]=rate((delta-delta[U]-delta[V])%7)
    f[:,20]=gain-gain[U]-gain[V]
    for count in range(3):
        f[:,21+6*count:27+6*count]=f[:,[3,5,10,13,19,20]]*(f[:,9:10]==count)
    return f


def slate(rows,x,y):
    d=(y[0]-2)%7
    baseline=physical(BASE,x,[(0,0)])[0]
    discrepancy=abs((np.asarray(y)-d)%7-baseline)
    loss=int(discrepancy.sum()+4*np.count_nonzero(discrepancy))
    old=loss==0 and d<2
    bill=dict(base=loss,offset=d,direct=old,proposals=0 if old else len(OPTIONS))
    if old:
        ensure(rows==BASE,'old anchor')
        return bill,None
    raw=physical(rows,x)
    rotations,answers=refit(raw,y)
    f=features(answers,y)
    bill.update(feature=digest(f.tobytes()),rotation=digest(rotations.tobytes()),
                responses=digest(answers.tobytes()))
    return bill,f


def scores(history_data,f):
    result={'paid':(f[31:,3],None)}
    for level,(params,seal) in history_data.items():
        values=f@params['joint']
        tag={0:'zero',1:'early',10:'middle',100:'learned'}[level]
        result[tag]=(values[31:,0],seal)
        if level==100:
            singles=(f@params['single'])[:,0]
            result['marginal']=(singles[U[31:]]+singles[V[31:]],seal)
            result['exchange']=(values[31:,1],seal)
            result['identity']=result['learned']
    return result


def nominate(h,rows,x,y):
    design,f=slate(rows,x,y)
    info={'none':dict(index=0,proposals=0),'stationary':dict(fixed=True)}
    if f is None:
        info.update({a:dict(design,index=0) for a in (*LEVEL,'paid','random')})
    else:
        for a,(v,seal) in scores(history(h),f).items():
            rounded=np.round(v,12)
            index=int(31+rounded.argmax()) if rounded.max()>0 else 0
            q=dict(design,index=index,scores=digest(v.tobytes()))
            if seal is not None:
                q.update(parameter=seal,top=float(max(v)),positive=int(sum(rounded>0)))
            info[a]=q
        j=int(np.random.default_rng([18912,len(x)]).integers(420))
        info['random']=dict(design,index=31+j)
    for a in ('cut','sham','restore'):
        info[a]=info['learned']
    return info


@lru_cache(4096)
def serialize(schema,treatment='live'):
    """Independent hash-consed lowering for the two advertised program forms."""
    law,rows=json.loads(schema)
    sparse=isinstance(law,list)
    if sparse:
        ensure(tuple(law) in OPTIONS,'canonical pair')
        contacts=[EDGE[j] for j in law if j]
    else:
        ensure(law in (0,1,2),'anchor law')
        contacts=[(a,b,law) for b in range(1,6) for a in range(b)] if law else []
    ensure(len(rows)==6 and all(len(r)==7 and all(type(t) is int and -1<=t<=1 for t in r)
                                for r in rows),'rows')
    nodes=[]
    known={}
    def emit(*args):
        if args not in known or args[0]=='write':
            known[args]=len(nodes)
            nodes.append(list(args))
        return known[args]
    token=emit('input')
    cmd=emit('gather',token,tuple(range(8))*13)
    shift=emit('gather',token,tuple(13*p for p in range(13) for _ in range(8)))
    literals={v:emit('constant',v) for v in ((1,0) if sparse else (0,1))}
    off,on=literals[0],literals[1]
    delays=[]
    for a,b,t in contacts:
        for mover in (a,b):
            if t==2 and mover not in delays:
                delays.append(mover)
    initial=[2*i for i in range(6)]+[0]*len(delays)
    hold={i:6+j for j,i in enumerate(delays)}
    base=[emit('read',i) for i in range(6)]
    suggestion=[]
    def held(i):
        return emit('compare',emit('read',hold[i]),on)
    for i,steps in enumerate(rows):
        speed=emit('gather',cmd,(1,)+tuple(t+1 for t in steps))
        if i in hold:
            speed=emit('select',held(i),on,speed)
        new=emit('combine',base[i],speed)
        suggestion.append(emit('gather',new,tuple((p+12)%13 for p in range(15))))
    tests=[]
    decisions={}
    for a,b,t in contacts:
        q=emit('compare',suggestion[a],suggestion[b])
        tests.append(q)
        for i in (a,b):
            decisions[t,i]=emit('select',q,on,decisions.get((t,i),off))
    count=off
    inside=tuple(int((p-u)%13 in range(4)) for u in range(13) for p in range(13))
    for i,candidate in enumerate(suggestion):
        if (1,i) in decisions:
            abort=emit('compare',decisions[1,i],on)
            candidate=emit('select',abort,base[i],candidate)
        if i in hold:
            emit('write',hold[i],emit('select',held(i),off,decisions[2,i]))
        emit('write',i,candidate)
        count=emit('combine',count,emit('gather',emit('combine',candidate,shift),inside))
    selectors=[i for i,x in enumerate(nodes) if x[0]=='select' and x[1] in tests]
    if treatment=='cut':
        for i in selectors:
            nodes[i][2]=nodes[i][3]
    if treatment=='sham':
        for i in tests:
            nodes[i][1:]=reversed(nodes[i][1:])
    payload=canonical(dict(initial=initial,nodes=nodes,out=count))
    charge=len(nodes)+sum(len(t[2]) for t in nodes if t[0]=='gather')
    ensure(len(nodes)<=256 and len(initial)<=32 and charge<=65536 and len(payload)<=10**6,
           'program limits')
    result=dict(raw=payload.decode(),sha=digest(payload),cells=len(initial),nodes=len(nodes),
                charge=charge,bytes=len(payload))
    if treatment in ('cut','sham'):
        result.update(sites=tests,selectors=selectors)
    return result


def verify_graph(m,spec,arm):
    ensure(canonical(arm['spec'])==canonical(spec),'semantic choice')
    expected=serialize(canonical(spec),m if m in ('cut','sham') else 'live')
    for field,value in expected.items():
        ensure(arm[field]==value,f'graph {m} {field}')


def cost(*parts):
    for p in parts:
        ensure(set(p)=={'cpu','wall','kib'} and all(np.isfinite(z) and z>=0
                for z in p.values()),'billing')
    return dict(cpu=sum(p['cpu'] for p in parts),wall=sum(p['wall'] for p in parts),
                kib=max(p['kib'] for p in parts))


def valid(part):
    cost(part)
    return part['cpu']<=5 and part['kib']<=524288


def confirm(tape,parents,releases):
    x=tape['x']
    y=tape['y']
    sha=digest([x,y])
    ensure(sha==tape['sha']==parents['sha']==releases['sha'],'tape identity')
    ensure(tape['ok']==valid(tape['cost']) and len(x)==len(y)==32,'acquisition')
    ensure(x[:2]==[[0]*5+[p] for p in (0,9)] and
           all(len(w)==6 and all(type(c) is int and 0<=c<8 for c in w[:5]) and
               type(w[-1]) is int and 0<=w[-1]<13 for w in x),'input')
    ensure([digest([x[:i],y[:i],w]) for i,w in enumerate(x)]==tape['seals'],'prefix seals')
    ensure([tape[k] for k in ('moves','resets','broadcasts','sites','replies','extra_moves')]
           ==[256,32,160,32,32,0],'orders')
    h=tape['g']-1046400
    allarms=releases['arms']
    ensure(set(allarms)=={m+s for m in ARMS for s in ('','-cold')} and
           releases['audit']=='learned','arm inventory')
    records=[]
    for n,tag in ((16,''),(32,'-cold')):
        prefix=digest([x[:n],y[:n]])
        parent=parents['arms']['medoid'+tag]
        ensure(parent['prefix']==prefix and parent['spec']==parent['work']['medoid'],'provenance')
        verify_graph('parent',parent['spec'],parent)
        rows=parent['spec'][1]
        work=nominate(h,rows,x[:n],y[:n])
        released={m:allarms[m+tag] for m in ARMS}
        for m,item in released.items():
            ensure(item['prefix']==prefix,'paid prefix')
            ensure(canonical(work[m])==canonical(item['work']),f'choice {m}')
            if m=='stationary':
                verify_graph(m,[0,[[0]*7]*6],item)
                cost(item['cost'])
                continue
            spec=[list(OPTIONS[work[m]['index']]),rows]
            verify_graph(m,spec,item)
            if m in ('cut','sham','restore'):
                v=released['learned']['cost']
                cost(item['cost'])
                ensure(all(item['cost'][k]>=v[k] for k in v),'intervention overhead')
                if m!='restore':
                    ensure(item['selection']==released['learned']['selection'] and
                           item['shared']==released['learned']['shared'] and
                           item['upstream']==parent['sha'],'parent charge')
                else:
                    ensure(item['raw']==released['learned']['raw'],'restore identity')
                continue
            bills=[parent['cost']]
            ensure(item['upstream']==parent['sha'],'anchor')
            if m!='none':
                if m!='identity':
                    ensure(item['shared']==released['learned']['shared'],'reused nomination cost')
                bills.append(item['shared'])
            bills.append(item['selection'])
            ensure(item['cost']==cost(*bills),'cost sum')
        ensure(released['learned']['raw']==released['identity']['raw'],'replay')
        records.append(work)
    return records


def sessions(raw,words):
    """Independent batched interpreter for this exact, already verified opcode subset."""
    program=json.loads(raw)
    ops=program['nodes']
    for node in ops:
        if node[0]=='gather':
            node[2]=np.array(node[2],dtype=np.int32)
    last=np.asarray([len(w)-2 for w in words])
    tape=np.zeros((last.max()+1,len(words)),np.int32)
    for j,w in enumerate(words):
        tape[:last[j]+1,j]=w[:-1]
        tape[last[j],j]+=8*w[-1]
    registers=program['initial']
    final=np.empty(len(words),np.int32)
    for t,tokens in enumerate(tape):
        stack=[]
        next_values=registers.copy()
        for node in ops:
            op=node[0]
            if op=='input':
                r=tokens
            elif op=='read':
                r=registers[node[1]]
            elif op=='constant':
                r=node[1]
            elif op=='write':
                next_values[node[1]]=stack[node[2]]
                r=None
            elif op=='gather':
                r=node[2][stack[node[1]]]
            elif op=='compare':
                r=stack[node[1]]==stack[node[2]]
            elif op=='select':
                r=np.where(stack[node[1]],stack[node[2]],stack[node[3]])
            elif op=='combine':
                r=stack[node[1]]+stack[node[2]]
            else:
                raise ValueError('unexpected instruction')
            stack.append(r)
        registers=next_values
        done=last==t
        final[done]=stack[program['out']][done]
    ensure(final.min()>=0 and final.max()<=6,'integer result')
    return final


def instrument(t):
    if t['k'] in KINDS[:2]:
        mode,rows,shift=0,BASE,int(t['k']=='Code')
    else:
        r=np.random.default_rng(t['g'])
        mode=KINDS.index(t['k'])-2
        rows=r.integers(-1,2,(6,7))
        shift=int(r.integers(7))
    move=np.column_stack((np.zeros(6,int),rows))
    def reply(orders):
        a=np.asarray(orders)
        pos=np.tile(np.arange(0,12,2),(len(a),1))
        locked=np.zeros_like(pos,bool)
        for key in a[:,:-1].T:
            nxt=(pos+move[:,key].T*(~locked))%13
            plural=((nxt[:,:,None]==nxt[:,None,:]).sum(1)>1)
            pos=np.where( (mode==1)&plural,pos,nxt)
            locked=(mode==2)&plural&~locked
        return ((((pos-a[:,-1:])%13<4).sum(1)+shift)%7).tolist()
    ensure(reply(t['x'])==t['y'],'public answers')
    gen=np.random.default_rng([531274,t['g']])
    tests=[]
    for m in (8,11):
        words=np.column_stack((gen.integers(8,size=(128,m)),gen.integers(13,size=128))).tolist()
        tests.append([words,reply(words)])
    return tests


def judge(t,artifacts,receipt):
    ensure(receipt['sha']==t['sha'] and not receipt['extras'],'grade anchor')
    ensure(set(receipt['arms'])==set(artifacts),'graded inventory')
    tests=instrument(t)
    ensure(digest(tests)==receipt['goals'],'independent goals')
    orders=t['x']+tests[0][0]+tests[1][0]
    truth=np.array(tests[0][1]+tests[1][1])
    cache={}
    result={stage:{} for stage in ('16','frozen','cold')}
    for key,arm in artifacts.items():
        if arm['sha'] not in cache:
            cache[arm['sha']]=sessions(arm['raw'],orders)
        values=cache[arm['sha']]
        scores=receipt['arms'][key]
        cold=key.endswith('-cold')
        name=key.removesuffix('-cold')
        ensure(set(scores)==({'32'} if cold else {'16','32'}),'grade prefixes')
        for cap,grade in scores.items():
            n=int(cap)
            matches=np.bincount((t['y'][:n]-values[:n])%7,minlength=7).tolist()
            shift=matches.index(max(matches))
            pred=(values[32:]+shift)%7
            right=(pred==truth).reshape(2,128).sum(1).tolist()
            valid_score=valid(cost(arm['cost'],grade['fee'])) and t['ok']
            cost(grade['execution'])
            q=sum(right)/256 if valid_score else 0.
            expected=dict(artifact=arm['sha'],prefix=digest([t['x'][:n],t['y'][:n]]),
                head=shift,hits=matches,ok=valid_score,prediction=pred.astype('u1').tobytes().hex(),
                feature=digest(values[32:].astype('u1').tobytes()),strata=right,q=q,
                execution=grade['execution'],fee=grade['fee'])
            ensure(canonical(grade)==canonical(expected),f'grade {key} {n}')
            stage='cold' if cold else 'frozen' if n==32 else '16'
            result[stage][name]=dict(hits=int(256*q),ok=valid_score,head=shift,raw=expected['feature'],
                       id=arm['work'].get('index',0),selection=arm['sha'])
    for answers in result.values():
        for equal,to in (('sham','learned'),('restore','learned'),('identity','learned'),
                         ('cut','none'),('zero','none')):
            a,b=answers[equal],answers[to]
            ensure(a['raw']==b['raw'] and a['head']==b['head'],'intervention behavior')
    return result,len(cache)


def compact(units):
    result={}
    for point in ('16','frozen','cold'):
        take=[u[point] for u in units]
        def compare(a,b):
            deltas=[u[a]['hits']-u[b]['hits'] for u in take]
            return [sum(d>0 for d in deltas),sum(d<0 for d in deltas),sum(deltas)]
        result[point]=dict(hits={m:sum(u[m]['hits'] for u in take) for m in ARMS},
            installed=sum(u['learned']['id']>0 for u in take),
            distinct_marginal=sum(u['learned']['id']!=u['marginal']['id'] for u in take),
            learned_vs_marginal=compare('learned','marginal'),learned_vs_none=compare('learned','none'),
            edits_change_output=sum(u['learned']['raw']!=u['none']['raw'] for u in take),
            missed=sum(not line['ok'] for u in take for line in u.values()))
    return result


def run():
    allunits=[]
    per={}
    seals=[]
    banks=0
    distinct=0
    sizechanges=Counter()
    selected={point:[] for point in ('16','frozen','cold')}
    for design in DESIGNS:
        sequences=[data(k,design) for k in ('buy','challenge','contact','grade-contact')]
        group=[]
        for tape,anchor,nominees,grade in zip(*sequences,strict=True):
            planned=confirm(tape,anchor,nominees)
            banks+=sum(not v['learned']['direct'] for v in planned)
            for suffix in ('','-cold'):
                live=nominees['arms']['learned'+suffix]
                cut=nominees['arms']['cut'+suffix]
                sizechanges[cut['bytes']-live['bytes']]+=1
            verdict,programs=judge(tape,nominees['arms'],grade)
            for point,results in verdict.items():
                learned=planned[int(point=='cold')]['learned']
                if not learned['direct']:
                    selected[point].append((max(0.,learned['top']) if learned['index'] else 0.,
                        learned['positive'],(results['learned']['hits']-results['none']['hits'])/256))
            distinct+=programs
            allunits.append((tape['k'],verdict))
            group.append(verdict)
            seals.append(digest([design,tape['g'],tape['k'],planned,verdict]))
        per[design]=compact(group)
    prediction={}
    for point,decisions in selected.items():
        estimate,positive,delta=zip(*decisions,strict=True)
        prediction[point]=dict(noncontrols=len(delta),forecast_mean=sum(estimate)/len(delta),
            realized_mean=sum(delta)/len(delta),mean_positive=sum(positive)/len(delta),
            nonpositive_actual=sum(v<=0 for v in delta))
    return dict(prediction=prediction,cases=len(allunits),prefixes=2*len(allunits),nontrivial_slates=banks,
                options=banks*451,serializations=len(allunits)*2*len(ARMS),
                executions_by_tape=distinct,graded=len(allunits)*3*len(ARMS),
                cut_byte_delta=dict(sizechanges),review_digest=digest(seals),buyers=per,
                by_kind={k:compact([d for kind,d in allunits if k==kind]) for k in KINDS},
                all=compact([d for k,d in allunits]))


if __name__=='__main__':
    print(canonical(run()).decode())
