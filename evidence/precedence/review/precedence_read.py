"""Independent acquisition and release consumer for the precedence archives."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from lab.graph import Program
from lab.integer_batch import run as batch
if __package__:
    from . import precedence_math as m, precedence_guidance as guide, precedence_preserve as retained
else:
    import precedence_math as m, precedence_guidance as guide, precedence_preserve as retained

check=m.check
BUYERS=('plain','review','probe','active')
WITNESS=[[j for j in range(12) for _ in range(2)],
         list(range(12))+[j for j in range(12,18) for _ in range(2)]]
RULES={'fit':('old','both','library','random','anneal','cool'),'rivals':('rival',)}
FLAG=tuple((x>>i)&1 for i in range(6) for x in range(64))
MARK=tuple(x|(1<<i) for i in range(6) for x in range(64))
CLEAR=tuple(x&~(1<<i) for i in range(6) for x in range(64))
UNION=tuple(x|y for x in range(64) for y in range(64))


def validate(row,stats):
    x,y=row['x'],row['y']
    check(len(x)==len(y)==32 and x[:2]==m.OPEN and all(
          type(w) is list and len(w)==24 and all(type(i) is int and 0<=i<limit for i in w)
          for data,limit in ((x,30),(y,2)) for w in data),'queries')
    spec,h=m.draw(row['g'],row['k'])
    clean=m.simulate(spec,x)
    errors=m.noise(row['g'])
    check(m.sha([x,y])==row['sha'] and np.array_equal(clean^h^errors,y),'paid script')
    check((row['orders'],row['requests'],row['replies'],row['moves'])==(32,768,768,832)
          and m.eligible(row['cost'])==row['ok'],'acquisition bill')
    stats.update(tapes=1,orders=32,moves=832,replies=768,requests=768,
                 noisy=int(errors.sum()),buy_cpu=row['cost']['cpu'],late_buy=int(not row['ok']))
    return spec,h,clean


def probe(x,y,rng):
    h=int(np.count_nonzero(y[:2])>24)
    raw=np.asarray(y[2:])^h
    copies=int(raw[0,1::2].sum()+raw[1,13::2].sum())
    # Work on unordered pairs. Preserve the prefix summation order.
    score=defaultdict(float)
    freq=defaultdict(float)
    for w,a in zip(x[2:],raw):
        for i,u in enumerate(w):
            for j,v in enumerate(w[:i]):
                if u==v:
                    continue
                key=min(u,v),max(u,v)
                weight=1 if copies>=4 else 1/(i-j)
                freq[key]+=weight
                score[key]+=weight if a[i]!=a[j] else -weight
    times=np.bincount(np.ravel(x[2:]),minlength=30)
    remaining=list(range(30))
    pairs=[]
    word=[]
    for _ in range(8):
        u=remaining.pop(int(np.argmin(times[remaining]+rng.random(len(remaining)))))
        keys=[(min(u,v),max(u,v)) for v in remaining]
        seen=np.array([freq[k] for k in keys])
        value=(np.array([score[k] for k in keys])-2*np.sqrt(seen))/(1+seen)
        choice=int(np.argmax(value-.045*times[remaining]+.25*rng.random(len(remaining))))
        v=remaining.pop(choice)
        pairs.append([u,v,float(value[choice])])
        word.extend((u,v,u))
    return word,dict(duplicates=copies,head=h,pairs=pairs)


def choices(t,buyer,stats):
    if buyer=='active':
        return active(t,stats)
    if buyer not in BUYERS[:3]:
        return
    seed=239914+t['g']-m.START if buyer=='plain' else 810714
    r=m.rng(seed)
    check(seed==t['seed'] and len(t['events'])==32,'purchase log')
    for n,e in enumerate(t['events']):
        x,y=t['x'][:n],t['y'][:n]
        info={}
        if n<2:
            w=m.OPEN[n]
        elif buyer=='plain':
            w=r.integers(30,size=24).tolist()
        elif buyer=='review':
            deck=r.permutation(30)[:18].tolist()
            w=deck+deck[-6:]
        elif n<4:
            w=WITNESS[n-2]
        else:
            w,info=probe(x,y,r)
        check(w==t['x'][n] and e==dict(before=m.sha([x,y,w]),proposal=info),
              ('pre-reply',buyer,n))
    count=28 if buyer=='probe' else 0
    check(t['work']==dict(adaptive=count),'purchase counters')
    stats.update(decisions=32,adaptive=count)


def check_orders(root,buyers):
    answer={}
    for buyer in buyers:
        stats=Counter()
        for t in m.read(root,'buy-'+buyer):
            validate(t,stats)
            choices(t,buyer,stats)
        answer[buyer]=stats
    return answer


def lag_errors(x,y):
    n=len(x)
    values=[int(np.count_nonzero(m.simulate([mode,[]],x)!=y)) for mode in range(2)]
    return [min(e,24*n-e) for e in values]


def terminal(arm,x,y,name,stats):
    """Price every logged final restart. Intermediate internal proposals are unavailable."""
    w=arm['work']
    if name=='old':
        check(arm['spec']==[0,[]] and w==dict(proposals=1),'baseline')
        return
    lag=lag_errors(x,y)
    check(w['errors']==lag,'control score')
    if name=='both' or min(lag)*100<=19*24*len(x):
        check(arm['spec']==[int(np.argmin(lag)),[]] and set(w)=={'errors'},'control bypass')
        return
    runs,steps={'library':(1,4096),'random':(1,49152),'anneal':(8,6144),'cool':(16,3072)}[name]
    data=np.array(w['terminal'])
    check(data.shape==(2*runs,33) and data.dtype.kind=='i' and
          np.all(np.sort(data[:,1:31])==np.arange(30)) and
          np.all((data[:,32]>=0)&(data[:,32]<steps)) and
          (name in ('anneal','cool') or np.all(data[:,32]==0)),'restart format')
    for j,mode in enumerate((2,3)):
        pack=data[j*runs:(j+1)*runs]
        check(np.all(pack[:,0]==mode),'mode')
        direct=np.count_nonzero(m.orders(mode,pack[:,1:31],np.array(x))!=y,axis=(1,2))
        check(np.array_equal(np.minimum(direct,24*len(x)-direct),pack[:,31]),'restart scores')
    best=int(data[:,31].argmin())
    check(w['selected']==best and w['proposals']==2*runs*steps and w['cost']==data[best,31] and
          arm['spec']==[int(data[best,0]),data[best,1:31].tolist()],'nomination')
    stats.update(terminals=2*runs,scored_runs=1)


def active_menu(n,draws):
    """Enumerate proposed words using the public integer RNG, without forecasting them."""
    size=min(30,15+max(0,n-9))
    state=0xf261c50742ea52eb^(n*0x4193a77)
    mask=(1<<64)-1
    for _ in range(draws):
        deck=list(range(size))
        word=[]
        while len(word)<24:
            for j in range(size):
                state^=state>>12
                state^=(state<<25)&mask
                state^=state>>27
                pick=(((state*0x2545F4914F6CDD1D)&mask)>>32)*(size-j)>>32
                k=j+pick
                deck[j],deck[k]=deck[k],deck[j]
            word.extend(deck)
        del word[24:]
        if n<6:
            word[17::2]=word[16::2]
        elif n<16:
            word[21:]=[15+(3*(n-6)+j)%15 for j in range(3)]
        yield word


def stage_bill(r,x,y,cap,live,prior):
    n=len(x)
    w=r['work']
    check((r['n'],r['warm'],r['cap'],r['continuation'])==(n,prior,cap,live),'block')
    check(w['tested']*((n+3)//4)*4==w['words'] and w['keys']==24*w['words'],'evaluation fees')
    sign=int(np.count_nonzero(y[:2])>24)
    amount=0.
    for word,replies in zip(x[2:],y[2:]):
        for i in range(1,24):
            if word[i]==word[i-1]:
                amount+=(-.08,.34,-1.5,1.9)[2*(replies[i-1]^sign)+(replies[i]^sign)]
    check(r['duplicate_score']==amount and
          abs(r['protect_share']-(.25+.5/(1+np.exp(-amount/3))))<1.e-12,'effort allocation')
    return r['size']


def active(t,stats):
    spent=Counter(moves=832,orders=32,readings=768)
    history=0
    check(len(t['events'])==32,'buyer length')
    for n,e in enumerate(t['events']):
        x,y,word=t['x'][:n],t['y'][:n],t['x'][n]
        check(e['before']==m.sha([x,y,word]),'commitment')
        if n<2:
            check(e['kind']=='opening','opening')
            continue
        loss=lag_errors(x,y)
        check(loss==e['controls'],'lag reports')
        use=n>=6 and 100*min(loss)>=18*n*24
        draws=192 if use and n%5 else 1
        check(e['tried']==draws and word in active_menu(n,draws),'proposal membership')
        check(e['kind']==('disagreement' if use else 'coverage'),'branch')
        if use:
            rec=e['fit']
            history=stage_bill(rec,x,y,15000,True,history)
            spent.update(rec['work'])
            p=np.array(e['conflicts'])
            check(p.shape==(24,) and p.min()>=0 and p.max()<=1 and p[0]==0,'forecast')
        else:
            check(e['conflicts'] is None and 'fit' not in e,'coverage')
            p=np.zeros(24)
            history=0
        uses=np.bincount(np.asarray(x[2:],dtype=int).ravel(),minlength=30)[word]
        check(abs(float(np.sum(4*p*(1-p)+2.5/(3+uses)))-e['utility'])<1e-10,'utility')
        spent.update(trial=draws,transitions=24*draws*history)
        stats.update(active_menus=1,active_offers=draws,active_history=int(use))
    check(dict(+spent)==dict(+Counter(t['work'])),'buyer fees')
    stats.update(decisions=32)


def rival(a,x,y,stats):
    log=a['work']
    lag=lag_errors(x,y)
    sign=int(np.count_nonzero(y[:2])>24)
    check(lag==log['controls'] and log['sign']==sign and log['complete']==False,'base costs')
    chosen=[int(np.argmin(lag)),[]]
    n=len(x)
    early=100*min(lag)<18*24*n
    check(early==log['shortcut'],'rival shortcut')
    if not early:
        bill=Counter()
        width=0
        for i,d in zip(range(8,n+1,4),log['stages'],strict=True):
            width=stage_bill(d,x[:i],y[:i],50000 if i<n else 160000,i<n,width)
            bill.update(d['work'])
        check(bill==Counter(log['counters']),'rival counter')
        proposals=log['survivors']
        check(len(proposals)==min(width,12),'finalists')
        costs=[]
        for model in proposals:
            s=[model[0],model[1:31]]
            count=int(np.count_nonzero(m.simulate(s,x)^sign^y))
            check(count==model[31],'rival finalist score')
            costs.append(count)
        best=min(costs[0],n*24-costs[0])
        check(costs==sorted(costs) and best==log['best'],'rival order')
        if min(lag)>best+10:
            chosen=[proposals[0][0],proposals[0][1:31]]
        stats.update(finalists=len(proposals))
    check(a['spec']==chosen,'rival issue')


def fees(a):
    m.valid(a['spec'])
    mode,p=a['spec']
    vm=Program.load(a['raw'])
    check(vm.dump()==a['raw'] and m.sha(a['raw'].encode())==a['sha'],'canonical graph')
    tables=[op[2] for op in vm.ops if op[0]=='gather']
    bill=len(vm.ops)+sum(map(len,tables))+sum(op[4] for op in vm.ops if op[0]=='repeat')
    check((len(vm.ops),len(vm.initial),len(a['raw'].encode()),bill)==
          (a['nodes'],a['cells'],a['bytes'],a['charge']),'program fees')
    if mode<2:
        check(vm.initial==(30,)*(mode+1) and not tables,'control state')
    else:
        allowed={FLAG,CLEAR,UNION,*zip(*(m.ARCS[j] for j in p))}
        if mode<4:
            allowed.add(MARK)
        else:
            allowed.update([(0,)*384,tuple(1<<i for i in range(6) for _ in range(64))])
        check(vm.initial==(0,)*6 and set(tables)==allowed,'order state')
    return vm


def fixtures(spec):
    mode,p=spec
    ids=np.argsort(p).tolist() if mode>=2 else list(range(30))
    rows=[list(range(30)),*m.OPEN]
    for i in range(30):
        rows.append([ids[i],ids[m.TRANSPOSE[i]],ids[i]])
    for i in range(6):
        # Closure, repairs through a full chain and redundant assertions.
        rows.append([ids[m.INDEX[(u+i)%6,(v+i)%6]] for u,v in
                    ((0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(0,1),(3,0),(2,1),(4,2))])
    return [w+[0]*(36-len(w)) for w in rows]


def replay(a,x,future,stats):
    vm=fees(a)
    orders=np.concatenate((np.pad(x,((0,0),(0,12))),fixtures(a['spec']),future))
    output=batch(vm,orders)
    for j in (0,len(x),len(orders)-1):
        check(vm.run(orders[j].tolist())==output[j].tolist(),'scalar VM')
    expected=m.simulate(a['spec'],orders)
    check(np.array_equal(output,expected),'independent execution')
    stats.update(vm_replays=1,scalar=3,tokens=orders.size)
    return expected[:len(x),:24],expected[-len(future):]


def collision(f,gold):
    return sum(min(int(np.count_nonzero(gold[f==v]==b)) for b in (0,1)) for v in (0,1))


def score(t,a,row,n,paid,f,gold,stats):
    direct=int(np.count_nonzero(paid[:n]!=t['y'][:n])) if n else 0
    flip=int(direct>12*n)
    pred=f^flip
    hit=pred==gold
    count=int(hit.sum())
    bits=np.unpackbits(np.frombuffer(bytes.fromhex(row['mask']),dtype='u1'))
    check(np.array_equal(bits,hit.ravel()),'packed hit mask')
    low=collision(f,gold)
    check(count+low<=gold.size,'free head floor')
    price=m.combine(a['cost'],row['fee'])
    m.eligible(row['execution'])
    ok=t['ok'] and m.eligible(price)
    fields=dict(artifact=a['sha'],prefix=m.sha([t['x'][:n],t['y'][:n]]),head=flip,
                hits=count,exact=int(hit.all(1).sum()),tail=int(hit[:,-12:].sum()),
                feature=m.sha(f.tobytes()),prediction=m.sha(pred.tobytes()),ok=ok,
                q=count/gold.size if ok else 0.,floor=low)
    for key,value in fields.items():
        check(m.canonical(row[key])==m.canonical(value),('grade',key))
    stats.update(grades=1,misses=int(not ok),ties=int(n>0 and direct==12*n),
                 refit_cpu=row['fee']['cpu'],exec_cpu=row['execution']['cpu'])
    stats['max_cpu']=max(stats['max_cpu'],price['cpu'])
    stats['max_kib']=max(stats['max_kib'],price['kib'])
    return [count if ok else 0,fields['exact'],fields['tail'],low,int(ok and count*20>=19*gold.size),
            min(direct,24*n-direct)]


def audit(t,fit,g,stage,buyer,stats,root,cache):
    spec,sign,clean=validate(t,stats)
    if stage=='fit':
        choices(t,buyer,stats)
    goal=m.future(t['g'])
    gold=m.simulate(spec,goal)^sign
    check(t['sha']==fit['sha']==g['sha'] and m.sha(goal.astype('<i4').tobytes())==g['goal']
          and m.sha(gold.tobytes())==g['gold'],'grade join')
    m.eligible(g['cost'])
    if stage in RULES:
        check(set(fit['arms'])=={r+s for r in RULES[stage] for s in ('','-cold')},'methods')
    extras=g['extras']
    check(set(extras)==({'oracle'} if stage=='fit' else set()) and
          not set(fit['arms']).intersection(extras),'extras')
    check(not extras or extras['oracle']['spec']==spec,'oracle assignment')
    arms={**fit['arms'],**extras}
    check(set(arms)==set(g['arms']),'roster')
    if stage=='preserve':
        retained.choices(root,cache,t,arms,stats)
        retained.effects(g,stats)
    if stage=='learn':
        guide.choices(root,cache,t,arms,stats)
        guide.effects(g,stats)
    issued={}
    result={}
    for name,a in arms.items():
        cold=name.endswith('-cold')
        release=32 if cold else 16
        records=g['arms'][name]
        check(set(records)==({'32'} if cold else {'16','32'}),'deadlines')
        if name!='oracle':
            check(a['prefix']==m.sha([t['x'][:release],t['y'][:release]]) and
                  (not cold or name[:-5].removesuffix('-long') in arms),'release prefix')
        if stage=='rivals':
            rival(a,t['x'][:release],t['y'][:release],stats)
        if name!='oracle' and stage=='fit':
            terminal(a,t['x'][:release],t['y'][:release],name.removesuffix('-cold'),stats)
        stats.update(releases=1,build_cpu=a['cost']['cpu'])
        key=a['sha']
        if key not in issued:
            paid,f=replay(a,t['x'],goal,stats)
            s=a['spec']
            alias=m.equivalent(spec,s)
            direct,reverse=m.align(spec,s)
            witness=m.separator(spec,s)
            check((witness is None)==alias,'short proof')
            if alias:
                check(np.array_equal(clean,paid) and np.array_equal(f^sign,gold),'equivalence')
            else:
                w=[witness+[0]*(24-len(witness))]
                first=np.flatnonzero((m.simulate(spec,w)!=m.simulate(s,w))[0])
                check(len(first) and first[0]==len(witness)-1,'separation')
            tags=[int(s[0]==spec[0]),int(alias),int(s==spec),direct,reverse,
                  int((f!=(gold^sign)).sum()),len(witness or [])]
            issued[key]=(a,paid,f,tags)
        old,paid,f,tags=issued[key]
        check(all(old[k]==a[k] for k in ('spec','raw','bytes','cells','nodes','charge')),
              'byte identity')
        for stamp,row in records.items():
            n=int(stamp)
            level='fresh' if cold else 'initial' if n==16 else 'frozen'
            scores=score(t,a,row,n,paid,f,gold,stats)
            result[name.removesuffix('-cold'),level]=scores+tags+[
                int(np.count_nonzero(paid[:n]!=clean[:n]))]
    return result


def summary(rows):
    check(len(rows)==8 and all(set(row)==set(rows[0]) for row in rows),'paired cases')
    out={}
    for arm,level in sorted(rows[0]):
        a=np.asarray([row[arm,level] for row in rows])
        out.setdefault(arm,{})[level]=dict(total=a.sum(0).tolist(),hits=a[:,0].tolist(),
            q=int(a[:,0].sum())/(8*9216))
    return out


def run(root,buyers,stage,cache=None):
    cache=cache or root.parent/'work'/'.cache'/'precedence'/'practice'
    result={}
    for buyer in buyers:
        stats=Counter()
        groups=defaultdict(list)
        archives=[m.read(root,stage_name+'-'+buyer) for stage_name in ('buy',stage,'grade-'+stage)]
        for t,a,g in zip(*archives,strict=True):
            try:
                groups[t['k']].append(audit(t,a,g,stage,buyer,stats,root,cache))
            except Exception as exc:
                raise ValueError((buyer,t['g'],t['k'])) from exc
        result[buyer]=dict(counts=stats,cells={k:summary(v) for k,v in groups.items()})
    return dict(stage=stage,buyers=result,fields=('hits exact tail floor met paid_errors correct_mode '
            'equivalent literal matches reversed_matches internal_errors separator_length '
            'clean_paid_errors').split())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=BUYERS)
    p.add_argument('--stage',default='fit')
    p.add_argument('--cache',type=Path)
    args=p.parse_args()
    report=check_orders(args.root,args.buyers) if args.stage=='buy' else run(args.root,args.buyers,args.stage,args.cache)
    print(m.canonical(report).decode())
