"""Recompute the donor and recipient controls from serialized reports."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,json,math,resource,time
import numpy as np
if __package__:
    from . import read_machine as D,read_tape as T,read_world as W
else:
    import read_machine as D,read_tape as T,read_world as W

ROOT=Path('pages')
require,sha,eligible=W.require,W.sha,W.eligible


def total(*b):
    eligible(*b)
    return {k:f(v[k]for v in b)for k,f in [('cpu',sum),('wall',sum),('kib',max)]}


def program(s,change=''):
    require(change in ('','removed','sham'))
    mode=s[0]
    labels=W.validate(s)
    raw=D.lower(s)
    node=None
    if mode>=2 and change:
        labels=(labels+1)%4 if change=='sham'else np.zeros_like(labels)
        obj=json.loads(raw)
        node=next(i for i,x in enumerate(obj['nodes'])if x[0]=='gather'and x[1]==0
                  and len(x[2])==224 and x[2][0]==x[2][1])
        obj['nodes'][node][2]=np.repeat(labels,8).tolist()
        raw=W.binary(obj).decode()
    vm=D.Machine(raw)
    require(vm.n==1+(mode>=2) and vm.q==[0]*vm.n and len(vm.stores)==vm.n)
    n=4 if mode>=2 else 1
    u,tag,tok=np.indices((13,n,224)).reshape(3,-1)
    new,reply=vm.step(tok,np.stack([u,tag])[:vm.n])
    h,j=1+tok%8,tok//8
    add=(labels[j]!=tag)if mode>=2 else ((j==s[1])&(mode==1))
    room=12-u-4*(add&(u>0))
    broken=room<h
    next_u=np.where(broken,h,12-room+h)
    after_tag=labels[j] if mode!=3 else np.where((u==0)|broken,labels[j],tag)
    require(np.array_equal(reply,broken)and np.array_equal(new[0],next_u),'occupancy')
    if mode>=2:
        require(np.array_equal(new[1],after_tag),'style state')
    nxt=(new[0]*n+(new[1]if mode>=2 else 0)).reshape(-1,224)
    return dict(vm.metadata,raw=raw,s=s),node,(nxt,reply.reshape(-1,224))


def play(machine,x):
    nxt,y=machine
    state=np.zeros(len(x),dtype=int)
    traces=[]
    for v in np.asarray(x).T:
        traces.append(y[state,v])
        state=nxt[state,v]
    return np.stack(traces,axis=1)


def outputs(b,t,tests,change=''):
    ref,node,machine=program(b['s'],change)
    require(b==ref,'release identity')
    x=t['x']
    p,z=play(machine,x),play(machine,np.vstack(tests))
    effective=W.D01 if change not in ('','sham')and b['s'][0]>=2 else b['s']
    require(np.array_equal(p,W.clean(effective,x)))
    require(np.array_equal(z,W.clean(effective,np.vstack(tests))))
    return p,z[:,1:].ravel(),node,machine[0].size


def score(t,b,charge,n,p,z,truth,record):
    x,y=t['x'][:n],t['y'][:n]
    head,loss=W.fit(p[:n],y)
    strata=((z^head)==truth).reshape(2,-1).sum(1).tolist()
    require(len(truth)==5888)
    full=total(charge,record['fee'])
    eligible(record['execution'])
    ok=t['ok'] and eligible(full)
    exp=dict(artifact=b['sha'],prefix=sha([x,y]),head=head,features=np.packbits(z).tobytes().hex(),
             hits=sum(strata),strata=strata,q=sum(strata)/5888 if ok else 0.,ok=ok,
             fee=record['fee'],execution=record['execution'])
    require(W.binary(record)==W.binary(exp),'calibration, identity or grade')
    return full


def donors():
    files=[W.archive(ROOT,k+'-rival')for k in ('buy','alt','grade-alt')]
    source={}
    for t,r,g in zip(*files,strict=True):
        s,rev=T.verify(t,'rival')
        group=t['g']
        tests,truth,target=W.targets(group,s,rev)
        require(g['goals']==target and t['sha']==r['sha']==g['sha'],'tape')
        arm=r['arms']['rival']
        require(arm['prefix']==sha([t['x'][:16],t['y'][:16]]))
        body={k:arm[k]for k in ('s','raw','sha','charge','cells','nodes','bytes')}
        p,z,_,_=outputs(body,t,tests)
        for n in (16,32):
            score(t,body,arm['cost'],n,p,z,truth,g['arms']['rival'][str(n)])
        source[group,t['k']]=t,arm,g['arms']['rival']
    return source


class Results:
    def __init__(self):
        self.grades=defaultdict(list)
        self.ledger=defaultdict(list)
        self.deltas=defaultdict(list)
        self.info=Counter()
        self.rows=[]

    def add(self,g,k,label,rec,bill,extra,reference):
        self.info['grades']+=1
        self.info['excess']+=int(not rec['ok'])
        self.grades[k+'/'+label].append([rec['q'],*rec['strata']])
        all_in=total(bill,*extra)
        self.ledger[label].append((bill['cpu'],all_in['cpu'],all_in['kib']))
        self.rows.append([g,k,label,rec['artifact'],rec['prefix'],rec['head'],rec['hits'],
                          rec['q'],rec['strata'],sha(rec['features'].encode())])
        self.deltas[k+'/'+label].append(rec['hits']-reference['hits'])

    def receipt(self):
        require(all(len(v)==8 for v in self.grades.values()))
        require(all(len(v)==40 for v in self.ledger.values()))
        scores={k:[sum(a)/8,sum(b),sum(c),sum(x>=.90 for x in a)]for k,v in self.grades.items()
                for a,b,c in [zip(*v)]}
        costs={k:[sum(x),sum(y),max(x),max(y),max(z)]for k,v in self.ledger.items()
               for x,y,z in [zip(*v)]}
        return dict(stats=self.info,means=scores,costs=costs,differences=self.deltas,sha=sha(self.rows))


def interventions(source):
    r=Results()
    for case in W.archive(ROOT,'cuts'):
        g,k=case['g'],case['k']
        t,v,previous=source[g,k]
        require(t['sha']==case['sha'])
        tests,truth,_=W.targets(g,*W.world(g,k))
        arms=case['arms']
        names=('original','removed','sham','restored')
        require(set(arms)==set(names))
        for name in names:
            item=arms[name]
            b=item['body']
            require(b['s']==v['s'] and item['charge']==total(v['cost'],item['fee']))
            paid,z,node,states=outputs(b,t,tests,name if name in ('removed','sham')else '')
            r.info['state_inputs']+=states
            require(item['wire']==node)
            if name=='original':
                base=z
            if name=='restored':
                require(v['raw']==b['raw'])
            if name!='removed':
                require(np.array_equal(z,base))
            changed=np.flatnonzero(z!=base)
            require(item['first']==(int(changed[0])if len(changed)else -1))
            upper=sum(max(int(((z==i)&(truth==j)).sum())for j in (0,1))for i in (0,1))
            require(upper==item['free'])
            if name=='removed':
                r.info[k+' changed raw']+=int(len(changed)>0)
                r.info[k+' raw changed ticks']+=len(changed)
                r.info[k+' free misses']+=5888-upper
            require(set(item['scores'])=={'16','32'})
            for n in (16,32):
                result=item['scores'][str(n)]
                ref=previous[str(n)]
                bill=score(t,b,item['charge'],n,paid,z,truth,result)
                if name!='removed':
                    require(all(result[a]==ref[a]for a in ('hits','features','head','q','prefix')))
                r.add(g,k,name+'/'+str(n),result,bill,[t['cost']],ref)
    return r.receipt()


def receiver(g,k,offset=1000):
    s,rev=W.world(g-offset,k)
    if s[0]<2:
        return W.world(g,k)[0],1-rev
    common=sorted((q+5)%28 for q in next(b for b in s[2]if 0 in b))
    candidates=np.random.default_rng([33097,g-1000]).permutation(28)
    rest=candidates[~np.isin(candidates,common)].reshape(3,7)
    groups=sorted([common]+np.sort(rest,axis=1).tolist())
    return [s[0],0,groups],1-rev


def arrivals(t,g,s,rev):
    x=T.fixed(g,'pairs')[0][:16]
    raw=np.array([W.scalar(s,w)for w in x])
    y=(raw^rev^W.perturb(g)[:16]).tolist()
    seals=[sha([x[:i],y[:i],w])for i,w in enumerate(x)]
    log=[dict(before=e['before'],forecast=e['forecast'])for e in T.fixed_events(dict(x=x,y=y,seals=seals))]
    expect=dict(x=x,y=y,sha=sha([x,y]),events=log,cost=t['cost'],ok=eligible(t['cost']),moves=320,replies=96)
    require(W.binary(expect)==W.binary(t),'receiver orders and readings')


def local(record,t,n):
    x,y=t['x'][:n],t['y'][:n]
    s=record['s']
    w=record['work']
    require(record['input']==sha([x,y]))
    eligible(record['cost'])
    simple=[W.D01]+[[1,b,[]]for b in range(1,28)]
    errors=[min(W.fit(W.clean(v,x),y)[1])for v in simple]
    require(w['errors'][:28]==errors)
    errors[0]-=2
    base=int(np.argmin(errors))
    stop=100*errors[base]+200*(base==0)<12*6*n
    require(w['simple']==base and w['stop']is stop and w['force']is False)
    count=28 if stop else 124
    require(len(w['errors'])==count and w['steps']==1536 and w['chains']==48 and w['kind']==0)
    require(w['rates'][0]==(count-28)*1536)
    require(w['ticks']==6*n*(count+w['rates'][0])+len(w['subset'])*(6*n+64*12))
    j=w['winner']
    sign,loss=W.fit(W.clean(s,x),y)
    require(w['flip'][w['subset'].index(j)]==bool(sign) and w['errors'][j]==min(loss))
    if j<28:
        require(s==simple[j])
    else:
        require(s[0]==(2 if j<76 else 3))
    min_errors=W.fit(W.clean(w['minimum'],x),y)[1]
    require(min(min_errors)==min(w['errors']))


def packet(s,name,anchored=False):
    if name in ('absent','deleted'):
        return b''
    if s[0]<2:
        return bytes([255]*7)
    d=14 if 'misleading' in name else int(name=='wrong')
    group=next(row for row in s[2]if 0 in row)
    if anchored:
        shift=13 if d==14 else d
        return bytes(sorted(0 if v==0 else (v+shift-1)%27+1 for v in group))
    return bytes(sorted((v+d)%28 for v in group))


def bind(s,data):
    if not data or data==bytes([255]*7)or s[0]<2:
        return s
    require(len(data)==7 and max(data)<28 and list(data)==sorted(set(data)))
    incoming={(x+5)%28 for x in data}
    groups=[set(group) for group in s[2]]
    target=next(i for i,g in enumerate(groups)if 5 in g)
    removed=sorted(groups[target]-incoming)
    entering=sorted(incoming-groups[target])
    for old,new in zip(removed,entering,strict=True):
        j=next(i for i,g in enumerate(groups)if new in g)
        groups[j].remove(new)
        groups[j].add(old)
    groups[target]=incoming
    new=[s[0],0,sorted(sorted(g)for g in groups)]
    W.validate(new)
    return new


def evidence(t,short,full,data,guard):
    record=dict(short=short['input'],full=full['input'])
    if guard:
        opts=[short['s'],bind(short['s'],data)]
        errors=[]
        for opt in opts:
            z=W.clean(opt,t['x'])
            h,_=W.fit(z[:10],t['y'][:10])
            errors.append(int(np.count_nonzero((z[10:]^h)!=t['y'][10:])))
        record.update(options=opts,losses=errors)
        accept=errors[0]-errors[1]>=2
    else:
        accept=bool(data)
    chosen=bind(full['s'],data)if accept else full['s']
    record.update(install=accept,changed=full['s']!=chosen)
    return chosen,record


def transfer(source,anchored=False):
    r=Results()
    offset,file=(4000,'plausible') if anchored else (1000,'reuse')
    cases=json.loads(gzip.decompress((ROOT/(file+'.json.gz')).read_bytes()))
    require([(q['g']-offset,q['k'])for q in cases]==W.CASES)
    names='absent deleted intact restored wrong misleading guard guard-misleading'.split()
    holdout=defaultdict(list)
    syntax=defaultdict(Counter)
    overlap=defaultdict(list)
    for row in cases:
        g,k=row['g'],row['k']
        old,v,grades=source[g-offset,k]
        sender=row['source']
        require(grades['16']['ok'])
        require(sender==dict(buy=old['cost'],head=grades['16']['fee'],fit=v['cost'],parent=v['sha'],
                             strip=sender['strip'],message=packet(v['s'],'intact').hex()),'source')
        fees=total(sender['buy'],sender['strip'],sender['head'],sender['fit'])
        t,short,full=row['tape'],row['short'],row['full']
        s,rev=receiver(g,k,offset)
        arrivals(t,g,s,rev)
        local(short,t,10)
        local(full,t,16)
        r.info['moves']+=t['moves']
        arms=row['arms']
        tests,truth,_=W.targets(g,s,rev)
        require(set(arms)==set(names))
        ref=arms['absent']['score']
        for name in names:
            arm=arms[name]
            data=packet(v['s'],name,anchored)
            require(data.hex()==arm['message'],'payload')
            guard=name.startswith('guard')
            selected,work=evidence(t,short,full,data,guard)
            require(arm['work']==work and selected==arm['body']['s'],'binding')
            if guard:
                holdout[k+'/'+name].append(work['losses'])
            costs=[arm['send'],arm['fit'],full['cost']]
            if guard:
                costs.append(short['cost'])
            require(arm['charge']==total(*costs))
            p,z,_,states=outputs(arm['body'],t,tests)
            result=arm['score']
            bill=score(t,arm['body'],arm['charge'],16,p,z,truth,result)
            r.info['state_inputs']+=states
            r.info[k+'/'+name+' installed']+=int(work['install'])
            r.info[k+'/'+name+' changed']+=int(work['changed'])
            r.info[k+'/'+name+' harm']+=int(ref['q']-result['q']>.02)
            r.add(g,k,name,result,bill,[t['cost']]+([fees]if data else []),ref)
            if k in W.KINDS[-2:] and data:
                if anchored:
                    require(0 in data)
                valid=next(set(group)for group in s[2]if 5 in group)
                matched=sum(1 for i in data if (i+5)%28 in valid)
                if name in ('intact','wrong','misleading'):
                    overlap[k+'/'+name].append(matched)
                tag=name+('/zero'if 0 in data else '/missing')
                syntax[tag].update(n=1,changed=int(work['changed']),delta=result['hits']-ref['hits'])
        for m,n in [('absent','deleted'),('intact','restored')]:
            require(all(arms[m][q]==arms[n][q]for q in ('message','body','work')))
            require(all(arms[m]['score'][q]==arms[n]['score'][q]for q in ('head','features','q','artifact')))
    return dict(r.receipt(),tests=holdout,anchor=syntax,overlap=overlap)


def check_tables():
    """Re-sum nonoverlapping diagnostic rows belonging to these two releases."""
    data=json.loads(gzip.decompress((ROOT/'supplement.json.gz').read_bytes()))
    fee=defaultdict(list)
    samples=defaultdict(list)
    for stage in ('cuts','reuse'):
        for case in json.loads(gzip.decompress((ROOT/(stage+'.json.gz')).read_bytes())):
            if stage=='reuse':
                fee['reuse/buy'].append(case['tape']['cost'])
                for a in ('buy','fit','strip','head'):
                    fee['reuse/source/'+a].append(case['source'][a])
            for name,arm in case['arms'].items():
                scores=arm['scores']if stage=='cuts'else {'':arm['score']}
                for tag,q in scores.items():
                    label=stage+'/'+name+('/'+tag if tag else '')
                    samples[case['k']+'/'+label].append(q['q'])
                    fee[label].append(total(arm['charge'],q['fee']))
                    fee[label+'/execution'].append(q['execution'])
    for k,rows in fee.items():
        require(total(*rows)==data['costs'][k],'component costs')
    for k,v in samples.items():
        require(len(v)==8 and data['values'][k]==v and data['means'][k]==math.fsum(v)/8)
    count=0
    for pair,c in data['comparisons'].items():
        k,which=pair.split('/',1)
        if not which.startswith(('cuts/','reuse/')):
            continue
        a,b=which.split('_')
        diff=[x-y for x,y in zip(samples[k+'/'+a],samples[k+'/'+b],strict=True)]
        mid=math.fsum(diff)/8
        radius=math.sqrt(math.log(2000000)/4)
        require(c==dict(difference_pp=100*mid,lower=max(-100,100*(mid-radius)),
                        upper=min(100,100*(mid+radius)),pairs=diff,
                        wins=sum(x>0 for x in diff),losses=sum(x<0 for x in diff)))
        count+=1
    require(count==85 and len(samples)==80 and len(fee)==37)
    return dict(pairs=count,means=len(samples),fees=len(fee))


def main():
    start=time.process_time()
    data=donors()
    out=dict(cuts=interventions(data),transfer=transfer(data),plausible=transfer(data,True),summary=check_tables())
    out['reader']=dict(cpu=time.process_time()-start,kib=resource.getrusage(0).ru_maxrss)
    print(json.dumps(out,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
