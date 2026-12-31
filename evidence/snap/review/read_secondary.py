"""Read supplementary releases as data. Run from the evidence root."""
from collections import Counter, defaultdict
import gzip
import json
import math
import resource
import time
import numpy as np
from snap.review import read_world as W
from snap.review.read_machine import Machine, lower
from snap.review.read_tape import verify, fixed_events
from snap.review.read_trajectory import paths
from snap.review.read_world import require, sha, eligible, signal

MENU=np.random.default_rng(93811).integers(256,size=(4,2,7,16),dtype='i4')
CONTEXT=sha(paths().astype('<i4').tobytes())


def total(*fees):
    eligible(*fees)  # validate every component
    return {k:fn(f[k] for f in fees)for k,fn in [('cpu',sum),('wall',sum),('kib',max)]}


def larger(a,b):
    eligible(a,b)
    require(all(a[k]>=b[k] for k in a),'negative incremental cost')


def schedule(g,mode):
    if mode=='plain':
        rng=np.random.default_rng([45372,0,g-W.FIRST+1000])
        return W.OPEN+rng.integers(256,size=(14,4)).tolist()
    rng=np.random.default_rng([45375,g-W.FIRST])
    a=W.OPEN+[[q]*4 for q in rng.integers(256,size=14).tolist()]
    q=a[2:10]
    return dict(start=a,truncate=a+q,neutral=a+q+q,repeat=a*2,
                real=a+q+rng.integers(256,size=(8,4)).tolist())[mode]


def purchase(tape,g,k,mode,prev=None):
    h=g+(1000 if mode=='plain' else 2000)
    s,flip=W.world(h,k)
    x=schedule(g,mode)
    paid=len(x) if mode!='repeat' else 16
    clean=signal(s,x)[0]^flip
    y=(clean[:paid]^W.noise(h)[:paid]).tolist()*(len(x)//paid)
    events=[dict(forecast=a['forecast'])for a in fixed_events(x[:paid],y[:paid])]*(len(x)//paid)
    target=dict(x=x,y=y,events=events,sha=sha([x,y]),recycled=len(x)-paid)
    for key,m in zip('moves resets positions coordinates commits reads replies'.split(),[14,1,4,8,4,1,4]):
        target[key]=paid*m
    target['cost']=tape['cost']
    target['ok']=eligible(tape['cost'])
    if mode=='repeat':
        require(prev['cost']==tape['cost'])
    elif mode!='plain':
        target['increment']=tape['increment']
        require(tape['cost']==total(*([prev['cost']]if prev else []),tape['increment']))
    require(W.binary(tape)==W.binary(target),'schedule, replies, forecasts or meter')
    return clean


def loss(t,s):
    residual=signal(s,t['x'])[0]^t['y']
    return min(int(residual.sum()),int((1-residual).sum()))


def proposal(t,model,work,selected,h,vote=False,errors=None):
    """Replay accepted point replacements, support and cost from recorded decisions."""
    w=work
    require(w['method']==('vote'if vote else 'protected')and w['h']==h and
            w['model']==('ordinary'if vote else model),'prior')
    a,b=w['anchor'],w['base']
    W.fields(a); W.fields(b)
    n=len(t['x'])*4
    require(a[:2]==b[:2]==selected[:2]and w['context']==CONTEXT)
    require(w['orientation']==int(sum(map(sum,t['y'][:2]))>4))
    e=w['errors'] if errors is None else errors
    count=1 if w['stop']else 65
    require(w['cases']==1024*(count-1) and len(e)==count)
    require(w['ticks']==n*(count+w['cases'])+(n+768)*len(w['ix']))
    require(len(w['ix'])==len(set(w['ix']))==len(w['flip'])==len(w['rank']))
    require(loss(t,b)in e and loss(t,a)in e)
    z=w['trace']
    if not z:
        require(not w['starts']and b[0] and b==selected and w['before']==w['after'])
        return 0
    starts=w['starts']
    require(0<len(starts)<=4 and len(starts)==len(set(starts)))
    require(w['before']==w['rank'][starts[0]]and w['before']>=max(w['rank'][i] for i in starts))
    require(loss(t,b)==e[w['ix'][starts[0]]])
    require(z['menu']==sha(MENU.tobytes()) and z['credit']==0)
    moves={}
    val=None
    best=-math.inf
    for row,v in zip(z['rows'],z['payoff'],strict=True):
        run,step,site,d,c,*tail=row
        spec=[d,c,[list(u)for u in zip(tail[:8],tail[8:],strict=True)]]
        W.fields(spec)
        require(spec[:2]==b[:2] and math.isfinite(v))
        key=(run,step,site)
        require(0<=run<len(starts) and key not in moves)
        if step==-1:
            require(site==0)
            if run==0:
                require([q for q,_ in spec[2]]==[q for q,_ in b[2]])
        else:
            require(step in (0,1)and v>val+1e-10)
        moves[key]=spec
        val=v
        if v>best+1e-10:
            best,champ=v,spec
    order=[]
    attempts=valid=0
    for i in range(len(starts)):
        order.append((i,-1,0))
        sites=[p for p,_ in moves[i,-1,0][2]]
        for step in range(2):
            prior=list(sites)
            improved=False
            for j,q in enumerate(prior[1:]):
                near={q+16*y+x for y in range(-2,3) for x in range(-2,3)
                      if 0<=q//16+y<16 and 0<=q%16+x<16}
                legal=(near|set(MENU[i,step,j].tolist()))-set(sites)
                attempts+=41
                valid+=len(legal)
                key=(i,step,q)
                if key in moves:
                    order.append(key)
                    newer={p for p,_ in moves[key][2]}
                    require(set(sites)-newer=={q} and newer-set(sites)<=legal,'relocation')
                    sites=sorted(newer)
                    improved=True
            if not improved:
                break
    require(order==list(moves))
    profiles=valid+len(starts)
    require(z['attempts']==attempts and z['rejected']==attempts-valid and z['profiles']==profiles)
    require(z['colors']==profiles*128 and z['ticks']==(profiles+len(moves))*(768+n))
    value=max(z['payoff'])/768
    change=value>w['before']+1e-10
    require(w['after']==(value if change else w['before'])and selected==(champ if change else b),'choice')
    return profiles


def sham(s):
    obj=json.loads(lower(s))
    axes=[]
    consumers=[]
    for i,row in enumerate(obj['nodes']):
        if row[0]=='gather':
            if row[1]==0:
                axes.append(i)
                row[2]=[15-x for x in row[2]]
            elif row[1]in axes:
                consumers.append(i)
                row[2]=row[2][::-1]
    return W.binary(obj).decode(),axes,consumers


def witness(a,b):
    """Shortest differing uncalibrated report via lexicographic product exploration."""
    left,right=[Machine(lower(s))for s in (a,b)]
    left.proof(a); right.proof(b)
    queue=[(0,0,[])]
    seen={(0,0)}
    for i,j,w in queue:
        bad=np.flatnonzero(left.outputs[i]^right.outputs[j])
        if len(bad):
            return w+[int(bad[0])]
        for q,p in enumerate(zip(left.transition[i].tolist(),right.transition[j].tolist())):
            if p not in seen:
                seen.add(p)
                queue.append((*p,w+[q]))
    return []


class Reader:
    def __init__(self):
        self.stats=Counter()
        self.records=[]
        self.costs=defaultdict(list)
        self.results=defaultdict(list)
        self.counts=Counter()
        self.detail=defaultdict(list)

    def world(self,g,k,offset):
        self.g,self.k=g,k
        s,r=W.world(g+offset,k)
        self.tests=W.goals(g+offset)
        self.truth=signal(s,np.vstack(self.tests))[0]^r

    def check(self,name,t,arm,*,d=None,previous=(),sender=(),mirror=False):
        b=arm['body']
        s=b['s']
        expected=dict(s=s,raw=lower(s))
        if mirror:
            raw,a,c=sham(s)
            require(raw!=expected['raw'])
            expected.update(raw=raw,coordinates=a,consumers=c)
        require(expected['raw']==b['raw'],'wire bytes')
        vm=Machine(b['raw'])
        require(expected|vm.metadata==b,'artifact')
        self.stats['state_inputs']+=vm.proof(s)
        n=d or len(t['x'])
        score=arm['scores'][str(n)] if d else arm['score']
        paid,bits=vm.release(t['x'][:n],self.tests,s)
        head=W.fit(paid,t['y'][:n])
        features=np.packbits(bits).tobytes().hex()
        p=sha([t['x'][:n],t['y'][:n]])
        hit=bits.reshape(2,-1)^head
        strata=(hit==self.truth.reshape(2,-1)).sum(1).tolist()
        grade=total(arm['charge'],score['fee'])
        ok=t['ok'] and eligible(grade)
        cumulative=total(*previous,arm['charge'],score['fee'])
        if not d:
            require(cumulative==arm['cumulative'],'cumulative charges')
            ok=ok and cumulative['cpu']<=20 and cumulative['kib']<=524288
        eligible(score['execution'])
        q=sum(strata)/3072 if ok else 0.
        require(score==dict(head=head,prefix=p,features=features,strata=strata,artifact=b['sha'],
                            hits=sum(strata),q=q,ok=ok,fee=score['fee'],execution=score['execution']),'grade')
        full=total(t['cost'],cumulative,*sender)
        self.records.append([self.g,self.k,name,p,head,score['artifact'],features,strata,q])
        self.results[self.k+'/'+name].append([q,*strata])
        self.costs[name].append([grade['cpu'],full['cpu'],full['kib']])
        self.stats['grades']+=1
        self.stats['miss']+=int(not ok)
        self.stats['ties']+=int(np.count_nonzero(paid!=t['y'][:n])==2*n)
        self.stats['peak_release_cpu']=max(self.stats['peak_release_cpu'],grade['cpu'])
        self.stats['peak_acquire_cpu']=max(self.stats['peak_acquire_cpu'],t['cost']['cpu'])
        self.stats['peak_kib']=max(self.stats['peak_kib'],full['kib'])
        self.stats['peak_trajectory_cpu']=max(self.stats['peak_trajectory_cpu'],full['cpu'])
        return paid^head

    def emit(self):
        means={}
        for label,rows in self.results.items():
            require(len(rows)==8)
            q,jump,walk=zip(*rows)
            means[label]=[round(math.fsum(q)/8,8),sum(jump),sum(walk),sum(v>=.9 for v in q)]
        costs={k:[round(sum(a)/40,7),round(sum(b)/40,7),max(c)]for k,v in self.costs.items()
               for a,b,c in [zip(*v)] if len(v)==40}
        require(len(costs)==len(self.costs))
        return dict(checks=self.stats,counts=self.counts,mean=means,cost=costs,digest=sha(self.records),
                    detail=self.detail)


def paired(r,k,m,left,right):
    d=left['hits']-right['hits']
    group=k+'/'+m
    r.detail[group].append(d)
    r.counts['positive' if d>0 else 'negative' if d<0 else 'same']+=1


def donors():
    files=[W.archive(W.HERE,key+'-rival')for key in ('buy','base','choose','project','grade-project')]
    result={}
    for t,a,b,p,grade in zip(*files,strict=True):
        g,k=t['g'],t['k']
        verify(t,'rival')
        require(all(v['sha']==t['sha']for v in (a,b,p,grade)))
        old=a['arms']['consensus']
        snap=b['arms']['paired']
        z=p['arms']['protected']
        w,u=z['work'],snap['work']
        require(old['s']==w['anchor'] and old['work']['proposals']==w['proposals'])
        require(u['n']==10000 and u['score']=='paired')
        require(all(w[key]==u[key]for key in ('model','proposals','ix','members','features','h')))
        require(z['raw']==lower(z['s']) and z['sha']==sha(z['raw'].encode()))
        require(z['prefix']==snap['prefix']==old['prefix']==sha([t['x'][:16],t['y'][:16]]))
        require(p['arms']['identity']==dict(z,cost=p['arms']['identity']['cost']))
        result[g,k]=(t,z,grade['arms']['protected'])
    for g in range(W.FIRST,W.FIRST+8):
        require(len({result[g,k][1]['work']['model']for k in W.KINDS})==1)
    return result


def cuts(source):
    r=Reader()
    for case in W.archive(W.HERE,'cuts'):
        g,k=case['g'],case['k']
        r.world(g,k,0)
        t,z,grade=source[g,k]
        require(case['sha']==t['sha'])
        w,s=z['work'],z['s']
        small={name:t[name][:16]for name in ('x','y')}
        r.stats['profiles']+=proposal(small,w['model'],w,s,g-W.FIRST)
        expected=dict(original=s,anchor=w['anchor'],revert=w['base'],memory=[s[0],0,s[2]],
                      sham=s,restored=s)
        arms=case['arms']
        require(arms.keys()==expected.keys())
        for name,spec in expected.items():
            arm=arms[name]
            larger(arm['charge'],z['cost'])
            require(arm['body']['s']==spec)
            u=witness(s,spec)
            require(u==arm['witness'],'first separation')
            require(set(arm['scores'])=={'16','32'})
            if name=='sham':
                require(arm['body']['raw']!=z['raw'])
                require(all(arm['body'][a]==z[a]for a in ('bytes','charge','cells','nodes')))
            if name in ('original','restored'):
                require(arm['body']['raw']==z['raw'])
            r.counts[name+' changed']+=int(spec!=s)
            r.counts[name+' separated']+=int(bool(u))
            for n in (16,32):
                key=name+'/'+str(n)
                r.check(key,t,arm,d=n,mirror=name=='sham')
                reg,ref=arm['scores'][str(n)],grade[str(n)]
                if name in ('sham','restored','original'):
                    require(all(reg[a]==ref[a] for a in ('features','head','hits','strata','prefix','q','ok')))
                if name=='original':
                    require(ref['artifact']==z['sha'] and ref['ok']==(eligible(z['cost'],ref['fee'])and t['ok']))
                if name in ('anchor','revert','memory'):
                    paired(r,k,key,ref,reg)
    return r.emit()


def transmitted(rec,source,g,k):
    t,z,s=source[g,k]
    require(rec==dict(buy=t['cost'],fit=z['cost'],head=s['16']['fee'],k=k,
                      artifact=z['sha'],bytes=2,strip=rec['strip']),'sender')
    require(s['16']['ok'])
    fees=[rec[key]for key in ('buy','fit','head','strip')]
    eligible(*fees)
    return z['s'][1],fees


def packet(credit):
    return bytes([(-credit)%256,0]).hex()


def bind(u,c,s):
    expected=''if c is None else packet(c)
    require(u['work']==dict(packet=expected),'wire protocol')
    bound=s if c is None or s[0]else [0,c,s[2]]
    require(u['body']['s']==bound,'binding')


def reuse(source):
    r=Reader()
    for v in W.archive(W.HERE,'reuse'):
        g,k=v['g'],v['k']
        r.world(g,k,1000)
        donor={'Nearest':'Capture','Capture':'Nearest'}.get(k,k)
        good,price=transmitted(v['source'],source,g,k)
        bad,other=transmitted(v['misleading'],source,g,donor)
        t=v['tape']
        purchase(t,g,k,'plain')
        r.stats['moves']+=t['moves']
        a=v['arms']
        s=a['absent']['body']['s']
        prior=source[g,k][1]['work']['model']
        r.stats['profiles']+=proposal(t,prior,v['work'],s,g-W.FIRST)
        plans={'absent':None,'deleted':None,'intact':good,'restored':good,'wrong':16-good,'misleading':bad}
        require(a.keys()==plans.keys())
        for name,c in plans.items():
            u=a[name]
            bind(u,c,s)
            larger(u['charge'],v['fee'])
            r.check(name,t,u,sender=other if name=='misleading'else price if c is not None else [])
        for p,q in [('absent','deleted'),('intact','restored')]:
            require(a[p]['body']==a[q]['body'] and a[p]['score']['head']==a[q]['score']['head'])
        r.counts[k+' donor different']+=int(bad!=good)
        for m in ('intact','misleading','wrong'):
            r.counts[k+' '+m+' changed']+=int(a[m]['body']!=a['absent']['body'])
            paired(r,k,m,a[m]['score'],a['absent']['score'])
    return r.emit()


def late(source):
    r=Reader()
    trace=W.archive(W.HERE,'late_trace')
    for v,linked in zip(W.archive(W.HERE,'late'),trace,strict=True):
        g,k=v['g'],v['k']
        r.world(g,k,2000)
        a,t=v['arms'],v['tapes']
        real=t['real']
        require(set(t)=={'start','truncate','real','repeat','neutral'})
        for key,prev in [('start',None),('truncate','start'),('real','truncate'),
                         ('neutral','truncate'),('repeat','start')]:
            clean=purchase(t[key],g,k,key,t[prev]if prev else None)
            if key=='real':
                true=clean
        r.stats['paid_moves_with_branches']+=real['moves']+t['neutral']['moves']-t['truncate']['moves']
        r.stats['recycled']+=t['repeat']['recycled']
        prior=source[g,k][1]['work']['model']
        old=a['start']['body']['s']
        require(a['start']['body']==a['frozen']['body'])
        warm={'reopen','neutral','repeat','truncate'}
        require(linked['arms'].keys()==warm)
        names=warm|{'start','frozen','fresh','vote','whole','peak','projection'}
        require(names==set(a))
        for name in sorted(names):
            arm=a[name]
            key=name if name in t else 'real'
            w,s=arm['work'],arm['body']['s']
            q=t[key]
            require(arm['source']==key and w['input']==q['sha'])
            prev=[a['start']['cumulative']] if name in warm|{'frozen'}else []
            r.check(name,q,arm,previous=prev)
            if name in warm:
                e=[loss(q,c)for c in (old,w['candidate'])]
                keep=e[0]<=e[1]
                require(e==w['errors']and w['kept']is keep and s==(old if keep else w['candidate']))
                r.counts[name+' kept']+=int(keep)
                r.counts[name+' tied']+=int(e[0]==e[1])
                link=linked['arms'][name]
                require(link['proposals']==w['proposals'] and link['endpoints']==e)
                if name=='reopen':
                    require(link['errors']==a['fresh']['work']['errors'])
                eligible(link['verification'])
                r.stats['followup_cpu']+=link['verification']['cpu']
                r.stats['linked']+=1
                r.stats['profiles']+=proposal(q,prior,w,w['candidate'],g-W.FIRST,errors=link['errors'])
            elif name in ('start','fresh','vote'):
                r.stats['profiles']+=proposal(q,prior,w,s,g-W.FIRST,name=='vote')
            elif name=='frozen':
                require(w==dict(input=q['sha']))
                require(a['start']['score']['features']==arm['score']['features'])
                r.counts['refit changed']+=int(a['start']['score']['head']!=arm['score']['head'])
            elif name=='whole':
                require(w['cases']==96*1536 and w['ticks']==(w['cases']+97)*128)
                require(w['index']==w['candidates'][int(np.argmin(w['risk']))])
                require(loss(q,s)==w['errors'][w['index']])
            elif name=='peak':
                require(s==w['peak']and w==a['projection']['work'])
                require(abs(sum(w['law_mass'])-1)<1e-9)
        resident=signal(old,real['x'])[0]^a['start']['score']['head']
        diff=np.argwhere(resident!=true)
        first=diff[0].tolist() if diff.size else None
        require(v['first']==first and v['last']==int(np.count_nonzero(resident[24:]!=true[24:])))
        require(v['late']is bool(first and first[0]>=16))
        when='no mismatch' if first is None else 'early' if first[0]<16 else '17-24' if first[0]<24 else '25-32'
        r.counts[k+' '+when]+=1
        if v['late']:
            r.detail['late subgroup'].append([g,k,first,a['frozen']['score']['hits'],a['reopen']['score']['hits']])
        fresh,real_w=a['fresh']['work'],a['reopen']['work']
        require(a['fresh']['body']['s']==real_w['candidate'])
        require(all(value==real_w[field]for field,value in fresh.items() if field!='errors'))
        mut=v['mutation']
        eligible(mut['cost'])
        altered=np.array(real['y'])
        altered[24:]^=1
        require(mut['input']==sha([real['x'],altered.tolist()])!=real['sha'])
        require(mut['changed']is (mut['sha']!=a['reopen']['body']['sha']))
        r.counts['mutation different bytes']+=int(mut['changed'])
        r.counts['mutation different bank']+=int(mut['bank']!=real_w['proposals'])
        r.counts['mutation different features']+=int(mut['features']!=real_w['features'])
        for other in ('frozen','neutral','repeat','truncate','fresh','vote','whole','peak','projection'):
            paired(r,k,other,a['reopen']['score'],a[other]['score'])
    return r.emit()


def summary():
    """Reconcile all non-service quality rows, paired intervals and cost components."""
    z=json.loads(gzip.decompress((W.HERE/'supplement.json.gz').read_bytes()))
    q,fees=defaultdict(list),defaultdict(list)
    subgroup=[]
    detail=defaultdict(lambda:defaultdict(list))
    for study in ('cuts','late','reuse'):
        for case in W.archive(W.HERE,study):
            k=case['k']
            for arm,item in case['arms'].items():
                name=study+'/'+arm
                scores=item['scores']if study=='cuts'else {'':item['score']}
                for tag,row in scores.items():
                    key=name+('/'+tag if tag else '')
                    q[k+'/'+key].append(row['q'])
                    fees[key].append(total(item['charge'],row['fee']))
            if study=='reuse':
                for origin in ('source','misleading'):
                    for task in ('buy','fit','head','strip'):
                        fees['reuse/'+origin+'/'+task].append(case[origin][task])
                fees['reuse/buy'].append(case['tape']['cost'])
            if study=='late':
                fees['late/mutation'].append(case['mutation']['cost'])
                for branch,t in case['tapes'].items():
                    if 'increment' in t:
                        fees['late/buy/'+branch].append(t['increment'])
                if case['late']:
                    subgroup.append([case['g'],k])
                    for arm,item in case['arms'].items():
                        detail[k][arm].append(item['score']['q'])
    require(z['late']==subgroup and z['subset']==detail)
    for key,entries in q.items():
        require(z['scores'][key]==entries and z['means'][key]==math.fsum(entries)/8)
    for key,entries in fees.items():
        require(z['cost'][key]==total(*entries),'cost tables')
    count=0
    for label,record in z['comparisons'].items():
        kind,study,*tail=label.split('/')
        if study not in ('cuts','late','reuse'):
            continue
        left,right=(('/'.join(tail[:2]),'/'.join(tail[2:]))if study=='cuts'else tail)
        base=kind+'/'+study+'/'
        delta=[a-b for a,b in zip(q[base+left],q[base+right],strict=True)]
        mean=math.fsum(delta)/8
        radius=math.sqrt(math.log(2000000)/4)
        require(record==dict(pairs=delta,difference_pp=100*mean,lower=max(-100,(mean-radius)*100),
                upper=min(100,(mean+radius)*100),wins=sum(x>0 for x in delta),losses=sum(x<0 for x in delta)))
        count+=1
    require(count==140 and len(q)==145)
    return dict(grades=sum(map(len,q.values())),comparisons=count,cost_components=len(fees),means=len(q))


def main():
    t=time.process_time()
    source=donors()
    report=dict(cuts=cuts(source),reuse=reuse(source),late=late(source),summary=summary())
    report['reader']=dict(cpu=time.process_time()-t,kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
