"""Independent grouped reduction of the reservation panel. Standard library only."""
import gzip
import hashlib
import json
from collections import Counter
from math import isfinite, log, sqrt
from pathlib import Path
import sys

LAWS = 'Keep Recode Route Reserve Fill'.split()
BUY = 'uniform distinct doubled mix rival atlas two one blind shuffle'.split()
SERVICE = 'retain cache replay fresh incremental'.split()
TAGS = 'learned first deep'.split()
PARENT = dict(joint='real', neutral='real', ordinary='flat', scramble='scrambled')
PAIRS = dict(base='checks', fit='grade', deep='longer', atlas='mapped')
BASIS = 'real flat scrambled zero initial random fresh'.split()
PAIRS.update({s:'go-'+s for s in [*BASIS,*PARENT]})
N = 128*24
EPS = 2e-12


def insist(test, msg):
    if not test:
        raise ValueError(msg)


def same(a, b, label='comparison'):
    if isinstance(b, dict):
        insist(a.keys()==b.keys(), (label, a.keys()^b.keys()))
        for k in b:
            same(a[k], b[k], label+'/'+str(k))
    elif isinstance(b, list):
        insist(len(a)==len(b), label)
        for i,(x,y) in enumerate(zip(a,b)):
            same(x, y, label+'/'+str(i))
    elif isinstance(b, float):
        insist(isfinite(a) and abs(a-b)<=EPS,(label,a,b))
    else:
        insist(a==b,(label,a,b))


def encode(v):
    return json.dumps(v, sort_keys=True, separators=(',',':'), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def sign(v):
    return sha(encode(v))


def omit(v):
    if isinstance(v,dict):
        return {k:omit(x) for k,x in v.items() if k not in ('fit','cost','parent_cost','emission','repair')}
    return v


def fee(n):
    return dict(tokens=14*n, replies=14*n, orders=n, resets=n, actions=16*n)


def paid(t, n=32):
    x,y = t['x'],t['y']
    insist(len(x)==len(y)==n and x[:2]==[[0]*14,[1]+[0]*13], 'purchase')
    for r,k in ((x,25),(y,2)):
        insist(all(len(w)==14 and all(type(i) is int and i in range(k) for i in w) for w in r),'alphabet')
    same(t['sha'],sign([x,y]))
    same(t['prices'],fee(6) if n==6 else {'16':fee(16),'32':fee(32)})
    if n==32:
        same(len(t['log']),32)
        for i,e in enumerate(t['log']):
            same(e['before'], sign([x[:i],y[:i],x[i],e['work']]),'commitment')


def good(a,cap=5):
    insist(all(isfinite(a[k]) and a[k]>=0 for k in ('cpu','wall','kib')), 'clock')
    return a['cpu']<=cap and 0<a['kib']<=524288


def joined(*fees):
    return dict(cpu=sum(f['cpu'] for f in fees),wall=sum(f['wall'] for f in fees),
                kib=max(f['kib'] for f in fees))


def counts(v):
    c,h = v['confusion'],v['head']
    insist(len(c)==len(h)==2 and all(len(r)==2 for r in c)
           and all(type(i) is int and i>=0 for r in c for i in r)
           and sum(map(sum,c))==N and all(i in (0,1) for i in h),'contingency')
    same(v['unavoidable'],sum(map(min,c)))
    hits = c[0][h[0]]+c[1][h[1]]
    a,b = (round(v[s]*N/2) for s in ('full','subset'))
    insist(min(a,b)>=0 and max(a,b)<=N//2,'halves')
    same([v[s] for s in ('q','full','subset','inverse')],
         [hits/N,a*2/N,b*2/N,1-hits/N] if v['ok'] else [0.]*4,'scores')
    same(a+b,hits if v['ok'] else 0,'units')
    return a+b


def band(d,block=1,lo=-1.,hi=1.):
    insist(len(d)==8 and block in (1,2) and all(lo<=x<=hi for x in d),'block support')
    v = d if block==1 else [(a+b)/2 for a,b in zip(d[0::2],d[1::2])]
    mu = sum(v)/len(v)
    w = (hi-lo)*sqrt(log(4000000)/(2*len(v)))
    return dict(paired=d, independent_blocks=v, mean=mu, interval=[max(lo,mu-w),min(hi,mu+w)])


def roles(raw):
    c = [op[2][1:] for op in json.loads(raw)['nodes'] if op[:2]==['gather',0]]
    insist(len(c) in (1,2) and all(len(t)==24 for t in c),'operand width')
    return [list(j) for j in zip(*c)]


def methods(stage):
    simple = dict(base=['oracle','start'], cuts=['intact','merge','spare','sham','restore'],
                  revision=['frozen']+[s+'-cold' for s in 'actual paired idle rebuild suppress repeat'.split()])
    if stage in simple:
        return set(simple[stage])
    names = dict(fit=['first','rival'],deep=['deep','best'],atlas=['direct','atlas']).get(stage,[stage])
    if stage in ('real','flat'):
        names.append(stage+'-rank')
    return set(names+[s+'-cold' for s in names])


class Audit:
    def __init__(self,root):
        self.root = Path(root)
        data = (self.root/'final.json.gz').read_bytes()
        self.ref = json.loads(gzip.decompress(data))
        self.n = Counter()
        self.packet, self.refs, self.history = {},{},{}
        self.ledger = {}
        self.note = dict(report_sha256=sha(data),verified=self.n)
        self.inputs = set()

    def read(self,name,recipient=False):
        data = (self.root/(name+'.json.gz')).read_bytes()
        same(sha(data),self.ref['inputs'][name],name)
        self.inputs.add(name)
        r = json.loads(gzip.decompress(data))
        start = 389700 if recipient else 388700
        same([(t['g'],t['k']) for t in r],[(g,k) for g in range(start,start+8) for k in LAWS],name)
        return r

    def grade(self,v,raw,ok,i,t,n,recipient=False):
        same(v['artifact'],sha(raw.encode()))
        same(v['ok'],ok)
        good(v['cost'])
        insist(0<=v['train_wrong']<=n*14,'paid errors')
        counts(v)
        self.n['graded']+=1
        self.n['ineligible']+=int(not ok)
        key=(recipient,i)
        # The number of positive targets cannot depend on a purchaser or graph.
        tot=sum(c[1] for c in v['confusion'])
        same(tot,self.ledger.setdefault(key,tot))
        # Equal graph and equal prefix imply equal paid and held behavior.
        sig=key+(v['artifact'],t['sha'],n,ok)
        reduced=sign({k:b for k,b in v.items() if k!='cost'})
        same(reduced,self.ledger.setdefault(sig,reduced),'duplicate deployment')
        return v

    def contrast(self,observed,d,block=1,lo=-1.,hi=1.):
        z=band(d,block,lo,hi)
        same(observed,z,'paired')
        self.n['contrasts']+=1
        self.n['four_blocks']+=int(block==2)
        a,b=z['interval']
        self.n['includes_zero']+=int(a<=0<=b)
        self.n['full_support_band']+=int(a==lo and b==hi)

    def table(self,target,models,reference,kind=''):
        same(set(target),set(LAWS))
        panel={}
        for j,k in enumerate(LAWS):
            arms=target[k]
            same(set(arms),set(models),k)
            scores={m:[counts(t) for t in v[j::5]] for m,v in models.items()}
            def delta(m,v):
                return [(a-b)/N for a,b in zip(scores[m],scores[v])]
            for m,rx in models.items():
                z=rx[j::5]
                p=scores[m]
                y=dict(values=[v/N for v in p],q=sum(p)/(8*N),
                       reaches=sum(100*v>=97*N for v in p),invalid=sum(not v['ok'] for v in z),
                       paid_errors=sum(v['train_wrong'] for v in z),head_floor=sum(v['unavoidable'] for v in z))
                for part in ('full','subset'):
                    y[part]=sum(round(t[part]*N/2) for t in z)/(N*4)
                compare={'reference_minus_arm':delta(reference,m)}
                if kind=='reuse':
                    compare['harm_vs_none']=delta('none',m)
                if kind=='cuts' and m in ('merge','spare'):
                    for name in 'sham start rival deep atlas fresh'.split():
                        compare['minus_'+name]=delta(m,name)
                same({a:b for a,b in arms[m].items() if a not in compare},y,m)
                for name,d in compare.items():
                    self.contrast(arms[m][name],d,2 if '-unrelated' in m else 1)
                self.n['strata']+=1
            panel[k]=scores
        return panel

    def replay(self,b,stage,tape,raw,charges):
        repeated=self.read('replay-'+stage+'-'+b)
        for t,r,v in zip(tape,raw,repeated):
            same([v['actions'],v['sha'],v['fit_sha']],[0,t['sha'],sign(omit(r))])
            if stage=='fit':
                same(v['buy'],sign({k:t[k] for k in ('x','y','sha','prices','log')}))
                self.n['buyer_replay_over_cap']+=int(not good(v['buyer_cost'],10))
            same(v['arms'].keys(),r['arms'].keys())
            for m,z in v['arms'].items():
                same(z['artifact'],sha(r['arms'][m]['raw'].encode()))
                self.n['alias_replay_over_cap']+=int(not good(z['cost']))
                self.n['replayed_graphs']+=1
        charges['audit']=sum(z['cost']['cpu'] for z in repeated)
        if stage=='fit':
            charges['audit_buyer']=sum(z['buyer_cost']['cpu'] for z in repeated)

    def panel(self,b,pairs,dest,reference='joint',kind=''):
        same(dest['reference'],reference)
        tape=self.read('tapes-'+b)
        for t in tape:
            paid(t)
        if b=='two':
            self.tape=tape
        caps=['32'] if kind=='late' else ['16','32']
        same(set(dest['table']),set(caps))
        models={n:{} for n in caps}
        bill=dict(acquire=sum(t['cost']['cpu'] for t in tape),actions=32*16*len(tape))
        parent_costs={}
        for stage,file in pairs.items():
            r=self.read(stage+'-'+b)
            z=self.read(file+'-'+b)
            charges=bill[stage]={}
            for i,(t,a,y) in enumerate(zip(tape,r,z)):
                same([a['sha'],y['sha']],[t['sha']]*2)
                same(set(a['arms']),methods(stage),stage)
                same(set(a['arms']),set(y['arms']))
                if kind=='late' and stage=='revision':
                    self.late(t,a,i)
            for m in methods(stage):
                end=['32'] if m.endswith('-cold') else ['16','32']
                costs=[]
                judge=0
                for i,(t,a,y) in enumerate(zip(tape,r,z)):
                    u=a['arms'][m]
                    fee0=u['cost']
                    costs.append(fee0)
                    if stage not in ('revision','base'):
                        same(fee0,joined(u['fit'],u['emission']),'path')
                    if stage in PARENT:
                        p=PARENT[stage]+m[len(stage):]
                        same(u['parent_cost'],parent_costs[p,i])
                        same(u['fit'],joined(u['parent_cost'],u['repair']))
                    if stage in BASIS:
                        parent_costs[m,i]=fee0
                    if (b,m) in (('two','joint'),('two','first'),('rival','deep')):
                        self.packet[m,i]=(t,u)
                    if stage=='cuts':
                        parent=self.packet['joint',i][1]
                        same(parent['fit'],u['fit'])
                        if m in ('intact','restore'):
                            same(parent['raw'],u['raw'])
                    good0=good(fee0) and good(t['cost'],10)
                    g=y['arms'][m]
                    same(set(g),set(end))
                    for n,v in g.items():
                        self.grade(v,u['raw'],good0,i,t,int(n))
                        judge+=v['cost']['cpu']
                        if n in caps:
                            models[n].setdefault(m,[]).append(v)
                charges[m]=dict(fit=sum(f['cpu'] for f in costs),judge=judge,
                                peak=max(f['cpu'] for f in costs),kib=max(f['kib'] for f in costs))
            if stage in PARENT:
                charges['additional_cpu']=sum(u[s]['cpu'] for a in r for u in a['arms'].values()
                                             for s in ('emission','repair'))
            if not kind and stage in ('fit','real','joint'):
                self.replay(b,stage,tape,r,charges)
                for ms in models.values():
                    for m in methods(stage)&ms.keys():
                        ms['audit-'+m]=ms[m]
        if kind=='late':
            bill.update(branches=sum(c['cost']['cpu'] for c in self.twins))
            for s in ('neutral','twin','replay'):
                bill[s]=sum(c['bill'][s]['actions'] for c in self.twins)
        if kind=='cuts':
            for n,ms in models.items():
                src=self.refs[n]
                for m in 'start rival deep atlas fresh deep-cold'.split():
                    if m in src:
                        ms[m]=src[m]
                for m in ('intact','sham','restore'):
                    for v,w in zip(ms[m],src['joint']):
                        for field in ('q','head','prediction','train_wrong','goal'):
                            same(v[field],w[field])
        elif b=='two':
            self.refs=models
        same(dest['cost'],bill,b)
        return {n:self.table(dest['table'][n],models[n],reference,kind) for n in caps}

    def late(self,t,a,i):
        v=self.twins[i]
        same(v['bill'],dict(twin=fee(8),neutral=fee(16),replay=fee(0)))
        arms=a['arms']
        for tag in ('actual','idle','repeat','paired'):
            steps=a['trace'][tag]
            same([u['n'] for u in steps],[24,32])
            prior=arms['frozen']['cost']
            old=sha(arms['frozen']['raw'].encode())
            for step in steps:
                same(step['earlier'],old)
                old=step['candidate'] if step['proposed']<step['incumbent'] else old
                same(step['choice'],old)
                prior=joined(prior,step['cost'])
                if tag=='actual' and step['n']==24:
                    same(prior,arms['suppress-cold']['cost'])
                    same(old,sha(arms['suppress-cold']['raw'].encode()))
            same(prior,arms[tag+'-cold']['cost'])
            same(old,sha(arms[tag+'-cold']['raw'].encode()))
        if t['k'] in ('Reserve','Fill'):
            same(a['first'],[24+i//5,2 if t['k']=='Reserve' else 1])
        self.n['late_rebuild_identical']+=arms['actual-cold']['raw']==arms['rebuild-cold']['raw']

    def transfer(self):
        orders,fits,labels,messages,repeats=[self.read(s,True) for s in
             ('recipient-orders','recipient-fit','recipient-results','messages','recipient-restore')]
        src=self.ref['reuse']
        same(src['reference'],'learned-intact')
        names=[t+'-'+m for t in TAGS for m in ('intact','restored','rotate','unrelated')]
        models={m:[] for m in ['none','deleted','longer']+names+[v+'-always' for v in names]}
        notes=dict(donor_full_buyer_cpu={},judge_cpu={},regrade_cpu=0.,adopt=Counter(),
                   worse_than_none=Counter(),worst_loss_hits=Counter(),missed_improvement=Counter())
        self.note['transfer']=notes
        for i,(t,a,g,msg,repeat) in enumerate(zip(orders,fits,labels,messages,repeats)):
            paid(t,6)
            same([r['sha'] for r in (a,g,repeat)],[t['sha']]*3)
            same(repeat['actions'],0)
            same(sorted(t['binding']),list(range(1,25)))
            same(set(a['selection']),set(names))
            arms=a['arms']
            same(arms.keys(),models.keys())
            same(g['arms'].keys(),arms.keys())
            same(arms['none'],arms['deleted'])
            for m,v in arms.items():
                score=g['arms'][m]
                models[m].append(self.grade(score,v['raw'],good(v['cost']) and good(t['cost'],10),i,t,6,True))
            same(set(repeat['result']),set(TAGS))
            same(set(msg['packets']),set(TAGS))
            for donor,arm in zip(TAGS,['joint','first','deep']):
                order,graph=self.packet[arm,i]
                p=msg['packets'][donor]
                data=bytes(q for slot in roles(graph['raw']) for q in slot)
                same(p['data'],data.hex())
                same(p['size'],len(data))
                same(p['fee'],fee(16))
                same(p['source'],sha(graph['raw'].encode()))
                same(p['prefix'],sign([order['x'][:16],order['y'][:16]]))
                same(p['discovery'],graph['cost'])
                same(p['buyer'],order['cost'])
                j=(i//5 ^ 1)*5+i%5
                other=bytes.fromhex(messages[j]['packets'][donor]['data'])
                turn=7*len(data)//24
                same(len(other),len(data))
                for tag,payload in zip(['intact','restored','rotate','unrelated'],
                                       [data,data,data[turn:]+data[:turn],other]):
                    key=donor+'-'+tag
                    event=a['selection'][key]
                    same([event['bytes'],event['packet']],[len(payload),sha(payload)])
                    same(event['adopt'],event['miss']<event['before'])
                    dest=arms[key+'-always']
                    slots=roles(dest['raw'])
                    same(bytes(q for slot in t['binding'] for q in slots[slot-1]),payload)
                    same(arms[key]['raw'],(dest if event['adopt'] else arms['none'])['raw'])
                    total=joined(a['early']['cost'],arms['none']['cost'],event['cost'])
                    same(total,arms[key]['cost'])
                    same(total,dest['cost'])
                    gain=counts(g['arms'][key])-counts(g['arms']['none'])
                    unconditional=counts(g['arms'][key+'-always'])-counts(g['arms']['none'])
                    notes['adopt'][key]+=event['adopt']
                    notes['worse_than_none'][key]+=gain<0
                    notes['worst_loss_hits'][key]=max(notes['worst_loss_hits'][key],-gain)
                    notes['missed_improvement'][key]+=unconditional>gain
                restored=donor+'-restored'
                check=repeat['result'][donor]
                same(check['audit'],{k:v for k,v in a['selection'][restored].items() if k!='cost'})
                same(set(check['judged']),{'deleted',restored,restored+'-always'})
                for m,w in check['judged'].items():
                    q=g['arms'][m]
                    same(w['sha'],sign({k:v for k,v in q.items() if k!='cost'}))
                    same(w['q'],q['q'])
                    notes['regrade_cpu']+=w['cost']['cpu']
        for donor in TAGS:
            ps=[d['packets'][donor] for d in messages]
            same(src['donors'][donor],dict(bytes=sum(p['size'] for p in ps),
                 discovery=sum(p['discovery']['cpu'] for p in ps),sender=sum(p['cost']['cpu'] for p in ps)))
            notes['donor_full_buyer_cpu'][donor]=sum(p['buyer']['cpu'] for p in ps)
        same(src['actions'],sum(t['prices']['actions'] for t in orders))
        same(src['restoration'],sum(s['cost']['cpu'] for r in repeats for s in r['result'].values()))
        same(src['receiver'],{m:sum(t['arms'][m]['cost']['cpu'] for t in fits) for m in models})
        same(src['buy'],sum(t['cost']['cpu'] for t in orders))
        notes['judge_cpu']={m:sum(v['cost']['cpu'] for v in vals) for m,vals in models.items()}
        panel=self.table(src['table'],models,'learned-intact','reuse')
        notes['hits']={k:{m:sum(v) for m,v in panel[k].items() if m in ('none','longer') or
                       m.endswith('-intact')} for k in LAWS}

    def service(self):
        grade=self.read('service-results')
        self.note['service']={}
        for mode,indices in [('stream',[4,8,16,32]),('once',[32])]:
            src=self.ref['service'][mode]
            same(src['reference'],'retain')
            same(set(src['cost']),set(SERVICE))
            caps=list(map(str,indices))
            same(set(src['table']),set(caps))
            models={n:{m:[] for m in SERVICE} for n in caps}
            reference={}
            means={}
            diag={}
            for m in SERVICE:
                logs=self.read('service-'+m+'-'+mode)
                charged=[]
                totals=[]
                for i,(r,t,g) in enumerate(zip(logs,self.tape,grade)):
                    same([r['method'],r['mode'],r['sha'],g['sha']],[m,mode,t['sha'],t['sha']])
                    same(set(g['results'][mode]),set(SERVICE))
                    same(set(g['results'][mode][m]),set(caps))
                    same(set(r['records']),set(caps))
                    cost=0.
                    for n in indices:
                        step=r['records'][str(n)]
                        v=g['results'][mode][m][str(n)]
                        charged.append(step)
                        cost+=step['cost']['cpu']
                        same(step['cumulative'],cost)
                        same(step['prices'],fee(n))
                        same(step['observed'],sign([t['x'][:n],t['y'][:n]]))
                        if step['search']:
                            same(step['search']['origin'],step['observed'])
                        ok=good(step['cost']) and good(t['cost'],10) and cost<=5*len(indices)
                        same(step['ok'],ok)
                        u=step['program']
                        same(u['head'],v['head'])
                        same(step['send'],len(encode(u)))
                        same(step['reply'],sign(u))
                        if n>=16 and (m=='fresh' or (mode=='once' and m!='incremental')):
                            identity=self.refs[str(n)]['joint' if n==16 else 'joint-cold'][i]
                            for field in ('head','artifact','prediction'):
                                same(identity[field],v[field],'fresh service')
                            self.n['service_reference_matches']+=1
                        if m=='retain':
                            reference[i,n]=step
                        if m in ('cache','replay'):
                            same([step[z] for z in ('hit','reply','loss')],
                                 [reference[i,n][z] for z in ('hit','reply','loss')])
                        if m=='replay':
                            same(step['steps'],[{z:reference[i,j][z] for z in
                                 ('reply','search','loss','hit','checked','stored','send')} for j in indices if j<=n])
                        models[str(n)][m].append(self.grade(v,u['graph']['raw'],ok,i,t,n))
                    totals.append(cost+t['cost']['cpu'])
                means[m]=[sum(totals[j:j+5])/5 for j in range(0,40,5)]
                claim=src['cost'][m]
                basic=dict(total=sum(totals),groups=means[m],cpu=sum(z['cost']['cpu'] for z in charged),
                           judge=sum(g['cost']['cpu'] for d in models.values() for g in d[m]),
                           hits=sum(z['hit'] for z in charged),failures=sum(not z['ok'] for z in charged),
                           stored=max(z['stored'] for z in charged))
                same({k:v for k,v in claim.items() if k!='margin'},basic,'service fees')
                seconds=[.9*x-y for x,y in zip(means[m],means['retain'])]
                cap=10+5*len(indices)
                self.contrast(claim['margin'],seconds,1,-cap,.9*cap)
                diag[m]=dict(total=basic['total'],solver=basic['cpu'],margin=sum(seconds)/8,
                    target_misses=sum(counts(w)*100<97*N for v in models.values() for w in v[m]))
            self.note['service'][mode]=diag
            for n,d in models.items():
                self.table(src['table'][n],d,'retain')

    def run(self):
        ref=self.ref
        same(set(ref['buyers']),set(BUY))
        same(ref['radius'],sqrt(log(4e6)/4))
        panels={b:self.panel(b,PAIRS,ref['buyers'][b]) for b in BUY}
        for n in ('16','32'):
            for k in LAWS:
                a=ref['acquisition'][n][k]
                same(set(a),set(BUY))
                for b,s in panels.items():
                    target=panels['two'][n][k]['joint']
                    self.contrast(a[b],[(x-y)/N for x,y in zip(target,s[n][k]['joint'])])
        self.note['joint_hits']={b:[[sum(s[n][k]['joint']) for n in ('16','32')]
                                  for k in ('Reserve','Fill')] for b,s in panels.items()}
        def gap(law):
            choices={m:sum(v) for m,v in law.items() if m not in ('joint','oracle') and not m.startswith('audit-')}
            return sum(law['joint'])-max(choices.values())
        self.note['joint_gap_hits']={b:[[gap(s[n][k]) for n in ('16','32')]
                                     for k in ('Reserve','Fill')] for b,s in panels.items()}
        self.note['acquisition_cpu']={b:ref['buyers'][b]['cost']['acquire'] for b in BUY}
        cuts=self.panel('two',{'cuts':'graded-cuts'},ref['cuts'],'intact','cuts')
        self.twins=self.read('twins-late')
        late=self.panel('late',dict(revision='revise',fit='grade',deep='longer'),ref['late'],'actual-cold','late')
        self.note['late_hits']={k:{m:sum(v) for m,v in late['32'][k].items()} for k in LAWS}
        self.note['cuts_32_hits']={k:{m:sum(v) for m,v in cuts['32'][k].items()} for k in ('Reserve','Fill')}
        self.service()
        self.transfer()
        same(set(ref['inputs']),self.inputs)
        same(ref['contrasts'],self.n['contrasts'])
        insist(self.n['contrasts']<=100000,'family size')
        self.n['inputs']=len(self.inputs)
        return self.note


if __name__=='__main__':
    print(json.dumps(Audit(sys.argv[1] if len(sys.argv)>1 else 'reserve').run(),
                     sort_keys=True,indent=1,allow_nan=False))
