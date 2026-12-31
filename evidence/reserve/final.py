"""Paired study readback. This program never chooses an installed arm."""
from math import fsum, log, sqrt
from .records import read, pack, digest, path, commit_once, require, canonical, FIRST, NAMES, eligible
from .effects import BUYERS, RADIUS, check_replay
from .propose import MODES
from .exchange import SOURCE
from .replay import exact
from .port import prices
from .service import METHODS, CAPS

ALL = BUYERS + ('two', 'one', 'blind', 'shuffle')
PAIRS = [('base','checks'),('fit','grade'),('deep','longer'),('atlas','mapped')]
PAIRS += [(s,'go-'+s) for s in (*MODES,*SOURCE)]


class Report:
    def __init__(self):
        self.locks = {}
        self.intervals = 0

    def get(self, name, offset=0):
        self.locks[name] = digest(path(name).read_bytes())
        return read(name, FIRST+offset)

    def paired(self, a, b, low=-1., high=1., block=1):
        require(len(a)==len(b)==8 and block in (1,2),'units')
        v = [x-y for x,y in zip(a,b)]
        d = fsum(v)/8
        # Unrelated packets pair adjacent groups through XOR 1.
        group = [fsum(v[j:j+block])/block for j in range(0,8,block)]
        radius = RADIUS*sqrt(block)*(high-low)/2
        require(all(low<=x<=high for x in v),'contrast support')
        self.intervals += 1
        return dict(mean=d, paired=v, independent_blocks=group,
                    interval=[max(low,d-radius),min(high,d+radius)])

    def stats(self, rows, ref, unrelated=False):
        q = [x['q'] for x in rows]
        require(len(rows)==8 and all(0<=a<=1 for a in q),'score')
        return dict(q=fsum(q)/8, values=q, full=fsum(t['full'] for t in rows)/8,
                    subset=fsum(t['subset'] for t in rows)/8,
                    reaches=sum(a>=.97 for a in q), invalid=sum(not t['ok'] for t in rows),
                    paid_errors=sum(t['train_wrong'] for t in rows),
                    head_floor=sum(t['unavoidable'] for t in rows),
                    reference_minus_arm=self.paired(ref,q,block=2 if unrelated else 1))

    def table(self, groups, ref, n):
        out = {}
        for law in NAMES:
            arms = [d for (g,k),d in groups.items() if k==law]
            require(len(arms)==8 and all(set(d)==set(arms[0]) for d in arms),'membership')
            reference = [d[ref][n]['q'] for d in arms]
            out[law] = {m:self.stats([d[m][n] for d in arms],reference,'unrelated' in m)
                        for m in arms[0] if n in arms[0][m]}
        return out

    def panel(self, buyer, pairs, ref, caps=('16','32'), prior=None):
        tapes = self.get('tapes-'+buyer)
        out = {key:{} for key in tapes}
        for t in tapes.values():
            require(t['sha']==digest(canonical([t['x'],t['y']])) and
                    t['prices']=={str(n):prices(n) for n in (16,32)},'tape')
        bill = {'acquire':sum(t['cost']['cpu'] for t in tapes.values()),
                'actions':sum(t['prices']['32']['actions'] for t in tapes.values())}
        for stage,grade in pairs:
            raw = self.get(stage+'-'+buyer)
            labels = self.get(grade+'-'+buyer)
            fees = {}
            for key,row in raw.items():
                graded = labels[key]
                require(row['sha']==graded['sha']==tapes[key]['sha'],'tape mismatch')
                require(row['arms'].keys()==graded['arms'].keys(),'ungraded model')
                for m,a in row['arms'].items():
                    z = graded['arms'][m]
                    require(m not in out[key] and set(z)==({'32'} if m.endswith('-cold') else {'16','32'}),
                            'arm coverage')
                    ok = eligible(a['cost']) and eligible(tapes[key]['cost'],10)
                    require(all(v['artifact']==digest(a['raw'].encode()) and v['ok']==ok
                                for v in z.values()),'deployment')
                    fees.setdefault(m,[]).append((a['cost'],fsum(v['cost']['cpu'] for v in z.values())))
                    out[key][m] = z
            # Charge the whole path per arm. Do not sum shared search between arms.
            bill[stage] = {m:dict(fit=fsum(a['cpu'] for a,_ in vals),
                           judge=fsum(c for _,c in vals), peak=max(a['cpu'] for a,_ in vals),
                           kib=max(a['kib'] for a,_ in vals)) for m,vals in fees.items()}
            if stage in SOURCE:
                bill[stage]['additional_cpu'] = fsum(a['repair']['cpu']+a['emission']['cpu']
                    for row in raw.values() for a in row['arms'].values())
            if buyer!='late' and stage in ('fit','real','joint'):
                repeated = self.get('replay-'+stage+'-'+buyer)
                bill[stage]['audit'] = check_replay(raw,repeated)
                for key,row in raw.items():
                    require(digest(canonical(exact(row)))==repeated[key]['fit_sha'],'replay path')
                    for m in row['arms']:
                        out[key]['audit-'+m] = out[key][m]
                if stage=='fit':
                    bill[stage]['audit_buyer'] = fsum(r['buyer_cost']['cpu'] for r in repeated.values())
        if prior is not None:
            for key,arms in out.items():
                for n in caps:
                    for m in ('artifact','prediction','head'):
                        v = prior[key]['joint'][n][m]
                        require(v==arms['intact'][n][m]==arms['restore'][n][m],'restoration')
                    require(v==arms['sham'][n]['head'] and
                            arms['intact'][n]['prediction']==arms['sham'][n]['prediction'],'sham')
                for m in ('start','rival','deep','atlas','fresh','deep-cold'):
                    arms[m] = prior[key][m]
        result = dict(cost=bill,reference=ref,table={n:self.table(out,ref,n) for n in caps})
        return result,out

    def transfer(self):
        orders,raw,grades,audits,packets = (self.get(s,1000) for s in
            ('recipient-orders','recipient-fit','recipient-results','recipient-restore','messages'))
        out = {}
        for key,t in orders.items():
            r = grades[key]['arms']
            require(t['sha']==digest(canonical([t['x'],t['y']]))==raw[key]['sha']==grades[key]['sha']
                    ==audits[key]['sha'] and t['prices']==prices(6) and audits[key]['actions']==0,'recipient')
            for m,v in r.items():
                a = raw[key]['arms'][m]
                require(digest(a['raw'].encode())==v['artifact'] and
                        (eligible(a['cost']) and eligible(t['cost'],10))==v['ok'],'bound deployment')
            for tag,e in audits[key]['result'].items():
                for m,check in e['judged'].items():
                    require(digest(canonical({j:v for j,v in r[m].items() if j!='cost'}))
                            ==check['sha'],'receiver prediction')
                for field in ('artifact','prediction','head'):
                    require(r[tag+'-intact'][field]==r[tag+'-restored'][field] and
                            r['deleted'][field]==r['none'][field],'restored packet')
            out[key] = {m:{'6':v} for m,v in r.items()}
        table = self.table(out,'learned-intact','6')
        for methods in table.values():
            for m,v in methods.items():
                v['harm_vs_none'] = self.paired(methods['none']['values'],v['values'],
                                                block=2 if 'unrelated' in m else 1)
        fees = {m:fsum(v['arms'][m]['cost']['cpu'] for v in raw.values()) for m in r}
        donors = {}
        for m in ('learned','first','deep'):
            pp = [d['packets'][m] for d in packets.values()]
            donors[m] = dict(bytes=sum(d['size'] for d in pp), sender=fsum(d['cost']['cpu'] for d in pp),
                             discovery=fsum(d['discovery']['cpu'] for d in pp))
        return dict(table=table,reference='learned-intact',receiver=fees,donors=donors,
                    buy=fsum(v['cost']['cpu'] for v in orders.values()),actions=40*96,
                    restoration=fsum(v['cost']['cpu'] for z in audits.values() for v in z['result'].values()))

    def service(self):
        buyers = self.get('tapes-two')
        grades = self.get('service-results')
        output = {}
        for c,steps in [('stream',CAPS),('once',(32,))]:
            results = {k:v['results'][c] for k,v in grades.items()}
            quality = {n:self.table(results,'retain',str(n)) for n in steps}
            bill = {}
            for m in METHODS:
                t = self.get('service-'+m+'-'+c)
                records = [v for d in t.values() for v in d['records'].values()]
                require(len(records)==40*len(steps),'deadlines')
                total = [fsum(t[g,k]['records']['32']['cumulative']+buyers[g,k]['cost']['cpu']
                              for k in NAMES)/5 for g in range(FIRST,FIRST+8)]
                bill[m] = dict(cpu=fsum(r['cost']['cpu'] for r in records),
                               failures=sum(not r['ok'] for r in records),hits=sum(r['hit'] for r in records),
                               stored=max(r['stored'] for r in records), total=fsum(total)*5, groups=total,
                               judge=fsum(v['cost']['cpu'] for d in results.values() for v in d[m].values()))
            cap = 10+5*len(steps)
            for m,v in bill.items():
                v['margin'] = self.paired([.9*x for x in v['groups']],bill['retain']['groups'],-cap,.9*cap)
            output[c] = dict(reference='retain',table=quality,cost=bill)
        return output

    def compute(self):
        buyers = {}
        for b in ALL:
            buyers[b],rows = self.panel(b,PAIRS,'joint')
            if b=='two':
                base = rows
        cuts,_ = self.panel('two',[('cuts','graded-cuts')],'intact',prior=base)
        for laws in cuts['table'].values():
            for arms in laws.values():
                for edit in ('merge','spare'):
                    for m in ('sham','start','rival','deep','atlas','fresh'):
                        arms[edit]['minus_'+m] = self.paired(arms[edit]['values'],arms[m]['values'])
        late,_ = self.panel('late',[('revision','revise'),*PAIRS[1:3]],'actual-cold',('32',))
        branches = self.get('twins-late')
        for s in ('neutral','replay','twin'):
            late['cost'][s] = sum(r['bill'][s]['actions'] for r in branches.values())
        late['cost']['branches'] = fsum(r['cost']['cpu'] for r in branches.values())
        reuse = self.transfer()
        service = self.service()
        purchase = {n:{k:{b:self.paired(buyers['two']['table'][n][k]['joint']['values'],
                                    buyers[b]['table'][n][k]['joint']['values']) for b in ALL}
                       for k in NAMES} for n in ('16','32')}
        require(self.intervals<=100000,'multiplicity')
        return dict(radius=RADIUS,contrasts=self.intervals,buyers=buyers,acquisition=purchase,
                    cuts=cuts,late=late,reuse=reuse,service=service,inputs=self.locks)


if __name__=='__main__':
    data = Report().compute()
    commit_once(path('final'),pack(data))
    print(len(data['inputs']),data['contrasts'],data['radius'])
    for b,v in data['buyers'].items():
        for law in ('Reserve','Fill'):
            print(b,law,end=' ')
            for n in ('16','32'):
                d = v['table'][n][law]
                rivals = [m for m in d if m not in ('oracle','joint') and not m.startswith('audit-')]
                top = max(rivals,key=lambda m:d[m]['q'])
                print(round(d['joint']['q']*100,3),top,round(d[top]['q']*100,3),end=' ')
            print()
