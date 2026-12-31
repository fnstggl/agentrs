"""Sequential prefix requests to the learned conditional writer."""
from math import sqrt,log
from time import process_time
import torch
from . import pooled,compose
from .acquire import ROOT, read, measure, restart
from .host import effects,source,goals,charges
from .judge import grade
from .train import writer,fingerprint
from lab.alias_writer import history,features,quantize
from lab.aliases import execute,fit
from work.route import require,digest,canonical,commit_once

METHODS = ('retain','memo','arithmetic','fresh')


def change(post,w,z):
    post.update(pooled.form(w),z)
    k = max(range(4),key=post.ordermass.__getitem__)
    mass = [sum(m for m,g in zip(post.masses,post.groups) if g[0]==k and g[1]==j) for j in (0,1)]
    return k,int(mass[1]>mass[0])


def vector(obs):
    if not obs:
        return torch.zeros(1,79,2)
    v = torch.tensor(obs,dtype=torch.float32)
    return history(features(v[None,:,0].long()),2*((v[None,:,1]+1)*.5)-1,v[None,:,2])


class Service:
    def __init__(self,method,model):
        self.method,self.model = method,model
        self.previous = None
        self.rows = []
        self.seen = 0
        self.cache = {}

    @torch.no_grad()
    def request(self,k,sign,x,y):
        new = self.method=='fresh' or self.previous!=(k,sign)
        if new:
            self.rows,self.seen = [],0
        forms = list(map(pooled.form,x[self.seen:])) if k>=2 else []
        self.rows.extend(compose.measurements(k,sign,forms,y[self.seen:]) if k>=2 else [])
        added = len(forms)
        self.seen,self.previous = len(x),(k,sign)
        inputs = vector(self.rows) if k>=2 else None
        key = (k,inputs.numpy().tobytes() if inputs is not None else b'')
        hit = key in self.cache
        if hit:
            raw = self.cache[key]
        else:
            co = quantize(self.model(inputs))[0].tolist() if k>=2 else None
            raw = compose.encode(k,co)
            if self.method=='retain':
                self.cache.clear()
            if self.method in ('retain','memo'):
                self.cache[key] = raw
        z = execute(raw,x)
        head = fit(z,y)
        blob = raw.encode()
        cost = len(canonical(self.rows))+sum(len(addr[1])+1+len(v) for addr,v in self.cache.items())
        if self.method=='fresh':
            self.rows,self.seen = [],0
            cost = 0
        return raw,dict(added=added,hit=hit,writer_calls=int(not hit and k>=2),stored=cost,
                        program=digest(blob),head=head,bytes=len(blob),paid=''.join(map(str,z)))


def run(model,g,k,tape,ref):
    post,init = measure(pooled.Posterior)
    order = list(METHODS)
    rotate = ((g-96100)*5+('Keep','Flip','Clear','Subscribe','Share').index(k))%4
    order = order[rotate:]+order[:rotate]
    records = {}
    for schedule in ('repeated','last'):
        records[schedule] = {}
        for name in order:
            service,setup = measure(Service,name,model)
            records[schedule][name] = dict(setup=setup,service=service,deadlines=[])
    x,y,common = [],[],[]
    checkpoint = 0
    grades = []
    judging = 0.
    for word,z in zip(tape['x'],tape['y'],strict=True):
        x.append(word)
        y.append(z)
        (law,sign),t = measure(change,post,word,z)
        common.append(t)
        n = len(x)
        if n not in (4,8,16,32):
            continue
        baseline = None
        for label in (('repeated','last') if n==32 else ('repeated',)):
            for name,item in records[label].items():
                (raw,detail),elapsed = measure(item['service'].request,law,sign,x,y)
                if baseline is None:
                    baseline = raw,detail
                require(raw==baseline[0] and detail['head']==baseline[1]['head'],'changed decision')
                first = checkpoint if label=='repeated' else 0
                total = elapsed['cpu']+sum(o['cpu'] for o in common[first:])
                if first==0:
                    total += init['cpu']+item['setup']['cpu']
                require(total<=10 and elapsed['kib']<=4194304,'deadline')
                item['deadlines'].append(dict(detail,n=n,cost=elapsed,cpu=total))
        checkpoint = n
        start = process_time()
        words = goals(g)
        target = [effects(source(g,k),b)[1] for b in words]
        result = grade(baseline[0],x,y,words,target)
        require(result['paid']==baseline[1]['paid'] and result['head']==baseline[1]['head'],'head')
        if n>=16:
            require(result==ref['arms']['live']['16' if n==16 else 'cold'],'locked choice')
        grades.append(dict(n=n,result=result,prices=charges(x)))
        judging += process_time()-start
    for label in records.values():
        for item in label.values():
            item.pop('service')
            require(sum(z['cpu'] for z in item['deadlines'])<60,'cumulative cap')
    buffers = sum(v.nbytes for v in (post.errors,post.bank,post.freq,post.rules))
    return dict(g=g,k=k,buyer='delayed',order=order,records=records,grades=grades,
                prior=init,common=common,buffers=buffers,judging=judging)


def summarize(rows):
    for label in ('repeated','last'):
        for m in METHODS:
            v = [s for r in rows for s in r['records'][label][m]['deadlines']]
            print(label,m,len(v),sum(h['cpu'] for h in v),sum(h['cost']['cpu'] for h in v),
                  sum(h['hit'] for h in v),sum(h['writer_calls'] for h in v),max(h['stored'] for h in v))
    print('95% CPU radius',60*sqrt(2*log(40*6)/8))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,price = measure(writer,'true',3000)
    init = ROOT/'service-start.json'
    if not init.exists():
        commit_once(init,canonical(dict(cost=price,model=fingerprint(net),
                    weights=sum(p.element_size()*p.numel() for p in net.parameters())))+b'\n')
    t,r = [{(v['g'],v['k']):v for v in read(stage,'delayed')} for stage in ('tapes','written')]
    restart('service','delayed',lambda _,g,k:run(net,g,k,t[g,k]['data'],r[g,k]),ordinary=summarize)
