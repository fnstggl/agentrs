"""Recompute the active service comparison from historical receipts and graph choices."""
import json
import math
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import rollup_check as q
else:
    import rollup_check as q

m = q.m
SOURCES = ('direct','hybrid','native')
MODES = ('rebuild','cache','increment')
ARMS = [s+'/'+v for s in SOURCES for v in MODES]+['native/cold']
SCHEDULES = {'16':(16,32),'32':(32,)}
LIMIT = 2**20


def get(p):
    return json.loads(p.read_bytes())


def charge(history,fields):
    return [sum(history[k][i] for k in fields) for i in (0,1)]


def slate(trees,x,y):
    costs,signs = [],[]
    for tree in trees:
        s,e = m.orientation(m.arithmetic(tree,x),y)
        signs.append(s)
        costs.append(min(e))
    return costs,signs


def check_history(root,name,lock):
    tape,paid = get(root/'active'/name)
    frozen,expense = get(root/'writer'/'active'/name)
    x,y = tape['x'],tape['y']
    m.check(len(x)==len(y)==32 and frozen['spec']==lock,'selection record')
    for n in (16,32):
        tag = tape['locks'][str(n)]['prefix']
        m.check(tag==q.sha([x[:n],y[:n]]) and (n==32 or tag==frozen['prefix']),'prefix')
    x,y = np.array(x),np.array(y)
    live,t = frozen['arms']['live'],expense['live']
    seeds,proposal = live['seeds'],live['proposal']
    m.check(len(seeds)==96 and q.sha(seeds)==proposal['trees'],'proposal digest')
    costs,signs = slate(seeds,x[:16],y[:16])
    q.same([proposal['costs'],proposal['signs']],[costs,signs],'writer options')
    i = costs.index(min(costs))
    m.check(i==proposal['winner'] and live['direct']['tree']==seeds[i],'direct minimum')
    graphs = dict(direct=live['direct'],hybrid=live['hybrid'])
    prices = dict(direct=charge(t,['generate','check']),hybrid=charge(t,['generate','check','native']))
    for label,n in [('native',16),('cold',32),('hybrid',16)]:
        if label=='hybrid':
            info = live['bank']
        else:
            graphs[label] = tape['locks'][str(n)]['graphs']['search']
            prices[label] = paid['fit'+str(n)]
            info = tape['bank'][str(n)]
        costs,signs = slate(info['survivors'],x[:n],y[:n])
        q.same([info['costs'],info['signs']],[costs,signs],'optimizer options')
        m.check(costs[0]==min(costs) and graphs[label]['tree']==info['survivors'][0],
                'optimizer selection')
    return x,y,graphs,prices


def evaluate(x,y,goals,graph):
    tree = graph['tree']
    metadata,body = q.image(tree)
    q.same(metadata,graph,'lock bytes and dimensions')
    def apply(data):
        pred = m.arithmetic(tree,data)
        m.check(np.array_equal(m.d01(body,data),pred),'interpreter')
        return pred
    values = apply(x)
    _,prefix = m.orientation(values[:16],y[:16])
    _,later = m.orientation(values[16:],y[16:])
    raw = q.encode(body)
    m.check(q.sha(raw)==graph['sha'],'serialized bytes')
    answer = {}
    for n,(query,truth) in goals.items():
        sign,errors = m.orientation(values[:n],y[:n])
        if n==32:
            m.check(errors==[a+b for a,b in zip(prefix,later)],'additive sign statistics')
        pred = sign*apply(query)
        miss = np.abs(pred-truth)
        grade = dict(hits=int(np.sum(miss==0)),last=int(np.sum(miss[:,-1]==0)),
                     loss=int(miss.sum()),complete=int(np.sum(miss.max(1)==0)),
                     answers=q.sha(pred.astype('<i2').tobytes()))
        answer[n] = dict(sha=q.sha(raw),errors=errors,sign=sign,n=n,
                         inputs=q.sha(query.tolist()),raw=grade)
    return raw,answer


def exceeded(used,write,peak,previous):
    return previous or used>4.0 or write>LIMIT or peak>LIMIT


def stream(records,arm,deadlines,plans,prices):
    method,mode = arm.split('/')
    spent,stored,failed = 0.,b'',False
    for n,(result,bill) in zip(deadlines,records,strict=True):
        label = 'cold' if mode=='cold' and n==32 else method
        raw,forecast = plans[label]
        data = forecast[n]
        fee = [0.,0.] if stored else prices[label]
        first = 16 if stored and mode=='increment' else 0
        if stored:
            saved,at,carry = json.loads(stored)
            m.check(saved==raw.decode(),'read body changed')
            if first:
                m.check(at==16 and carry==forecast[16]['errors'],'read head changed')
        if mode=='increment':
            payload = q.encode([raw.decode(),n,data['errors']])
        elif mode=='cache':
            payload = q.encode([raw.decode(),None,None])
        else:
            payload = b''
        for pair in (bill['deploy'],bill['judge'],fee):
            m.check(len(pair)==2 and all(type(t) in (float,int) and 0<=t<math.inf for t in pair),
                    'time receipt')
        peak = bill['peak_kib']
        m.check(type(peak) is int and peak>0,'peak RSS')
        spent += fee[0]+bill['deploy'][0]
        failed = exceeded(spent,len(payload),peak,failed)
        expected = dict(selection=fee,deploy=bill['deploy'],read=len(stored),write=len(payload),
                        program=len(raw),peak_kib=peak,judge=bill['judge'],cumulative=spent)
        q.same(bill,expected,'state or charges')
        realized = {k:0 if failed else data['raw'][k] for k in ('last','hits','complete')}
        q.same(result,dict(data,from_row=first,failed=failed,**realized),'forecast or cutoff')
        stored = payload


def totals(batch,n):
    r,b = zip(*batch)
    out = {k:sum(v[k] for v in r) for k in ('last','hits','complete','failed')}
    out.update(n=n,max_memory_kib=max(v['peak_kib'] for v in b),
               largest=max(v['write'] for v in b),
               cpu=round(sum(v['cumulative'] for v in b),6),
               current_deploy_cpu=round(sum(v['deploy'][0] for v in b),6))
    return out


def run(root):
    spec = get(root/'writer/active/key')
    m.check(spec['buyer']=='active','buyer')
    base = get(root/'active/key')
    m.check(all(spec['files'][name]==base[name] for name in q.BASE),'base identifiers')
    receipt = get(root/'service.json')
    rows = receipt['rows']
    m.check(len(rows)==80,'complete cases')
    maximum,checks = 0.,0
    flips = dict.fromkeys(SOURCES,0)
    for i,cell in enumerate(rows):
        g,k = divmod(i,5)
        kind = m.KINDS[k]
        x,y,graphs,prices = check_history(root,f'{g}-{kind}.json',q.sha(spec))
        target,s = m.device(g,kind)
        m.check(np.array_equal(s*m.arithmetic(target,x),y),'measured evidence')
        goals = {}
        for n in (16,32):
            query = np.array(m.draw(9745102+64*g+n,64,13))
            goals[n] = (query,s*m.arithmetic(target,query))
        plans = {a:evaluate(x,y,goals if a!='cold' else {32:goals[32]},t)
                 for a,t in graphs.items()}
        for a in SOURCES:
            answers = plans[a][1]
            flips[a] += int(answers[16]['sign']!=answers[32]['sign'])
        m.check(set(cell)==set(SCHEDULES),'deadlines')
        for first,deadlines in SCHEDULES.items():
            m.check(set(cell[first])==set(ARMS),'comparison arms')
            for arm,records in cell[first].items():
                stream(records,arm,deadlines,plans,prices)
                maximum = max(maximum,records[-1][1]['cumulative'])
                checks += len(records)
    sums,extra = {},{}
    for first,deadlines in SCHEDULES.items():
        for arm in ARMS:
            key = first+'/'+arm
            sums[key] = []
            extra[key] = []
            for i,n in enumerate(deadlines):
                group = [r[first][arm][i] for r in rows]
                sums[key].append(totals(group,n))
                extra[key].append(dict(raw_absolute_loss=sum(r['raw']['loss'] for r,b in group),
                                       last_by_law=[sum(r['last'] for r,b in group[j::5])
                                                    for j in range(5)]))
    q.same(sums,receipt['totals'],'service totals')
    m.check(not exceeded(4.,LIMIT,LIMIT,False),'inclusive cap')
    for t in [(4.0001,0,0,False),(0.,LIMIT+1,0,False),(0.,0,LIMIT+1,False),(0.,0,0,True)]:
        m.check(exceeded(*t),'failed deadline handling')
    return dict(record=q.sha(receipt),cases=len(rows),requests=checks,
                failed=sum(v['failed'] for stages in sums.values() for v in stages),
                max_cpu=round(maximum,6),max_peak_kib=max(v['max_memory_kib'] for a in sums.values() for v in a),
                max_state=max(v['largest'] for a in sums.values() for v in a),
                laws=m.KINDS,sign_changes=flips,totals_sha=q.sha(sums),details=extra)


if __name__=='__main__':
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else q.ROOT/'rollup/.cache'
    print(json.dumps(run(folder),sort_keys=True,separators=(',',':')))
