"""Read saved production trials. No solver, pilot runner or simulator calls."""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys
import numpy as np
from lab import departure as compiler
if __package__:
    from .departure_math import BASE,OPEN,departures,canonical,check,devices,draw,instrument,prefixes
else:
    from departure_math import BASE,OPEN,departures,canonical,check,devices,draw,instrument,prefixes


ROOT = Path(compiler.__file__).resolve().parents[1]
DESIGNS = ('instrument','dense','pair','disagree')
KINDS = ('keep','invert','reroute','join','block')
PHASES = (8,12,16,24)


def digest(blob):
    return sha256(blob).hexdigest()


def sha(obj):
    return digest(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def scores(bank,x,y):
    natural = departures(bank,x)
    errors = np.abs(natural[:,None]*np.array([1,-1])[None,:,None,None]-np.asarray(y))
    return errors.sum(axis=(2,3))


@lru_cache(1)
def proxy():
    # The recorded libstdc++ integer draws use the high product word.
    rnd = np.random.RandomState(2841122)
    v = rnd.randint(0,2**32,size=(512,8,13),dtype=np.uint32).astype(np.uint64)*7
    check(np.all(v % 2**32 >= 4),'unexpected rejection in fixed proxy')
    return (v>>32).astype(np.int64)


def search(item,x,y,truth,work,scale=1):
    bank = item['survivors']
    count = item['counted']
    check(item['scale']==scale and 1<=len(bank)<=32 and len(bank)==len(set(map(sha,bank))),
          'bank shape')
    check(all(canonical(v)==v for v in bank),'canonical survivors')
    error = scores(bank,x,y)
    check((error.min(axis=1)==item['costs']).all() and item['costs']==sorted(item['costs']),
          'survivor costs')
    check(np.all(1-2*error.argmin(axis=1)==item['sign']),'sign')
    check(item['identity']==(scores([BASE],x,y).min()==0),'installed membership')
    w = [2. if law=='join' else 1/330 if law=='block' else
         float(1+2*math.factorial(12)) if spec==BASE else 1. for spec in bank for law in (spec[0],)]
    expected = [a if a>2 else a*max(1,(count[law]-int(law=='serial' and item['identity']))/w.count(a))
                for a,(law,_,_) in zip(w,bank,strict=True)]
    check(w==item['weights'] and expected==item['represented'],'prior masses')
    check(len(item['agreement'])==len(bank) and all(0<=v<=1+1e-12 for v in item['agreement']),
          'posterior agreement')
    check(item['agreement'][0]>=max(t for t,e in zip(item['agreement'],item['costs'])
                                   if e==item['costs'][0]),'first proposal')
    if item['retained']==len(bank):
        if len(bank)==1:
            expected_agreement = np.ones(1)
        else:
            profile = departures(bank,proxy())[:,:,-1]
            agreement = (profile[:,None]==profile[None,:]).mean(-1)
            expected_agreement = agreement @ expected / sum(expected)
        check(np.max(abs(expected_agreement-item['agreement']))<2e-12,'proxy vote')
        work['full_banks'] += 1
    if item['complete']:
        size = sum(count.values())
        check(size>0 and size==item['compatible'] and item['by_kind']==count,'complete count')
        check(not any(item['costs']) and len(bank)==min(size,32),'complete recovery')
        if size<=32:
            check(canonical(truth) in bank and all(sum(s[0]==law for s in bank)==n
                  for law,n in count.items()),'enumerated membership')
        work['complete'] += 1
    else:
        check(item['compatible'] is None and item['by_kind'] is None,'censoring')
        work['censored'] += 1
    check(item['evaluations']==item['proposals']+item['orders'],'evaluation bill')
    units = 12*item['jobs']+32*item['dfs_states']+24*(item['evaluations']-2*item['orders'])
    check(item['search_units']==units and item['lots']<=item['jobs']<=6*item['lots'],'work')
    check(item['synthetic_lots']==(512*item['retained'] if item['retained']>1 else 0),
          'synthetic risk cost')
    check(item['branches']>=item['witness_pruned'] and item['orders']>=item['outside_bounds'],
          'branch counters')
    work['survivors'] += len(bank)
    work['searches'] += 1
    work['units_above_nominal'] += max(0,units-128000000*scale)
    for field in ('jobs','lots','proposals','evaluations','search_units','synthetic_lots',
                  'local','partition_checks','pressure_checks','orders','branches','dfs_states','closed_draws'):
        work[field] += item[field]
    return bank[0]


def disagreement(g,plans,x,y,truth,work):
    output = OPEN+draw(7041610+g,6,6)
    check(set(plans)==set(map(str,PHASES)),'queue stages')
    for mark in PHASES:
        block = plans[str(mark)]
        check(block['prefix']==sha([x[:mark],y[:mark]]) and x[:mark]==output,'selection tape')
        fit = block['fit']
        search(fit,x[:mark],y[:mark],truth,work)
        chosen = [(s,mass if e==0 else 1.) for s,e,mass in
                  zip(fit['survivors'],fit['costs'],fit['represented'],strict=True)
                  if e==fit['costs'][0]]
        pool = draw(7051610+100*g+mark,32,6)
        predictions = fit['sign']*departures([s for s,_ in chosen],pool)
        z = sum(v for _,v in chosen)
        ranked = []
        for i,lot in enumerate(pool):
            distribution = {}
            for h,(_,v) in enumerate(chosen):
                t = tuple(predictions[h,i].tolist())
                distribution[t] = distribution.get(t,0.)+v/z
            entropy = -math.fsum(p*math.log(p) for p in distribution.values())
            if entropy==0:
                entropy = 0.
            ranked.append(dict(index=i,lot=lot,entropy=entropy,forecasts=[[list(a),b]
                              for a,b in distribution.items()]))
        ranked.sort(key=lambda d:-d['entropy'])
        take = 4 if mark<=12 else 8
        check(block['take']==take and block['candidates']==ranked,'forecasts or order')
        output.extend(d['lot'] for d in ranked[:take])
        work['forecast_lots'] += len(pool)*len(chosen)
        work['options'] += len(pool)
    return output


def design(g,kind,name,tape,stats):
    truth,sign = devices(g)[kind]
    x,y = tape['x'],tape['y']
    check(len(x)==len(y)==len(tape['commit'])==32 and all(len(lot)==6 for lot in x),
          'purchase budget')
    plans = tape['plans']
    if name!='disagree':
        check(not plans,'no feedback plans')
    if name!='instrument':
        check(not tape['identified'],'direct inversion outside its design')
    counts = {}
    if name=='instrument':
        schedule,bank = instrument(y)
        counts = prefixes(x,y,bank)
        check(tape['identified']=={k:v for k,v in counts.items() if int(k)<=14},'probe support')
        for n in (16,32):
            body = tape['locks'][str(n)]
            check([body['graphs']['derived']['spec'],body['derived']]==counts[str(n)],
                  'constructive completion')
        for n,(representative,bill) in counts.items():
            if bill['identified']:
                check(canonical(representative)==canonical(truth),'identified mechanism')
        stats['by_14'] += int(counts['14'][1]['identified'])
        stats['first_'+str(min(int(k) for k,v in counts.items() if v[1]['identified']))] += 1
    elif name=='disagree':
        schedule = disagreement(g,plans,x,y,truth,stats)
    else:
        schedule = OPEN+draw(7041610+g,30,6)
        if name=='pair':
            for lot in schedule[2:10]:
                for job in lot[::2]:
                    job[0] = 72
    check(schedule==x and (sign*departures([truth],x)[0]).tolist()==y,'purchase or response')
    for n in range(32):
        check(tape['commit'][n]==sha([x[:n],y[:n],x[n],plans.get(str(n))]),'precommit')
    stats.update(dict(cases=1,lots_bought=32,job_replies=192,integer_settings=2496))
    return truth,sign,counts


@lru_cache(2048)
def compiler_record(text):
    spec = json.loads(text)
    canonical(spec)
    vm = compiler.build(spec)
    raw = vm.dump().encode()
    literals = sum(len(args[1]) for op,*args in vm.ops if op=='gather')
    return dict(spec=spec,nodes=len(vm.ops),entries=literals,cells=len(vm.initial),
                raw=digest(raw),size=len(raw))


def freeze(spec):
    return compiler_record(json.dumps(spec))


def mark(pred,truth):
    err = abs(pred-truth)
    return dict(last=int((err[:,-1]==0).sum()),jobs=int((err==0).sum()),error=int(err.sum()),
                answers=pred.tolist())


def grade(g,kind,name,tape,record,stats,table):
    spec,sign,counts = design(g,kind,name,tape,stats)
    x,y = tape['x'],tape['y']
    query = draw(7031610+g,128,8)
    truth = sign*departures([spec],query)[0]
    cache = {}
    def check_grade(meta,cap,grade,arm):
        s,h = meta['spec'],meta['raw']
        check(meta==freeze(s),'compiled program')
        if h not in cache:
            cache[h] = departures([s],query)[0]
        cost = scores([s],x[:cap],y[:cap])[0]
        fitted = 1 if cost[0]<=cost[1] else -1
        check(fitted==sign and cost[0]!=cost[1],'unique calibrated orientation')
        result = dict(mark(fitted*cache[h],truth),fit=cost.tolist(),sign=fitted,key=h)
        check(grade==result,'grade')
        stats.update(dict(deployments=1,output_jobs=1024,byte_uses=meta['size']))
        table[name,kind,arm].update({k:grade[k] for k in ('last','jobs','error')})
    check_grade(freeze(spec),16,record['reference'],'reference')
    check(record['sentinel']==mark(-truth,truth) and record['sentinel']['jobs']==0,
          'incorrect sign')
    stats['sentinel_jobs'] += int(truth.size)
    frontier = False
    check(set(tape['locks'])==set(record['locks'])=={'16','32'},'both deadlines')
    for n in ('16','32'):
        m = int(n)
        body = tape['locks'][n]
        check(body['prefix']==sha([x[:m],y[:m]]),'lock')
        selected = search(body['search'],x[:m],y[:m],spec,stats)
        legal = {'start','pool'}|({'derived'} if counts else set())
        check(set(body['graphs'])==legal and body['graphs']['start']['spec']==BASE and
              body['graphs']['pool']['spec']==selected,'graph assignment')
        if counts and body['search']['complete']:
            check(body['search']['compatible']==1,'constructive uniqueness')
        posted = record['locks'][n]
        check(set(posted)=={f'{a}-{cap}' for a in legal for cap in (16,32) if cap>=m},
              'missing grades')
        for a in legal:
            for cap in (16,32):
                if cap>=m:
                    check_grade(body['graphs'][a],cap,posted[f'{a}-{cap}'],a+n+'-'+str(cap))
            if m==16:
                check(posted[a+'-16']['answers']==posted[a+'-32']['answers'],'frozen shift')
        frontier |= (posted['pool-'+n]['error']>0 or not body['search']['complete'])
    check(frontier==('frontier' in record),'frontier coverage')
    if frontier:
        extra = record['frontier']
        selected = search(extra['search'],x[:16],y[:16],spec,stats,10)
        check(selected==extra['graph']['spec'],'larger search')
        check_grade(extra['graph'],16,extra['grade'],'frontier')
        stats['extra'] += 1
        stats['changed'] += int(extra['grade']['key']!=record['locks']['16']['pool-16']['key'])
    stats['distinct_graphs_within_case'] += len(cache)


def witnesses():
    records = json.loads((ROOT/'departure/witness.json').read_bytes())
    check(set(records)=={f'{g}-{k}' for g in range(12) for k in KINDS[2:]},'witness panel')
    for k,item in records.items():
        g,kind = k.split('-')
        spec,sign = devices(int(g))[kind]
        books,y = zip(*item['correct'],strict=True)
        a,b = departures([BASE,spec],books)
        check(a.tolist()==[item['initial']]*2 and (b*sign).tolist()==list(y) and
              b[0,-1]!=b[1,-1],'alias')
        for lot in books:
            check(len(lot)==6 and sum(any(col) for col in list(zip(*lot))[1:])==2,'sparse support')
    return len(records)


def compare(report,design,g,law,tape,record):
    k = design+'/'+law
    if design=='instrument':
        first = min(int(i) for i,(_,v) in tape['identified'].items() if v['classes']==1)
        check(report['first'][f'{g}-{law}']==first,'first identification')
    for n in ('16','32'):
        observed = report['compatible'][k][n][g]
        check(observed==tape['locks'][n]['search']['compatible'],'support counts')
    rows = {'reference':record['reference'],'sentinel':record['sentinel']}
    if 'frontier' in record:
        rows['expanded-subset'] = record['frontier']['grade']
    for n,grade in record['locks'].items():
        rows.update({n+'-'+key:v for key,v in grade.items()})
    for key,entry in rows.items():
        counter = report['scores'][k][key]
        for i,c in enumerate((entry['last'],entry['jobs'],entry['error'],int(entry['error']==0))):
            counter[i] -= c


def run(folder):
    if folder is None:
        from departure.archive import read
        source = read().__getitem__
    else:
        source = lambda k: json.loads((folder/k).read_bytes())
    path = ROOT/'departure'
    report = json.loads((path/'report.json').read_bytes())
    check(report['index']==digest((path/'archive.json').read_bytes()),'archive binding')
    work,summary = {},defaultdict(Counter)
    for name in DESIGNS:
        stats = work[name] = Counter()
        meter = Counter()
        for rel,h in source(name+'/key').items():
            path = (ROOT/rel).resolve()
            check(path.is_relative_to(ROOT) and digest(path.read_bytes())==h,rel)
        for g,law in product(range(12),KINDS):
            stem = f'{name}/{g}-{law}'
            tape,costs = source(stem+'.json')
            record,judge = source(stem+'-grades.json')
            required = {f'buy{i}' for i in range(1,33)}|{'lock16','lock32'}
            if name=='instrument':
                required.update(f'count{i}' for i in range(8,15))
            check(set(costs)==required and judge['peak']>0 and
                  all(len(v)==2 and all(math.isfinite(a) and a>=0 for a in v)
                      for v in [*costs.values(),judge['grade']]),'recorded bill')
            grade(g,law,name,tape,record,stats,summary)
            compare(report,name,g,law,tape,record)
            for field,(cpu,wall) in {**costs,'grade':judge['grade']}.items():
                section = field.rstrip('0123456789')
                meter[section+'_cpu'] += cpu
                meter[section+'_wall'] += wall
            meter['max_peak_kib'] = max(meter['max_peak_kib'],judge['peak'])
            for lock in tape['locks'].values():
                for graph in lock['graphs'].values():
                    for field in ('nodes','size','entries','cells'):
                        meter['max_'+field] = max(meter['max_'+field],graph[field])
        meter.update({f'search_{key}':stats[key] for key in ('evaluations','proposals','lots','jobs',
                      'dfs_states','orders','partition_checks','pressure_checks','closed_draws','synthetic_lots')})
        meter.update(lots=stats['lots_bought'],judged_jobs=stats['sentinel_jobs'],
                     frontier=stats['extra'],changed=stats['changed'],searches=stats['searches'],
                     censored=stats['censored'],options=stats['options'])
        for key,expected in report['work'][name].items():
            if folder is None or not (key.endswith(('_cpu','_wall')) or key=='max_peak_kib'):
                check(key in meter and math.isclose(meter[key],expected,abs_tol=1e-10),'report bill')
    check(all(not any(v) for t in report['scores'].values() for v in t.values()),'score totals')
    marks = {f'{n}/{k}':{a:[v['last'],v['jobs'],v['error']] for (d,t,a),v in summary.items()
              if (n,k)==(d,t) and (a=='frontier' or (a.startswith('pool') and a!='pool16-32')
                                   or a=='derived16-16')}
             for n,k in product(DESIGNS,KINDS)}
    return dict(witnesses=witnesses(),work=work,all_score_totals=sha(
        [[*k,dict(summary[k])] for k in sorted(summary)]),selected_scores=marks)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]) if len(sys.argv)>1 else None),sort_keys=True,indent=2))
