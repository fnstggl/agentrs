"""Independent probe evidence, deployment, intervention and cost checks."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import base64
import json
import lzma

from morphism.review import reader as r, panel_buyer as buyer

check = r.check
RULES = ('original','active','zero','public')
SEARCH = ('cold','wide','reverse','edges','random','greedy','immediate','shuffle',
          'zero','hundred','thousand')
EXTRA = ('wide_vote','wide_table','library','witness','broad','first','filtered','filtered_first')
REVISED = ('reopen','repeat','omit')
STANDARD = {'live','table','seed','identity','start','cut','sham','restore','reference',
            'zero_sequential','shuffle_sequential'}
LEGACY = {'primary_stride2','table_stride2','seed_stride2'}
BASIC = {'live','zero_sequential','shuffle_sequential','identity','grade16','grade32'}
LIMIT = 10_000_000


def archive(stem):
    raw = lzma.decompress(base64.b64decode(Path('morphism/'+stem+'.xz.b64').read_bytes().strip(),
                                           validate=True))
    return list(map(json.loads,raw.splitlines())),sha256(raw).hexdigest()


def membership(rows,h,policy):
    check([(q['group'],q['case'],q['kind'],q['buyer']) for q in rows]==
          [(h,i,k,policy) for i,k in product(range(16),r.KINDS)],'cohort')


def tapes(panel):
    h,i,k = panel['group'],panel['case'],panel['kind']
    tape = buyer.TAPES[h*16+i]
    key = 967600+100*h+i
    check((key,tape)==(panel['key'],panel['tape']),'tape')
    base,target = r.world(key,k)
    check(base==panel['base'],'source')
    paid = panel['paid']
    check(len(paid)==32 and [len(w) for w,y in paid]==[5]*8+[6]*8+[7]*16,'lengths')
    check(all(r.observe(target['graph'],target['labels'],w)==y for w,y in paid),'original evidence')
    for n,part in ((5,paid[:8]),(7,paid[16:])):
        ids = Random((tape+5)*100+n).sample(range(4**n),len(part))
        check(ids==[sum(a*4**j for j,a in enumerate(w)) for w,y in part],'fixed words')
    check(len({tuple(w) for w,v in paid[8:16]})==8,'original duplicate')
    return base,target


def historical(panel):
    # Reproduce the work of each of the first four and last four decisions,
    # separating the historical endpoint solve after all purchases.
    bill = Counter()
    used = set()
    stopped = False
    def cost():
        return bill['steps']+bill['probe_steps']+bill['pair_edges']
    for i in range(8):
        prefix = panel['paid'][:8+i]
        if i%2==0:
            machines,counts = buyer.witness(panel['base'],prefix,3000)
            bill.update(counts)
            models = []
            for g in machines:
                if not any(old==g for old,head in models):
                    models.append((g,r.refit(g,prefix)))
            visits = Counter(z for w,v in prefix for z in buyer.transitions(machines[0],w))
        menu,ngen,scores,pred,passive = buyer.turn(models,visits,used,100*panel['tape']+i,bill)
        stopped |= max(scores)==0
        chosen = -1 if stopped else scores.index(max(scores))
        if stopped:
            bill.update(probe_steps=144)
            word = passive
            outputs = [r.observe(g,y,word) for g,y in models]
        else:
            word,outputs = menu[chosen],pred[chosen]
        event = panel['buyer']['events'][i]
        check(event['receipt']==r.sha([prefix,menu,scores,outputs])
              and event['j']==chosen and event['generated']==ngen,'historical choice')
        check(list(word)==event['w']==panel['paid'][8+i][0],'historical word')
        used.add(word)
        if i==3:
            shared = cost()
    full = cost()
    _,last = buyer.witness(panel['base'],panel['paid'][:16],3000)
    bill.update(last)
    check(all(panel['buyer']['bill'].get(s,0)==bill[s] for s in
              ('steps','pair_edges','probe_steps')),'historical work')
    return shared,full,last['steps']


def apply(base,script):
    edges = [row.copy() for row in base['graph']]
    lamps = base['labels'].copy()
    edits = set()
    check(len(script)<=3,'edit limit')
    for op,s,a,*args,end in script:
        check(type(s) is type(a) is int and 0<=s<len(edges) and 0<=a<4 and
              (s,a) not in edits and end=='end','binding')
        edits.add((s,a))
        if op=='state':
            check(len(edges)==len(base['graph']) and (args[1:],args[0]) in zip(edges,lamps),'copy')
            v = len(edges)
            edges.append(args[1:])
            lamps.append(args[0])
        else:
            check(op=='edge' and len(args)==1 and type(args[0]) is int and 0<=args[0]<len(edges),'edge')
            v = args[0]
        check(edges[s][a]!=v,'changed binding')
        edges[s][a] = v
    return edges,lamps


def verify_search(base,paid,c,graph=None,memory=None,width=8):
    check(c['rows']==r.sha(paid),'selection input')
    if memory is not None:
        check(c['previous']==r.sha(memory),'previous memory')
    g,y = apply(base,c['selected'])
    if graph is not None:
        check(g==graph,'selected table')
    compatible = buyer.compatible(base,paid)
    check(c['compatible']==compatible,'free relabel')
    check(len(c['memory'])<width and 0<=c['rejected']<=c['tested'],'search width')
    for program in c['memory']:
        check(program,'retained script')
        apply(base,program)
    steps = sum(len(w) for w,v in paid)
    if compatible:
        check(not c['selected'] and not c['memory'] and c['tested']==c['best']==0,'compatibility')
    else:
        errors = sum(a!=b for w,v in paid for a,b in zip(r.observe(g,y,w),v,strict=True))
        check(errors==c['best'],'inherited errors')
        size = len(paid)*max(len(w) for w,v in paid)
        parents = (c['steps']-steps)//size-c['tested']
        check(1<=parents<=width and (memory is None or parents==1+len(memory)),'seed depth')
        steps += (parents+c['tested'])*size
    check(c['steps']==steps,'search steps')


def expansion(info,n,prior=None,repeated=False):
    check(0<info['seed']<=info['kept']<=info['tested'] and
          info['kept']==info['silent']+info['seed'],'extension sizes')
    pad = n*(7 if n>16 and not repeated else 6)
    initial = (info['steps']-(info['kept']+1)*864)//pad-info['tested']
    if prior is not None:
        check(initial==1+sum(s!=prior['selected'] for s in prior['memory']),'extension parents')
    check(info['seed']<=initial<=40 and
          info['steps']==(initial+info['tested'])*pad+(info['kept']+1)*864,'extension work')


def forecast(f,reply):
    answers = f['reply']
    n = f['retained']
    check(0<n==len(answers)==min(f['unique'],128),'forecast count')
    check(all(type(a) is int and 0<=a<4**7 for a in answers),'symbol code')
    code = sum(v*4**j for j,v in enumerate(reversed(reply)))
    counts = Counter(answers)
    check(f['gini']==n*n-sum(x*x for x in counts.values()),'gini')
    check((f['short']==0)==(f['minimum'] is None) and 0<=f['short']<=64,'shortlist')
    c = f['cost']
    check(c['advance']==5460*n and c['future']==864*n and
          set(c)=={'advance','future','traverse','refine'} and
          all(c[key]>=4*f['unique'] and c[key]%4==0 for key in ('traverse','refine')),'forecast work')
    return counts[code]


def evidence(panel,trial,base,target):
    policy = trial['buyer']
    check([panel[k] for k in ('group','case','kind')]==[trial[k] for k in ('group','case','kind')],
          'case pairing')
    proof = trial['purchase']
    if policy=='original':
        check(proof is None and trial['audit'] is None,'original')
        paid = panel['paid']
    else:
        check(len(proof['events'])==len(proof['rows'])==4,'four purchases')
        paid = panel['paid'][:12]
        seen = {tuple(w) for w,y in paid[8:]}
        if policy=='active':
            check(trial['audit']['signature']==r.sha(proof),'buyer audit')
        else:
            check(trial['audit'] is None,'unexpected replay')
        edited = policy!='public'
        check(len(proof['prefix'])==(3 if edited else 0),'prefix count')
        prior = panel['path'][2] if policy=='active' else None
        steps = sum(w for sig,w in proof['prefix'])
        for entry,(word,y) in zip(proof['events'],proof['rows']):
            check(entry['prefix']==r.sha(paid),'purchase prefix')
            original = {k:entry[k] for k in ('info','forecast','prefix')}
            check(r.sha(original)==entry['commitment'],'pre-response commitment')
            check(word==entry['forecast']['word'] and len(word)==6 and
                  all(type(z) is int and 0<=z<4 for z in word) and tuple(word) not in seen,'word')
            check(r.observe(target['graph'],target['labels'],word)==y,'response')
            check(entry['match']==forecast(entry['forecast'],y),'forecast matches')
            steps += entry['info']['steps']+sum(entry['forecast']['cost'].values())
            if edited:
                expansion(entry['info'],len(paid),prior)
            else:
                info = entry['info']
                compatible = buyer.compatible(base,paid)
                check(info['compatible']==compatible and 'updated' not in entry,'public compatibility')
                used = 1 if compatible else info['distinct']
                check(info['steps']>=sum(len(w) for w,z in paid)+6*len(paid)*used,'public work')
            paid.append([word,y])
            seen.add(tuple(word))
            if edited:
                update = entry['updated']
                verify_search(base,paid,update,memory=prior['memory'] if prior is not None else None)
                prior = update
                steps += update['steps']
        check(steps==proof['steps'],'buyer work')
        paid += panel['paid'][16:]
    check(trial['paid']==r.sha(paid),'full transcript')
    check(len(paid)==32 and sum(len(w) for w,v in paid)==200,'price')
    return paid


def base_commitments(panel):
    return [[r.sha({k:v for k,v in q.items() if k not in ('graph','forecasts')}),q['steps']]
            for q in panel['path']]


def exported(base,observations,choice,graph,prior=None,repeated=False):
    check(apply(base,choice['script'])[0]==graph,'terminal script')
    expansion(choice['expansion'],len(observations),prior,repeated)
    selection = choice['choice']
    cost = selection['cost']
    count = choice['expansion']['kept']
    check(0<=selection['index']<count and 0<=choice['table']<count and
          1<=selection['unique']<=count,'terminal index')
    check(cost['future']==selection['unique']*864 and set(cost)=={'future','refine','traverse'}
          and all(cost[k]>=4*count and cost[k]%4==0 for k in ('traverse','refine')),'terminal voting')
    check(choice['steps']==choice['expansion']['steps']+sum(cost.values()),'terminal work')


def controls(base,graphs,script):
    selected,_ = apply(base,script)
    check(graphs['live']==graphs['identity']==graphs['restore']==selected,'restored script')
    cut = [u.copy() for u in selected]
    if script:
        _,s,a,*_ = script[0]
        cut[s][a] = base['graph'][s][a]
        check(cut!=selected,'ineffective cut')
    check(graphs['cut']==cut,'first binding')
    permutation = list(range(len(selected)))
    permutation[1],permutation[2] = 2,1
    renamed = [[permutation[t] for t in selected[j]] for j in permutation]
    check(graphs['sham']==renamed,'renaming')


def budgets(policy,n):
    if policy=='original':
        return STANDARD|LEGACY
    names = STANDARD|set(SEARCH+EXTRA)
    if n==32:
        names |= {name+'32' for name in SEARCH+EXTRA}
        names |= {name+s for name in REVISED for s in ('','_seed')}
    return names


def bill_keys(policy):
    if policy=='original':
        return BASIC|{'stride2'}
    return BASIC|set(REVISED)|{k+s for k in SEARCH+('wide_vote','enumerate','library','witness')
                               for s in ('','32')}


def work(panel,trial,paid,base):
    policy = trial['buyer']
    logs,graphs = trial['bills'],trial['graphs']
    proof = trial['purchase']
    check(set(logs)==bill_keys(policy),'solver billing membership')
    check(set(graphs)==budgets(policy,32),'graph membership')
    check(graphs['start']==base['graph'],'start')
    controls(base,graphs,logs['live']['choice']['script'])
    check(logs['identity']['steps']==logs['live']['steps'],'replay steps')
    original = base_commitments(panel)
    costs = {}
    for k in ('live','zero_sequential','shuffle_sequential')+(('stride2',) if policy=='original' else ()):
        log = logs[k]
        trace = log['work']
        prefix = trace['start']
        check(len(prefix)==3 and len(trace['suffix'])==(2 if k=='stride2' else 4),'cadence')
        if k in ('live','stride2'):
            check(prefix==original[:3],'shared updates')
        record = None
        if k=='stride2':
            check(trace['suffix']==[s for s,w in original[3:]] and
                  trace['steps']==sum(w for s,w in original),'original cadence')
            check(graphs['seed_stride2']==panel['graphs']['live'],'historical seed')
            record = panel['path'][4]
        if (policy,k) in (('active','live'),('zero','zero_sequential')):
            check(prefix==proof['prefix'],'retrace start')
            updates = [e['updated'] for e in proof['events']]
            check(trace['suffix']==[a['signature'] for a in updates] and
                  trace['steps']==sum(w for s,w in prefix)+sum(a['steps'] for a in updates),
                  'ordered suffix')
            record = updates[-1]
            if k=='live':
                check(apply(base,record['selected'])[0]==graphs['seed'],'updated seed')
        check(trace['steps']>=sum(w for s,w in prefix),'prefix work')
        graph = graphs['primary_stride2' if k=='stride2' else k]
        exported(base,paid[:16],log['choice'],graph,record)
        check(log['steps']==trace['steps']+log['choice']['steps'],'solver work')
        costs[k] = log['steps']
        if k in ('live','stride2'):
            suffix = '' if k=='live' else '_stride2'
            costs['table'+suffix] = trace['steps']+log['choice']['expansion']['steps']
            costs['seed'+suffix] = trace['steps']
    if policy=='original':
        return costs
    for n in (16,32):
        suffix = '' if n==16 else '32'
        for arm in SEARCH:
            key = arm+suffix
            rows = paid[:n][::-1] if arm=='reverse' else paid[:n]
            verify_search(base,rows,logs[key],graphs[key],[],40 if arm=='wide' else 8)
            check(arm!='edges' or len(graphs[key])==len(base['graph']),'forbidden state')
            costs[key] = logs[key]['steps']
        vote = 'wide_vote'+suffix
        exported(base,paid[:n],logs[vote],graphs[vote],logs['wide'+suffix])
        costs[vote] = costs['wide'+suffix]+logs[vote]['steps']
        costs['wide_table'+suffix] = costs['wide'+suffix]+logs[vote]['expansion']['steps']
        lib = logs['library'+suffix]
        states = len(base['graph'])
        check(lib['tested']==1+states*4*(states-1) and
              lib['steps']==lib['tested']*sum(len(w) for w,y in paid[:n]),'library work')
        costs['library'+suffix] = lib['steps']
        rival = logs['witness'+suffix]
        check(rival.get('expanded',0)<=15000 and bool(rival.get('capped'))==
              (rival.get('expanded',0)==15000),'witness limit')
        costs['witness'+suffix] = rival['steps']
        report = logs['enumerate'+suffix]
        check(report['base']==buyer.compatible(base,paid[:n]),'enumerator shortcut')
        for arm,first in (('broad','first'),('filtered','filtered_first')):
            work = report['steps']
            if not report['base']:
                section = report[arm]
                check(section['ranking_steps']==section['survivors']*(256*9+sum(len(w) for w,y in paid[:n])),
                      'ranking work')
                if arm=='filtered':
                    work += sum(report['filter'].get(s,0) for s in ('pair_edges','refinement_edges'))
                work += section['ranking_steps']
            costs[arm+suffix] = costs[first+suffix] = work
    memory = proof['events'][-1]['updated']['memory'] if policy=='active' else None
    for arm,rows in zip(REVISED,(paid,paid[:16]*2,paid[:24])):
        q = logs[arm]
        verify_search(base,rows,q['search'],graphs[arm+'_seed'],memory)
        check(q['search']['previous']==logs['reopen']['search']['previous'],'reopened memory')
        exported(base,rows,q['choice'],graphs[arm],q['search'],arm=='repeat')
        check(q['steps']==q['search']['steps']+q['choice']['steps'],'reopening bill')
        costs[arm] = costs['live']+q['steps']
        costs[arm+'_seed'] = costs['live']+q['search']['steps']
    return costs


def deploy(graph,rows,target):
    n = len(graph)
    check(6<=n<=9 and all(len(line)==4 and all(type(v) is int and 0<=v<n for v in line)
                          for line in graph),'machine')
    lamps = r.refit(graph,rows)
    transitions = [v for line in graph for v in line]
    nodes = [['read',0],['input'],['affine',0,4,0],['combine',2,1],
             ['gather',3,transitions],['write',0,4],['gather',0,lamps]]
    raw = json.dumps(dict(initial=[0],nodes=nodes,out=6),sort_keys=True,separators=(',',':')).encode()
    # Execute the data path on the full finite state and letter product.
    for i,line in enumerate(graph):
        for a,v in enumerate(line):
            check(nodes[4][2][4*i+a]==v and nodes[6][2][i]==lamps[i],'D01 input mapping')
    correct = r.hits(graph,lamps,target['graph'],target['labels'])
    exact = r.split(graph,lamps,target['graph'],target['labels']) is None
    return dict(hash=r.sha(graph),vm=sha256(raw).hexdigest(),size=len(raw),labels=lamps,
                correct=correct,exact=exact)


def grades(panel,trial,paid,target,counter):
    graphs,records = trial['graphs'],trial['results']
    check(graphs['reference']==target['graph'] and set(records)=={'16','32'},'reference')
    for n in (16,32):
        result = records[str(n)]
        check(set(result)==budgets(trial['buyer'],n),'arm membership')
        by_table = {}
        for key,item in result.items():
            graph = graphs[key]
            alias = tuple(map(tuple,graph))
            if alias not in by_table:
                by_table[alias] = deploy(graph,paid[:n],target)
            expected = by_table[alias]
            check(expected==item,'score '+key)
            counter['deployments'] += 1
            if n==32 and key in records['16']:
                check(item['hash']==records['16'][key]['hash'],'frozen bytes')
                counter['frozen'] += 1
        counter['distinct_per_request'] += len(by_table)
        check(result['identity']==result['live']==result['restore'],'replay outputs')
        check(r.split(graphs['live'],result['live']['labels'],graphs['sham'],result['sham']['labels'])
              is None,'sham equivalence')
        if trial['buyer']=='original':
            check(result['seed_stride2']==panel['results'][str(n)]['live'],'historical grade')



def local(h,policy):
    stream = b''.join(Path(f'morphism/.cache/probe-{h}-{i}-{kind}-{policy}.json').read_bytes()+b'\n'
                      for i,kind in product(range(16),r.KINDS))
    return list(map(json.loads,stream.splitlines())),sha256(stream).hexdigest()


def group(h,partial=False):
    panel,prior = archive('panel-'+str(h))
    check([(v['group'],v['case'],v['kind']) for v in panel]==
          list(product([h],range(16),r.KINDS)),'panel membership')
    rows,hashes = {},{'panel':prior}
    for rule in RULES:
        rows[rule],hashes[rule] = local(h,rule) if partial else archive(f'probe-{h}-{rule}')
        membership(rows[rule],h,rule)
    endpoints,metrics,delta = {},{},{}
    totals,maxima = Counter(),Counter()
    for idx,source in enumerate(panel):
        base,target = tapes(source)
        shared,original,terminal = historical(source)
        totals.update(shared_once=shared,old_buyer=original,old_terminal=terminal)
        k = source['kind']
        for rule in RULES:
            row = rows[rule][idx]
            paid = evidence(source,row,base,target)
            counters = metrics.setdefault(f'{rule}_{k}',Counter())
            counters.update(cases=1,traces=len(paid),commands=sum(len(w) for w,v in paid),
                            observations=sum(len(v) for w,v in paid))
            costs = work(source,row,paid,base)
            grades(source,row,paid,target,counters)
            for arm in ('live','zero_sequential','shuffle_sequential'):
                check(row['bills'][arm]['work']['start']==rows['original'][idx]['bills'][arm]['work']['start'],
                      'common treatment prefix')
            acquisition = original
            if rule!='original':
                proof = row['purchase']
                acquisition = shared+proof['steps']
                misses = 0
                for entry in proof['events']:
                    misses += int(entry['match']==0)
                    f = entry['forecast']
                    counters.update(queries=1,retained=f['retained'],censored=int(f['unique']>128),
                                    no_split=int(f['short']==0),probability=entry['match']/f['retained'])
                counters.update(miss=misses,any_miss=int(misses>0),changed=int(paid!=source['paid']),
                         witness_caps=sum(row['bills']['witness'+s].get('capped',0) for s in ('','32')))
            else:
                counters.update(cadence_table=int(row['graphs']['primary_stride2']!=row['graphs']['live']),
                    cadence_seed=int(row['graphs']['seed_stride2']!=row['graphs']['seed']))
            counters.update(acquisition=acquisition,solver=costs['live'],
                            combined=acquisition+costs['live'],identity=row['bills']['identity']['steps'])
            maxima[rule+'_buyer'] = max(maxima[rule+'_buyer'],acquisition)
            for solver,amount in costs.items():
                full = acquisition+amount
                label = rule+'_'+solver
                maxima[label] = max(maxima[label],full)
                counters['over_selection'] += int(amount>LIMIT)
                counters['over_combined'] += int(full>LIMIT)
                if solver.endswith('32') and solver[:-2] in costs:
                    cumulative = full+costs[solver[:-2]]
                    counters['over_two_fits'] += int(cumulative>LIMIT)
                    maxima[rule+'_two_fits'] = max(maxima[rule+'_two_fits'],cumulative)
            for n in ('16','32'):
                request = row['results'][n]
                for arm,result in request.items():
                    endpoint = endpoints.setdefault(f'{rule}_{k}_{n}_{arm}',[0,0])
                    endpoint[0] += result['correct']
                    endpoint[1] += int(result['exact'])
                if rule=='active':
                    reference = request['live']
                    comparisons = {arm:result for arm,result in request.items()
                                   if arm in ('cut','sham','zero_sequential','shuffle_sequential','seed',
                                      'wide_vote','wide_vote32','witness','witness32','broad','broad32',
                                      'filtered','filtered32','greedy','greedy32','reopen','repeat','omit')}
                    comparisons.update({other:rows[other][idx]['results'][n]['live']
                                        for other in ('original','zero','public')})
                    comparisons['stride2'] = rows['original'][idx]['results'][n]['primary_stride2']
                    for rival,other in comparisons.items():
                        gaps = delta.setdefault(f'{k}_{n}_{rival}',[0,0])
                        gaps[0] += reference['correct']-other['correct']
                        gaps[1] += int(reference['exact'])-int(other['exact'])
                if rule=='original':
                    gaps = delta.setdefault(f'{k}_{n}_cadence',[0,0])
                    gaps[0] += request['live']['correct']-request['primary_stride2']['correct']
                    gaps[1] += int(request['live']['exact'])-int(request['primary_stride2']['exact'])
    return dict(h=h,hashes=hashes,totals=totals,metrics=metrics,maxima=maxima,
                endpoints=endpoints,delta=delta)


def aggregate(records):
    check([v['h'] for v in records]==list(range(8)),'study groups')
    raw,metrics,maximum,totals,grades,differences = [],{},Counter(),Counter(),{},{}
    for row in records:
        raw.append(row['hashes'])
        totals.update(row['totals'])
        maximum |= Counter(row['maxima'])
        for key,counts in row['metrics'].items():
            metrics.setdefault(key,Counter()).update(counts)
        for key,(correct,exact) in row['endpoints'].items():
            q = grades.setdefault(key,[0,0])
            q[0] += correct
            q[1] += exact
        for key,gap in row['delta'].items():
            differences.setdefault(key,[]).append(gap)
    return dict(files=raw,metrics=metrics,maxima=maximum,totals=totals,
                grades=grades,differences=differences)


if __name__=='__main__':
    print(json.dumps(aggregate([group(h) for h in range(8)]),sort_keys=True))
