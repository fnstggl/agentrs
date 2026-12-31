"""Independent audit of prefill buyer decisions, model receipts and grades."""
from pathlib import Path
from collections import Counter,defaultdict
import base64
import json
import lzma
from math import isclose,log
import sys

if __package__:
    from . import fields as f, buy_check as b
else:
    import fields as f
    import buy_check as b

SOURCES = ('prefill/screen.py','prefill/screen.md','prefill/inquiry.py','prefill/host.py',
           'prefill/plan.md','prefill/binding.md','prefill/review/structured.py',
           'prefill/review/probes.json','prefill/review/prior.cpp','prefill/review/prior.py',
           'lab/bindings.py','lab/prefill.py','lab/infix.py','lab/graph.py',
           'lab/integer_batch.py','infix/host.py','bookflow/compile.py',
           'rollup/practice.py','work/route.py')
BUYERS = ('fixed','cluster','information')
ARMS = ('start','direct','random','local','prior','extended')


def read(root,cache):
    def load(file):
        return json.loads(file.read_bytes())

    if cache is not None:
        return lambda name: load(cache/name)
    directory = root/'prefill'
    spec = load(directory/'archive.json')
    chunks = bytearray()
    for i,want in enumerate(spec['parts']):
        data = (directory/f'data-{i}.xz.b64').read_bytes()
        f.check(f.sha(data)==want,'archive part')
        chunks.extend(base64.decodebytes(data))
    raw = lzma.decompress(chunks)
    f.check(len(raw)==spec['bytes'] and f.sha(raw)==spec['sha256'],'archive')
    data = json.loads(raw)
    f.check(len(data)==spec['files']==729,'archive entries')
    return data.__getitem__


def links(model):
    return {(i,j) for i,members in enumerate(f.layout(model)) for j in members}


def evidence_cost(model,x,y):
    """Independent local evidence under a one-in-seven link assumption."""
    connected = links(model)
    rows = {}
    for w,reply in zip(x[2:],y[2:]):
        j = w[-1]-154
        writers = [(t//7-1,t%7) for t in w[1:-2]]
        distinct = sorted({i for i,v in writers})
        weights = {i:[0,0] for i in distinct}
        correct = 6-reply if y[0]==5 else reply
        for mask in range(1<<len(distinct)):
            hits = {i for t,i in enumerate(distinct) if (mask>>t)&1}
            vals = [v for i,v in writers if i in hits]
            a = min(6,sum(vals)) if model[0]=='total' else (vals or [0])[-1]
            if f.arithmetic(j%7,w[-2],a)==correct:
                for i in distinct:
                    weights[i][i in hits] += 6**(len(distinct)-len(hits))
        for i,(no,yes) in weights.items():
            if (i,j) in connected:
                den = 7**(len(distinct)-1)
                llr = log((yes/den+1e-10)/(no/(6*den)+1e-10))
                rows[i,j] = rows.get((i,j),0.)+max(-6.,min(6.,llr))
    return -sum(max(-10.,min(10.,v)) for v in rows.values())


def heuristic(stats,x,y,row):
    flag,initial = b.commission(y)
    error = f.orient(f.final(f.simulate(initial,x)),y)[1][int(flag)]
    f.check([stats[k] for k in ('flag','shift','prefix','flat')]==
            [flag,initial[1],f.sha([x,y]),error], 'heuristic calibration')
    hist = stats['history']
    if not error:
        f.check(not hist and stats['cost']==0 and row==initial,'control shortcut')
        return
    f.check(len(hist)==2,'law histories')
    for h in hist:
        step,ix = h['location']
        rounds = h['rounds']
        f.check(len(rounds)==9 and 0<=step<9 and 0<=ix<128 and
                h['paid']==min(r['best'] for r in rounds)==rounds[step]['best'],'best loss')
        for n,r in enumerate(rounds):
            f.check((32 if n else 128)<=r['accepted']<=128 and
                    0<=r['duplicate']<=128 and 0<=r['fit']<=128 and
                    bool(r['fit'])==(r['best']==0) and 0<=r['repairs']<=6*128,
                    'proposal counters')
    k = min(range(2),key=lambda j:(hist[j]['paid'],hist[j]['tie']))
    f.check(row[0]==('last','total')[k] and hist[k]['paid']==stats['cost']
            and isclose(hist[k]['tie'],evidence_cost(row,x,y),abs_tol=1e-9),'heuristic tie')
    f.check(f.orient(f.final(f.simulate(row,x)),y)[1][int(flag)]==stats['cost'],
            'heuristic paid loss')


def difference(bank):
    if bank['fallback']:
        return None
    alternatives = bank['survivors']
    first = alternatives[0]
    a = links(first)
    for idx,second in enumerate(alternatives[1:],1):
        d = links(second)^a
        if not d and first[:2]==second[:2]:
            continue
        i,j = min(d or a)
        writers = [i] if d else [i,i]
        x = b.probe(j,writers,[2,2])
        padded = [0]+[7]*(5-len(writers))+x[1:]
        answers = []
        for pos in (0,idx):
            z = f.final(f.simulate(alternatives[pos],[x,padded]),bank['flags'][pos])
            f.check(z[0]==z[1], 'padding')
            answers.append(z[0])
        f.check(answers[0]!=answers[1], 'distinct forecasts')
        return dict(index=[0,idx],inquiry=x,padded=padded,answers=answers)
    return None


def assess(graph,answers,actual,y,n):
    flag,paid = f.orient(answers[:n],y[:n])
    result = [6-v if flag else v for v in answers[32:]]
    errors = [abs(z-v) for z,v in zip(result,actual)]
    return dict(sha=graph['sha'],flag=flag,paid=paid,loss=sum(errors),
                hits=errors.count(0),answers=result)


def verify(g,k,buyer,data,grades,scores,effort,bills,divided):
    tape,locks = data['tape'],data['locks']
    x,y = tape['x'],tape['y']
    truth,reverse = f.source(g)[k]
    work = b.verify(buyer,tape,truth,reverse)
    bills[buyer].update(tape['bill'])
    questions = x+f.fresh(g)
    truth_trace,_,_ = f.replay(truth,questions)
    target = f.final(truth_trace[32:],reverse)
    target_edges = links(truth)
    stamp = f.sha(locks)
    f.check(set(locks)==set(grades)=={'16','32'},'deadlines')
    executions = {}
    observed = {}
    for cap in ('16','32'):
        n = int(cap)
        lock = locks[cap]
        grade = dict(truth=f.sha(target),lock=stamp,scores={})
        key = f'{buyer}-{k}-{cap}'
        totals = scores[key]
        totals['cases'] += 1
        prefix = x[:n],y[:n]
        f.check(lock['prefix']==f.sha(prefix) and set(lock['graphs'])==set(ARMS)
                and set(lock['stats'])==set(ARMS[2:]),'prefix lock')
        for arm in ARMS:
            graph = lock['graphs'][arm]
            model = graph['model']
            serial = f.wire(model)
            if serial not in executions:
                trace,info,_ = f.replay(model,questions)
                fixed = dict(model=model,sha=info['graph'],cells=info['cells'],
                             size=info['size'],nodes=info['nodes'])
                executions[serial] = fixed,f.final(trace)
            fixed,answers = executions[serial]
            f.check(f.wire(graph)==f.wire(fixed),'locked program')
            if arm in ('start','direct'):
                f.check(model==(f.INSTALLED if arm=='start' else b.commission(y)[1]),'baseline')
            else:
                s = lock['stats'][arm]
                totals[arm+'-paid'] += s['cost']
                totals[arm+'-fit'] += int(s['cost']==0)
                if arm in ('random','local'):
                    heuristic(s,*prefix,model)
                    for history in s['history']:
                        for step in history['rounds']:
                            effort[arm+'-attempts'] += 128
                            for t in ('accepted','fit','duplicate','repairs'):
                                effort[arm+'-'+t] += step[t]
                else:
                    stats = b.bank(s,*prefix,1 if arm=='prior' else 4,model)
                    work.update({'fit_'+j:v for j,v in stats.items()})
                    totals[arm+'-fallback'] += int(s['fallback'])
                    if buyer=='information' and cap=='16' and arm=='prior':
                        acquire = tape['decisions'][2]['sample']
                        f.check(all(acquire[t]==s[t] for t in ('survivors','weights','flags',
                                'costs','strata','mode_mass')), 'same-prefix bank')
                    for stratum in s['strata'].values():
                        for t in ('attempts','accepted','unused_slot'):
                            effort[arm+'-'+t] += stratum[t]
                    if arm=='extended':
                        witness = difference(s)
                        if witness:
                            divided[f'{key}-{g}'] = witness
                            totals['divided'] += 1
            observed[f'{arm}-{cap}'] = (graph,answers)
        for label,(graph,answers) in observed.items():
            arm,m = label.split('-')
            entry = assess(graph,answers,target,y,n)
            if m==cap and arm in lock['stats']:
                f.check(min(entry['paid'])==lock['stats'][arm]['cost'],'paid fit')
            if cap=='32' and m=='16':
                work['sign_changes'] += int(entry['flag']!=grades['16']['scores'][label]['flag'])
            found = links(graph['model'])
            entry.update(correct=len(found&target_edges),extra=len(found-target_edges),
                         missing=len(target_edges-found),mode=truth[0]==graph['model'][0])
            grade['scores'][label] = entry
            for stat in ('hits','correct','extra','missing','mode','loss'):
                totals[label+'-'+stat] += int(entry[stat])
            totals[label+'-perfect'] += int(entry['hits']==128)
            effort['deployments'] += 1
        f.check(f.wire(grade)==f.wire(grades[cap]), 'grade or refit')
    work.update(paths=1,programs=len(executions),deployments=18,fresh_replies=18*128)
    return work


def run(root,cache=None,summary=None):
    load = read(root,cache)
    sources = {s:f.sha((root/s).read_bytes()) for s in SOURCES}
    work,scores,bills = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    effort,divided,records = Counter(),{},[]
    for buyer in BUYERS:
        phases = ('buy','16','32')
        f.check(all(load(f'{p}/{buyer}/key')==sources for p in phases),'source commitment')
        for g in range(16):
            for k in f.NAMES:
                key = f'{g}-{k}.json'
                parts = {p:load(f'{p}/{buyer}/{key}')[0] for p in phases}
                acquisition = parts.pop('buy')
                try:
                    work[buyer].update(verify(g,k,buyer,acquisition,parts,scores,effort,bills,divided))
                except ValueError as exc:
                    raise ValueError(f'{buyer}/{key} {exc}') from exc
                records.append([buyer,key,f.sha(acquisition),f.sha(parts)])
    result = dict(bill=bills,scores=scores,work=effort,disagreements=divided)
    if summary is not None:
        observed = json.loads(summary.read_bytes())
        observed['work'].pop('peak_kib')
        for name,val in result.items():
            f.check(f.wire(observed[name])==f.wire(val),'summary '+name)
    return dict(paths=len(records),record_digest=f.sha(records),report_digest=f.sha(result),
                disagreements=len(divided),bill=bills,replay=work,work=effort,
                scores_digest=f.sha(scores))


if __name__=='__main__':
    args = [Path(p) if p!='-' else None for p in sys.argv[1:]]
    print(json.dumps(run(Path.cwd(),*args),sort_keys=True,indent=2))
