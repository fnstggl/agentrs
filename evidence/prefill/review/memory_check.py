"""Independent graph intervention and reversal checks for learned form bindings."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json
import sys

if __package__:
    from . import fields as f,screen_check as cold,calibration_check as calibration
else:
    import fields as f
    import screen_check as cold
    import calibration_check as calibration

ARMS = ('base','short','mid','live','blind','individual','shuffled')


def intervene(raw,slope):
    """Map all non-display stores to affine nodes followed by terminal writes."""
    code,_ = f.program(raw)
    nodes = code['nodes']
    sites = {i:row for i,row in enumerate(nodes) if row[0]=='write' and row[1]!=0}
    f.check(set(t[1] for t in sites.values())==set(range(1,len(code['initial'])))
            and all(v==0 for v in code['initial']), 'field stores')
    out = [(['affine',sites[i][2],slope,0] if i in sites else node)
           for i,node in enumerate(nodes)]
    out.extend(['write',row[1],i] for i,row in sites.items())
    new = f.wire(dict(initial=code['initial'],nodes=out,out=code['out']))
    f.program(new)
    return new


def restore(raw,slope):
    code,_ = f.program(raw)
    nodes = code['nodes']
    fields = set(range(1,len(code['initial'])))
    while fields:
        item = nodes.pop()
        f.check(item[0]=='write' and item[1] in fields,'terminal store')
        i = item[2]
        src = nodes[i]
        f.check(src[0]=='affine' and src[2:]==[slope,0],'intervened source')
        nodes[i] = ['write',item[1],src[1]]
        fields.remove(item[1])
    data = f.wire(code)
    f.program(data)
    return data


def distinction(x,y,live,empty):
    f.check(len(x)==len(y)==len(live)==len(empty),'paid lengths')
    same_reader = defaultdict(list)
    for i,w in enumerate(x):
        if w[-1]>=154:
            same_reader[w[-1]-154].append(i)
    pairs = [(i,j) for indices in same_reader.values()
             for i,j in combinations(indices,2) if y[i]!=y[j]]
    f.check(all(empty[i]==empty[j] for i,j in pairs),'empty collision')
    separated = sum(live[i]!=live[j] for i,j in pairs)
    correct = sum(live[i]==y[i] and live[j]==y[j] for i,j in pairs)
    return [len(pairs),separated,correct]


def flip(z,flag):
    return [6-v if flag else v for v in z]


def inspect_program(graph,questions):
    model = graph['model']
    code,info,_ = f.compiled(f.wire(model))
    check = dict(model=model,cells=info['cells'],nodes=info['nodes'],
                 size=info['size'],sha=info['graph'])
    f.check(f.wire(check)==f.wire(graph),'original graph')
    traced = f.execute(code,questions)
    f.check(traced==f.simulate(model,questions),'field trace')
    return f.wire(code),traced


def variants(raw,model,trace,questions):
    empty = f.simulate(['flat',model[1],[],[]],questions)
    results = {}
    for slope in (0,1):
        altered = intervene(raw,slope)
        rebuilt = restore(altered,slope)
        f.check(raw==rebuilt,'restored bytes')
        obj,charge = f.program(altered)
        z = f.execute(obj,questions)
        f.check(z==(trace if slope else empty),'intervention trace')
        results[slope] = (altered,z,charge)
    original,charge = f.program(rebuilt)
    z = f.execute(original,questions)
    f.check(z==trace,'restored trace')
    results[2] = rebuilt,z,charge
    return results


def entry(original,altered,words,y,truth):
    conditions = {}
    n = len(y)
    signed = {}
    for i,name in enumerate(('cut','sham','restore')):
        raw,z,_ = altered[i]
        values = f.final(z)
        reverse,paid = f.orient(values[:n],y)
        answers = flip(values[32:],reverse)
        signed[name] = flip(values[:n],reverse)
        pairs = distinction(words,y,signed[name],signed['cut'])
        summary = dict(sha=f.sha(raw),size=len(raw),nodes=len(json.loads(raw)['nodes']),
                       flag=reverse,paid=paid,answers=answers,pairs=pairs,
                       hits=sum(a==b for a,b in zip(answers,truth)))
        if i:
            f.check(all(summary[v]==original[v] for v in ('flag','paid','answers','hits')),
                    'unaffected score')
        conditions[name] = summary
    return conditions


def tally(totals,arm,truth):
    cut = arm['cut']
    live = arm['restore']
    a,b = cut['hits'],live['hits']
    pairs,different,correct = live['pairs']
    x,y = cut['answers'],live['answers']
    totals.update(deployments=1, stateful=int(live['sha']!=cut['sha']),
                  eligible_pairs=pairs, cases_with_pairs=int(pairs>0), separated=different,
                  both_correct=correct, cases_separated=int(different>0), cases_both=int(correct>0),
                  cut_hits=a,live_hits=b,better_live=int(b>a), worse_live=int(b<a),
                  cut_flag_changed=int(cut['flag']!=live['flag']),
                  cut_paid=min(cut['paid']), live_paid=min(live['paid']),
                  rescued=sum(a!=t and b==t for a,b,t in zip(x,y,truth)),
                  harmed=sum(a==t and b!=t for a,b,t in zip(x,y,truth)),
                  altered=sum(a!=b for a,b in zip(x,y)))


def audit(buyer,g,k,models,tape,data,grades,receipts):
    x,y = tape['x'],tape['y']
    spec,flag = f.source(g)[k]
    questions = x+f.fresh(g)
    labels = f.final(f.simulate(spec,questions),flag)
    truth = labels[32:]
    advertised = cold.links(spec)
    f.check(len(x)==32 and data['tape']==f.sha(tape) and labels[:32]==y,'measurements')
    locks = data['locks']
    f.check(set(locks)=={'16','32'},'lock keys')
    # Reuse each 16-prefix graph trace when the reversal is refitted at 32.
    prices,patches = {},{}
    for stage in ('16','32'):
        n = int(stage)
        lock,obs = locks[stage],grades[stage]
        f.check(lock['prefix']==f.sha([x[:n],y[:n]]) and
                set(lock['graphs'])==set(lock['stats'])==set(ARMS),'choice keys')
        calibration.check(obs['calibration'],models,x[:n],y[:n],spec,lock)
        for name,graph in lock['graphs'].items():
            cold.heuristic(lock['stats'][name],x[:n],y[:n],graph['model'])
            raw,trace = inspect_program(graph,questions)
            prices[name+'-'+stage] = graph,f.final(trace)
            if name=='live':
                patches[stage] = variants(raw,graph['model'],trace,questions)
        scores = {}
        for name,(graph,answers) in prices.items():
            program = graph['model']
            relation = cold.links(program)
            result = cold.assess(graph,answers,truth,y,n)
            result.update(correct=len(relation & advertised),extra=len(relation-advertised),
                          missing=len(advertised-relation),mode=program[0]==spec[0])
            arm,m = name.split('-')
            if m==stage:
                f.check(min(result['paid'])==lock['stats'][arm]['cost'],'selection cost')
            scores[name] = result
        f.check(f.wire(scores)==f.wire(obs['scores']) and f.sha(locks)==obs['lock']
                and f.sha(truth)==obs['truth'],'grades')
        surgeries = {}
        for m,altered in patches.items():
            conditions = entry(scores['live-'+m],altered,x[:n],y[:n],truth)
            surgeries[m] = conditions
            pair = f'{m}/{n}'
            tally(receipts['all'][pair],conditions,truth)
            tally(receipts['by_kind'][k][pair],conditions,truth)
            tally(receipts['by_buyer'][buyer][pair],conditions,truth)
            for _,(_,z,cost) in altered.items():
                receipts['max_charge'] = max(receipts['max_charge'],cost)
        f.check(f.wire(surgeries)==f.wire(obs['surgery']), 'memory edits')
        f.check(set(obs)=={'lock','truth','scores','surgery','calibration'},'grade keys')


def run(root,records,weights):
    def load(name):
        return json.loads((records/name).read_bytes())

    models,keys = calibration.snapshots(weights)
    names = cold.SOURCES+('prefill/effects.py','prefill/credit.md','prefill/ablation.md',
                           'prefill/learn.py','lab/link_credit.py','aggregate/train.py')
    files = {name:f.sha((root/name).read_bytes()) for name in names}
    later = dict(files)
    later['prefill/evaluate.py'] = f.sha((root/'prefill/evaluate.py').read_bytes())
    receipts = dict(all=defaultdict(Counter),by_kind=defaultdict(lambda:defaultdict(Counter)),
                    by_buyer=defaultdict(lambda:defaultdict(Counter)),max_charge=0)
    traces = []
    for buyer in cold.BUYERS:
        f.check(load('buy/'+buyer+'/key')=={s:files[s] for s in cold.SOURCES},'source tape')
        f.check(load('effects/'+buyer+'/key')==dict(files=files,keys=keys),'model sources')
        for stage in ('16','32'):
            f.check(load('eval'+stage+'/'+buyer+'/key')==dict(files=later,keys=keys),'judge')
        for g in range(16):
            for k in f.NAMES:
                filename = f'/{buyer}/{g}-{k}.json'
                x = load('buy'+filename)[0]['tape']
                d = load('effects'+filename)[0]
                grades = {n:load('eval'+n+filename)[0] for n in ('16','32')}
                try:
                    audit(buyer,g,k,models,x,d,grades,receipts)
                except ValueError as exc:
                    raise ValueError(filename+' '+str(exc)) from exc
                traces.append([buyer,g,k,f.sha(d),f.sha(grades)])
    receipts.update(paths=len(traces),grades=len(traces)*21,deployment_answers=len(traces)*21*128,
                    edited_grades=len(traces)*9, edited_answers=len(traces)*9*128,
                    forecasts=len(traces)*14, forecast_values=len(traces)*14*21*21*2,
                    records=f.sha(traces),networks=keys)
    return receipts


if __name__=='__main__':
    records = Path(sys.argv[1])
    weights = Path(sys.argv[2]) if len(sys.argv)>2 else records
    print(json.dumps(run(Path.cwd(),records,weights),indent=2,sort_keys=True))
