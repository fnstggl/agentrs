"""Independent deployment reader for the final selective memory comparison."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys
from lab.sparse_writes import build
from prefill.review import fields as f, memory_check as memory, screen_check as cold
if __package__:
    from . import sparse_model_check as audit
else:
    import sparse_model_check as audit

SOURCES = cold.SOURCES+('prefill/select.py','prefill/select.md','prefill/options.md','prefill/delayed.md',
                        'prefill/retain.py','prefill/effects.py','prefill/review/partial.cpp',
                        'prefill/review/partial.py','lab/link_credit.py','lab/select_writes.py',
                        'lab/sparse_writes.py','aggregate/train.py')
ARMS = (*audit.NETS,'certain','threshold','partial','large')


def freeze(model,words):
    raw = build(model).dump().encode()
    code,charge = f.program(raw)
    expected = dict(model=model,sha=f.sha(raw),nodes=len(code['nodes']),
                    cells=len(code['initial']),size=len(raw))
    trace = audit.responses(model,words)
    f.check(f.execute(code,words)==trace,'D01 behavior')
    return expected,raw,trace,charge


def edits(raw,trace,shift,words):
    blank = f.simulate(['flat',shift,[],[]],words)
    result = {}
    for slope in (0,1):
        new = memory.intervene(raw,slope)
        code,cost = f.program(new)
        edited_trace = f.execute(code,words)
        f.check(edited_trace==(trace if slope else blank),'store edit')
        result[slope] = (new,edited_trace,cost)
        back = memory.restore(new,slope)
        f.check(back==raw,'restoration')
    obj,cost = f.program(back)
    prior = f.execute(obj,words)
    f.check(prior==trace,'restored ratings')
    result[2] = (back,prior,cost)
    return result


def score(graph,values,n,y,truth,device,commissioned):
    z = cold.assess(graph,values,truth,y,n)
    observed = audit.relation(graph['model'])
    actual = cold.links(device)
    active = {j for i,j in observed}
    law_count = 0 if device[0]=='flat' else sum(
        graph['model'][1][j]==int(device[0]=='total') for j in active)
    mistakes = [i for i,(a,b) in enumerate(zip(memory.flip(values[:n],commissioned),y),1)
                if a!=b]
    z.update(correct=len(observed&actual),extra=len(observed-actual),
             missing=len(actual-observed),active=len(active),mode=law_count,
             first=mistakes[0] if mistakes else None)
    return z


def verify(buyer,g,k,paid,selected,judgments,nets,stats):
    x,y = paid['tape']['x'],paid['tape']['y']
    device,reverse = f.source(g)[k]
    words = x+f.fresh(g)
    labels = f.final(f.simulate(device,words),reverse)
    f.check(len(x)==32 and labels[:32]==y and reverse==(y[0]==5)
            and f.sha(paid['tape'])==selected['tape'],'tape')
    truth = labels[32:]
    locks = selected['locks']
    f.check(set(locks)=={'16','32'},'early and late lock')
    seen,interventions,choices = {},{},{}
    for cap in ('16','32'):
        n = int(cap)
        lock = locks[cap]
        xx,yy = x[:n],y[:n]
        f.check(lock['prefix']==f.sha([xx,yy])==paid['locks'][cap]['prefix'] and
                set(lock['stats'])==set(lock['graphs'])==set(ARMS),'selection prefix')
        models,info,direct = audit.choose(xx,yy,nets)
        stats['decisions'].update(direct=int(direct), learned=int(not direct),
                                  logits=(0 if direct else len(audit.NETS)))
        for arm in ARMS:
            graph = lock['graphs'][arm]
            model = graph['model']
            data = lock['stats'][arm]
            if arm in models:
                expected = dict(direct=True) if direct else (
                    dict(logits=info[arm]) if arm in audit.NETS else info[arm])
                f.check(f.wire(data)==f.wire(expected) and f.wire(model)==f.wire(models[arm]),
                        'choice '+arm)
            else:
                scale,source = (1,'prior') if arm=='partial' else (4,'extended')
                audit.check_sample(data,paid['locks'][cap]['stats'][source],model,scale,xx,yy)
                stats['posteriors'][arm].update(programs=1,nonzero_loss=int(data['cost']>0),
                        repaired=int(bool(data['replaced'])),fallback=int(data['fallback']),
                        declared_incomplete=int(not data['search_complete']),
                        scored_readers=0 if data['control'] else 21)
            tag = f.sha(model)
            if tag not in seen:
                seen[tag] = freeze(model,words)
            frozen,raw,trace,charge = seen[tag]
            f.check(f.wire(graph)==f.wire(frozen),'program lock')
            limits = stats['limits']
            for key in ('cells','nodes','size'):
                limits[key] = max(limits[key],graph[key])
            limits['charge'] = max(limits['charge'],charge)
            choices[arm+'-'+cap] = graph,f.final(trace)
            if arm=='live':
                edits_for_lock = edits(raw,trace,model[0],words)
                interventions[cap] = edits_for_lock
                for modified,_,cost in edits_for_lock.values():
                    limits['edit_charge'] = max(limits['edit_charge'],cost)
                    limits['edit_nodes'] = max(limits['edit_nodes'],len(json.loads(modified)['nodes']))
        ratings = {}
        for key,(graph,values) in choices.items():
            arm,when = key.split('-')
            record = score(graph,values,n,y,truth,device,y[0]==5)
            ratings[key] = record
            cell = stats['arm'][arm][when+'/'+cap]
            cell.update(grades=1,paid=min(record['paid']),hits=record['hits'],
                        fits=int(min(record['paid'])==0),loss=record['loss'],
                        reversed_vs_first=int(record['flag']!=reverse))
            if when!=cap:
                first = record['first'] or 33
                bucket = ('by16' if first<=16 else '17to24' if first<=24 else
                          '25to32' if first<=32 else 'none')
                stats['first'][arm][bucket] += 1
                if judgments['16']['scores'][key]['flag']!=record['flag']:
                    cell['sign_change'] += 1
            if buyer=='information' and k in ('last','total'):
                stats['primary'][k][key+'/'+cap] += record['hits']
        surgery = {}
        for when,variants in interventions.items():
            result = memory.entry(ratings['live-'+when],variants,xx,yy,truth)
            memory.tally(stats['memory'][when+'/'+cap],result,truth)
            surgery[when] = result
        expected = dict(lock=f.sha(locks),truth=f.sha(truth),scores=ratings,surgery=surgery)
        f.check(f.wire(judgments[cap])==f.wire(expected),'grade '+cap)


def run(evidence,root,params):
    def read(part):
        return json.loads((root/part).read_bytes())

    nets,keys = audit.snapshots(params)
    files = {name:f.sha((evidence/name).read_bytes()) for name in SOURCES}
    later = {**files,**{name:f.sha((evidence/name).read_bytes())
                      for name in ('prefill/evaluate.py','prefill/judge.py')}}
    stats = dict(arm=defaultdict(lambda:defaultdict(Counter)),posteriors=defaultdict(Counter),
                 limits=Counter(),memory=defaultdict(Counter),first=defaultdict(Counter),
                 primary=defaultdict(Counter),decisions=Counter())
    checked = []
    for buyer in cold.BUYERS:
        f.check(read(f'buy/{buyer}/key')=={k:files[k] for k in cold.SOURCES},'original manifest')
        f.check(read(f'select/{buyer}/key')==dict(keys=keys,files=files),'selection manifest')
        for n in ('16','32'):
            f.check(read(f'judge{n}/{buyer}/key')==dict(keys=keys,files=later),'grading manifest')
        for g in range(16):
            for k in f.NAMES:
                suffix = f'/{buyer}/{g}-{k}.json'
                paid = read('buy'+suffix)[0]
                selected = read('select'+suffix)[0]
                grades = {n:read('judge'+n+suffix)[0] for n in ('16','32')}
                try:
                    verify(buyer,g,k,paid,selected,grades,nets,stats)
                except ValueError as exc:
                    raise ValueError(suffix+' '+str(exc)) from exc
                checked.append([buyer,g,k,f.sha(selected),f.sha(grades)])
    stats.update(paths=len(checked),digest=f.sha(checked),keys=keys,
                 choices=len(checked)*24,grades=len(checked)*36,edits=len(checked)*9,
                 fresh_ratings=len(checked)*45*128)
    return stats


if __name__=='__main__':
    data = Path(sys.argv[1])
    model_dir = Path(sys.argv[2]) if len(sys.argv)>2 else data
    print(json.dumps(run(Path.cwd(),data,model_dir),indent=2,sort_keys=True))
