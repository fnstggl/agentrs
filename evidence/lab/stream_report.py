"""Paired history bootstrap for the locked parser experiment. No case filtering."""
import json,sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .decide import structural
from .stream_panel import KINDS
from .stream_session import predict,fit
from .stream_synth import compile_roles,complete
from .worlds.stream_edit import device
from .run import digest
from test_stream_edit import shape,minimal

RESTART=('batch','shuffle','wide','timed','merge')
BUDGETS=('16','32')

def draw(clusters):
    ids={}
    code=np.array([ids.setdefault(c,len(ids)) for c in clusters])
    k=len(ids)
    pick=np.random.default_rng(152).integers(k,size=(20000,k))
    mass=np.bincount(code)[pick].sum(1)
    def interval(values):
        totals=np.bincount(code,weights=values)
        assert mass.min()>0
        means=totals[pick].sum(1)/mass
        return np.quantile(means,[.025,.975]).tolist()
    return interval

def load(folder):
    costs=defaultdict(Counter)
    headers=[]
    entries=[]
    for h in range(8):
        lines=list(map(json.loads,(folder/f'panel{h}.jsonl').read_text().splitlines()))
        scores=list(map(json.loads,(folder/f'scores{h}.jsonl').read_text().splitlines()))
        assert len(lines)==66 and len(scores)==64 and lines[0]['history']==lines[-1]['history']==h
        for a in ('live','blind'):
            costs[a+'_practice'].update(lines[0][a]['bill'])
        headers.append(lines[-1])
        for j,(r,e) in enumerate(zip(lines[1:-1],scores,strict=True)):
            seed,kind=r['seed'],r['kind']
            assert (seed,kind)==(e['seed'],e['kind'])==(12000000+h*100+j//4,KINDS[j%4])
            src,hid=device(seed,kind)
            assert minimal(hid) and len(hid['graph'])==e['required']
            assert src['graph']==r['graphs']['source']
            assert len(r['data'])==32 and [len(x) for x,y in r['data']]==[6]*8+[10]*8+[12]*16
            live=r['graphs']['live']
            assert live==r['graphs']['chronological']==r['graphs']['restored']
            assert e['scores']['live']==e['scores']['restored']==e['scores']['chronological']
            assert r['bill']['timed']['cpu_ns']>=r['bill']['live']['cpu_ns']
            serial=r['winner']['winner']
            if serial:
                assert compile_roles(3,complete(src['graph'],serial))[0]==live
            else:
                assert live==src['graph']
            assert bool(serial)==bool(r['winner']['survivors'])
            assert len(r['events'])<=8
            if kind=='escape':
                twin=r['data'][:8],r['data'][8][0],r['events'][:1]
            if kind=='nest':
                assert twin==(r['data'][:8],r['data'][8][0],r['events'][:1])
            for step,a in enumerate(r['events']):
                assert a['prior']==digest(r['data'][:8+step]) and a['step']==step
                assert (a['index'] is None)==(not a['predictions'])
                if a['index'] is not None:
                    assert a['scores'][a['index']]==max(a['scores']) and a['scores'][a['index']]>0
            purchases=r['bill']['live'].get('paid',0)
            assert purchases==sum(a['index'] is not None for a in r['events'])
            assert purchases+r['bill']['live'].get('passive',0)==8
            for arm,b in r['bill'].items():
                if arm=='timed':
                    costs[arm].update(cpu_ns=b['cpu_ns'],starts=len(b['attempts']))
                    for a in b['attempts']:
                        costs['timed_attempts'].update(a['stats'])
                else:
                    costs[arm].update(b)
            for arm,v in r['buyers'].items():
                costs['buyer_'+arm].update(v['bill'])
            costs['assessment']['parent_cpu_ns']+=e['grading_ns']
            e.update(history=h,shape=shape(src),row=r)
            entries.append(e)
    return entries,dict(bill=costs,histories=headers,cpu_ns=sum(x['cpu_ns'] for x in headers),
                        peak_process_KiB=max(x['peak_kib'] for x in headers))

def summarize(rows):
    s=[e['scores'] for e in rows]
    history=[e['history'] for e in rows]
    shapes=[e['shape'] for e in rows]
    hist,geo=draw(history),draw(shapes)
    assert set(history)==set(range(8))
    def mean(y):
        return sum(y)/len(y)
    def value(a,n):
        return np.array([x[a][n][0] for x in s])
    def effect(d):
        return dict(mean=float(d.mean()),history95=hist(d),shape95=geo(d),
                    by_history=[float(d[np.array(history)==i].mean()) for i in range(8)],
                    better_tied_worse=[int(np.sum(t)) for t in (d>0,d==0,d<0)])
    scores={}
    diff={}
    for a,b in s[0].items():
        scores[a]={}
        for n in b:
            v=value(a,n)
            scores[a][n]=dict(quality=float(v.mean()),exact=sum(x[a][n][1] for x in s))
            if n!='8':
                diff[a+'@'+n]=effect(value('live',n)-v)
    for n in BUDGETS:
        diff['cut_minus_library@'+n]=effect(value('cut',n)-value('library',n))
    diff['gain8to16']=effect(value('live','16')-value('before','8'))
    diff['gain16to32']=effect(value('live','32')-value('live','16'))
    counts=Counter()
    examples=[]
    for e in rows:
        r=e['row']
        g=r['graphs']['live']
        won=r['winner']['winner']
        shared=False
        if won:
            # Count a learned instruction reached in more than one caller context.
            shared=any(sum(u in row for row in won[0][:3])>1 for u in range(3,len(won[0])))
        exact=e['scores']['live']['16'][1]
        counts.update(extinct=int(not won),shared_entry=int(shared),shared_exact=int(shared and exact),
                      edited=int(bool(r['edge'])),tokens=len(r['tokens']),
                      reopened=r['bill']['live'].get('reopen',0),
                      paid=r['bill']['live'].get('paid',0),
                      distinct_forecasts=sum(len(set(map(tuple,v['predictions'])))>1 for v in r['events']),
                      first_choice_changed_by_cut=int(r['data'][8][0]!=r['buyers']['cut']['extra'][0][0]),
                      path_changed_by_cut=int(r['data'][8:16]!=r['buyers']['cut']['extra']))
        for n in (16,32):
            d=r['data'][:n]
            m=g,fit(g,d)
            if all(predict(m,w)==y for w,y in d):
                counts['fit'+str(n)]+=1
                counts['fit_wrong'+str(n)]+=int(not e['scores']['live'][str(n)][1])
        if exact and shared and e['required']>=7:
            examples.append(r['seed'])
    return dict(n=len(rows),shapes=len(set(shapes)),states=Counter(e['required'] for e in rows),
               mean_graph_size=mean([e['learned'] for e in rows]),audit=counts,deep_examples=examples,
               scores=scores,live_minus=diff)

def verdict(groups):
    def bound(kind,arm,n):
        return groups[kind]['live_minus'][arm+'@'+n]['history95'][0]
    harm={k:[-bound(k,'source',n) for n in BUDGETS] for k in ('keep','relabel')}
    result={}
    for k in ('escape','nest'):
        def lowers(arm):
            return [bound(k,arm,n) for n in BUDGETS]
        lib=lowers('library')
        restart=[min(bound(k,a,n) for a in RESTART) for n in BUDGETS]
        late={a:bound(k,a,'32') for a in ('batch32','merge32')}
        edge=min(lowers('cut'))>0 and all(groups[k]['live_minus']['cut_minus_library@'+n]['mean']<=0
                                         for n in BUDGETS)
        ok=structural(restart,lib,sum(harm.values(),[]),edge)
        result[k]=dict(library_lower=lib,restart_lower=restart,full32_lower=late,
                       cut_and_restore=edge,passes=bool(ok and min(late.values())>0))
    return dict(harm_upper=harm,structural=result,passes=all(x['passes'] for x in result.values()))

def report(folder):
    rows,bills=load(folder)
    groups={k:summarize([e for e in rows if e['kind']==k]) for k in KINDS}
    for d in (1,2):
        groups['depth'+str(d)]=summarize([e for e in rows if e['kind']=='nest' and
                                          (e['required']>=7)==(d==2)])
    return dict(gate=verdict(groups),groups=groups,work=bills,
                note='history95 primary. shape95 independently reclusters on source, not a joint model.')

if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),sort_keys=True,indent=1))
