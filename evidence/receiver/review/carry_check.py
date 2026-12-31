"""Independent receiver approval transfer reader using a 12-byte guard only."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import sys
import numpy as np

from receiver.review import pool_check as pc
from receiver.review import grade_check as gc
from receiver.review.practice_check import digest,load,stamp,require,wire

MAP = (1,0,6,7,2,3,4,5)
RULE = {wire(v):i for i,v in enumerate(pc.sc.RULES)}
COUNT = 2048
SEED = 19496350


def payload(guard):
    require(wire(guard) in RULE,'guard')
    return bytes(entry for pair in guard for entry in pair)


def bind(raw,wrong=False):
    require(type(raw) is bytes and len(raw)==12,'payload size')
    pairs = [list(raw[k:k+4]) for k in (0,4,8)]
    require(payload(pairs)==raw,'payload grammar')
    terms = []
    for i,u,j,v in pairs:
        a,b = sorted(((MAP[i],u^int(wrong)),(MAP[j],v^int(wrong))))
        terms.append([*a,*b])
    target = sorted(terms)
    require(wire(target) in RULE,'bound grammar')
    return target


def goals(g):
    rng = Random(19396350+g)
    identities = (0,2,1,3,4,5,6)
    result = []
    for ids,parents in gc.p.SCHEDULES:
        for _ in range(64):
            events = [gc.p.token(identities[i],identities[int(parent)],rng.randrange(32),rng.randrange(2))
                      for i,parent in enumerate(parents,1)]
            result.append([events[int(i)-1] for i in ids])
    return result


def reference(g,law,related):
    base,sign = gc.p.source(g)[law]
    rng = Random(19296350+g)
    def rule():
        positions = rng.sample(range(8),6)
        items = [(p,rng.randrange(2)) for p in positions]
        return sorted([*min(u,v),*max(u,v)] for u,v in zip(items[::2],items[1::2]))
    eligible,independent = rule(),rule()
    return [law,bind(payload(base[1])) if related else independent,eligible],1-sign


def sample(x,y):
    require(x==gc.fixed()[:8] and y[0]==y[1],'commissioning and direct tests')
    _,codes,replies = pc.sc.decode(x,y)
    valid = np.flatnonzero(np.all(pc.sc.TRUTH[codes]==np.array(replies)[:,None],axis=0))
    require(len(valid)>0,'unsatisfied direct')
    size = 2*pc.sc.G*len(valid)
    ranks,calls = pc.ranks(SEED,COUNT,size)
    index,eligible = np.divmod(ranks,pc.sc.G)
    mode,approval = np.divmod(index,len(valid))
    samples = np.stack((mode,valid[approval],eligible),axis=1).astype(np.int32)
    pc.compatible(samples,codes,replies)
    return samples,valid,calls,codes,replies


@lru_cache(None)
def predict(g,model):
    return gc.read(json.loads(model),gc.fixed()[:8]+goals(g))


def extract(source,n):
    locked = source['choices'][f'live-{n}']
    entry = locked['graph']
    model = entry['model']
    require(entry==pc.freeze(wire(model)) and model==locked['pool'][0][1],'locked donor')
    return payload(model[1]) if model[1] else b''


FILES = """receiver/carry.md receiver/carry.py receiver/carry.cpp
receiver/host.py receiver/review/fixed.py""".split()
ARMS = ('intact','none','delete','wrong','restore')


@lru_cache(None)
def baseline(encoded):
    x,y = json.loads(encoded)
    draws,valid,calls,codes,answers = sample(x,y)
    half = len(valid)*pc.sc.G
    bill = dict.fromkeys(pc.sc.ZERO,0)
    bill.update(count=2*half,latch=half,recheck=half,approvals=len(valid),
                eligibilities=pc.sc.G,rectangles=2,peak_per_mode=1,splits=0,unions=0,
                pruned=0,conditioning_word_positions=len(codes)*(pc.sc.G//64),
                paid_check_steps=len(codes)*COUNT,draws=COUNT,rng_calls=calls,
                context_bits=8*256*COUNT,fork_evaluations=2*256*COUNT,random_contexts=256)
    return draws,valid,bill,not any(answers)


@lru_cache(None)
def propose(encoded,fragment,wrong,weights):
    # This is the entire adapter input. No law, case label or donor metadata.
    x,y = json.loads(encoded)
    old,support,bill,quiet = baseline(encoded)
    samples = old.copy()
    accepted,trial = False,None
    if fragment:
        terms = bind(fragment,wrong)
        index = RULE[wire(terms)]
        accepted = bool(np.any(support==index))
        trial = [v^(1-y[0]) for v in gc.read(['latch',terms,terms],x)]
        require((trial==y)==accepted,'admission by execution')
        if accepted:
            samples[:,1] = index
    require(np.array_equal(samples[:,[0,2]],old[:,[0,2]]),'unexpected changes')
    loss = pc.distances(samples)
    risks = pc.utilities(samples,loss,{'live':weights},'live')
    position = int(np.argmin(risks))
    fallback = quiet and not accepted
    model = gc.p.LINEAR if fallback else pc.model(samples[position])
    record = dict(accepted=accepted,trial=trial,bytes=len(fragment),fallback=fallback,
                  graph=pc.freeze(wire(model)),original=pc.fingerprint(old),
                  draws=pc.fingerprint(samples),scores=pc.fingerprint(loss),
                  bill=bill,additional_forks=2*COUNT*256,feature_bits=8*COUNT*256)
    return record,[position,float(risks[position]),digest(risks.astype('<f8').tobytes())]


def evaluate(g,proposal,y,truth):
    entry = proposal['graph']
    tag = wire(entry['model'])
    predicted = predict(g,tag)
    sign,loss = gc.rate(y,predicted[:8])
    require(loss[sign]==0 and sign==1-y[0],'recipient fit')
    out = [b^sign for b in predicted[8:]]
    ok = [a==b for a,b in zip(out,truth,strict=True)]
    return dict(sign=sign,paid=loss,answers=out,hits=sum(ok),focus=0,
                sha=entry['sha'],size=entry['size'],parts=[sum(ok[j:j+64]) for j in range(0,256,64)])


def recipient(g,k,case,tape,incoming,w):
    x,y = gc.fixed()[:8],tape['y']
    questions = wire([x,y])
    proposals,risks = {},{}
    for n,message in incoming.items():
        for arm in ARMS:
            text = message if arm in ('intact','restore','wrong') else b''
            label = f'{arm}-{n}'
            proposals[label],risks[label] = propose(questions,text,arm=='wrong',w)
    # From here onwards no solver calls. Generate targets after the choices.
    source,sign = reference(g,k,case=='related')
    labels = [z^sign for z in predict(g,wire(source))]
    truth = labels[8:]
    require(y==labels[:8] and len(truth)==256,'recipient answers')
    expected = dict(y=y,charges=gc.p.charges(x),truth=digest(truth),arms={})
    for label,choice in proposals.items():
        exact = choice['graph']['model'][1]==source[1]
        score = evaluate(g,choice,y,truth)
        expected['arms'][label] = dict(proposal=choice,grade=score,correct=exact)
    for n in incoming:
        for a,b in (('restore','intact'),('delete','none')):
            require(expected['arms'][f'{a}-{n}']==expected['arms'][f'{b}-{n}'],'control parity')
    for arm in ('none','delete'):
        require(expected['arms'][arm+'-16']==expected['arms'][arm+'-32'],'unexposed donor stage')
    require(wire(tape)==wire(expected),f'case {g} {k} {case}')
    return expected,risks,source


def run(root):
    directory,donors = root/'carry',root/'pool'/'seek'
    files = {f'{g}-{k}.json' for g in range(16) for k in pc.sc.NAMES}
    require({v.name for v in directory.glob('*.json')}==files,'case coverage')
    prior = load(donors/'key')
    require(prior['files']==stamp(pc.SOURCES+pc.EXTRA),'donor key')
    weights = tuple(pc.policies(root)['live'])
    require(tuple(prior['weights']['live'])==weights,'shared weight ledger')
    lock = dict(donors=prior,sources=stamp(FILES))
    require(wire(load(directory/'key'))==wire(lock),'transfer key')
    receipts = []
    charges,work = Counter(),Counter()
    totals = defaultdict(Counter)
    tapes,adapters = {},{}
    source_hits = Counter()
    for g in range(16):
        for k in pc.sc.NAMES:
            name = f'{g}-{k}.json'
            source = load(donors/name)[0]
            actual,clocks = load(directory/name)
            messages = {n:extract(source,n) for n in (16,32)}
            origin = [source['choices'][f'live-{n}']['graph']['sha'] for n in messages]
            require(set(actual)=={'x','inputs','payloads','related','unrelated'} and
                    wire(actual['payloads'])==wire({n:v.hex() for n,v in messages.items()}) and
                    actual['inputs']==digest(goals(g)) and actual['x']==gc.fixed()[:8],'interface')
            for n,msg in messages.items():
                work['extracted_bytes'] += len(msg)
                source_hits[n] += int(msg==payload(gc.p.source(g)[k][0][1]))
            for case in ('related','unrelated'):
                data,risks,goal = recipient(g,k,case,actual[case],messages,weights)
                charges.update(data['charges'])
                xy = digest([actual['x'],data['y']])
                require(tapes.setdefault((g,case),xy)==xy,'laws see identical commissioning')
                require(set(clocks[case])==set(data['arms']),'meter coverage')
                receipts.append([g,k,origin,case,digest(data),digest(risks)])
                for name,value in data['arms'].items():
                    arm,n = name.split('-')
                    item = totals[case+'/'+name]
                    baseline_score = data['arms']['none-'+n]['grade']
                    candidate,score = value['proposal'],value['grade']
                    message = messages[int(n)] if arm in ('intact','wrong','restore') else b''
                    port = (xy,message,arm=='wrong')
                    require(adapters.setdefault(port,digest(candidate))==digest(candidate),'same adapter inputs')
                    item['hits'] += score['hits']
                    item['correct'] += value['correct']
                    item['accepted'] += candidate['accepted']
                    item['false'] += int(candidate['accepted'] and not value['correct'])
                    item['fallback'] += candidate['fallback']
                    item['harmed'] += int(score['hits']<baseline_score['hits'])
                    item['helped'] += int(score['hits']>baseline_score['hits'])
                    item['delta'] += score['hits']-baseline_score['hits']
                    if message:
                        guard = bind(message,arm=='wrong')
                        item['valid'] += int(guard==goal[1])
                        require(guard!=goal[1] or candidate['accepted'],'false rejection')
                    work['choices'] += 1
                    work['wire_bytes'] += len(message)
                    work['trials'] += bool(message)
                    work['draws'] += candidate['bill']['draws']
                    work['paid_checks'] += candidate['bill']['paid_check_steps']
                    work['forks'] += candidate['additional_forks']+candidate['bill']['fork_evaluations']
                    work['context_bits'] += candidate['feature_bits']+candidate['bill']['context_bits']
                    work['contexts_per_pass'] += candidate['bill']['random_contexts']
                    work['ratings'] += len(score['answers'])
    return dict(key=digest(lock),records=digest(receipts),adapters=len(adapters),
                purchases=charges,work=work,donor_exact=source_hits,comparisons=totals)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,separators=(',',':')))
