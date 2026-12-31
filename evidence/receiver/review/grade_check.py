"""Replay purchase commitments, locked D01 programs, equivalence and fresh scores."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import json
import math
import sys

import numpy as np
from receiver.review import preflight_check as p
from receiver.review.preflight_check import check, sha, wire

FILES = """receiver/plan.md receiver/screen.md receiver/host.py receiver/screen.py
receiver/review/solver.py receiver/review/solver.cpp receiver/review/fixed.py
lab/receiver_probe.py lab/patch_flow.py lab/graph.py lab/integer_batch.py
bookflow/compile.py rollup/practice.py work/route.py""".split()
OPEN = [[453],[449]]
ROUTE = ['route',[],[]]
KINDS = ('keep','invert','route','latch','recheck')
ARMS = ('start','direct','prior','extended')
UNIT = 26880**2
POINTS = (105,8,15,85,60,19,150,153,102,236,195,247,170,240,68,59)


def load(path):
    raw = path.read_bytes()
    v = json.loads(raw)
    check(raw==wire(v),'noncanonical '+str(path))
    return v


def probe(i,j,*changes):
    target = p.token(2,0,j,1)
    word = [p.token(1,0,i,0),target]
    for k,value in enumerate(changes,3):
        word.extend([p.token(k,1 if k==3 else k-1,value,0),target])
    return word


def fixed():
    # In the fixed sequence equality occupies the least significant bits.
    def bit(v,t):
        return (v>>t)&1
    def metadata(v):
        return 4*bit(v,0)+2*bit(v,1)+bit(v,2)
    items = [(16*(1-bit(v,0))+8*(1-bit(v,1))+metadata(v>>2),metadata(v>>5)) for v in POINTS]
    return OPEN+[probe(*t) for t in items]+[probe(i,j,31-i) for i,j in items[:14]]


def action(w):
    check(len(w) in (2,4),'shape')
    i,j = [(v>>1)&31 for v in w[:2]]
    change = [(w[2]>>1)&31] if len(w)==4 else []
    check(j<8 and w==probe(i,j,*change),'canonical question')
    first = 32*j+(i^24)
    return first if not change else 256+32*first+(change[0]^24)


def posterior(stats,y,k):
    # Check conditional mass relationships, not a second enumeration.
    sign = 1-y[0]
    route = y[1]!=y[0]
    quiet = not route and all(v==sign for v in y[2:])
    pair = stats['by_mode']
    check(len(pair)==2 and all(type(v) is int and 0<=v<=UNIT for v in pair),'by mode')
    prior = sum(pair)+UNIT*(int(route)+2*int(quiet))
    check(stats['count']==sum(pair) and stats['paid']==len(y) and stats['complete'] is True and
          stats['sign']==sign and stats['route'] is route and stats['linear'] is quiet and
          stats['prior_units']==prior>0,'conditional prior')
    check(not route or sum(pair)==0,'route exclusion')
    if k in KINDS[3:]:
        check(pair[int(k=='recheck')]>0,'missing measured mode')
    return prior


def record_tape(buyer,k,tape,decisions):
    x,y,events = (tape[t] for t in ('x','y','events'))
    check(len(x)==len(y)==len(events)==32 and x[:2]==OPEN and
          all(type(v) is int and v in (0,1) for v in y),'framing')
    check(wire(tape['bill'])==wire(p.charges(x)),'bill')
    if buyer=='fixed':
        check(x==fixed(),'fixed schedule')
    seen = set()
    pair = [UNIT,UNIT] if y[0]==y[1] else [0,0]
    mass = UNIT*4 if y[0]==y[1] else UNIT
    for n,(q,event) in enumerate(zip(x,events)):
        s = event['stats']
        prefix = [x[:n],y[:n]]
        check(event==dict(before=sha(prefix+[q,s]),stats=s),'pre-reply commitment')
        key = buyer,sha(prefix)
        check(decisions.setdefault(key,event['before'])==event['before'],'inconsistent prehistory')
        if n<2 or buyer=='fixed':
            check(s=={},'unscored event')
            continue
        check(posterior(s,y[:n],k)==mass and all(i<=j for i,j in zip(s['by_mode'],pair)),'mass flow')
        pair = s['by_mode']
        code = action(q)
        check(s['action']==code and code not in seen,'action')
        check(s['ranked_queries']==(1 if s['route'] else 8448-len(seen)),'action count')
        seen.add(code)
        a = s['one_units']
        check(type(a) is int and 0<=a<=mass,'vote range')
        entropy = sum(-(b/mass)*math.log2(b/mass) for b in (a,mass-a) if b)
        check(abs(entropy-s['entropy_bits'])<1e-12,'entropy')
        mass = a if y[n] else mass-a
        check(mass>0,'reply outside prior')
        if s['route']:
            check(code==n-2 and mass==UNIT,'route order')
    return mass if buyer=='entropy' else None


def decision(stats,model,y,k,scale):
    total = posterior(stats,y,k)
    check(stats['scale']==scale,'solver scale')
    if stats['linear'] or stats['route']:
        check(model==(ROUTE if stats['route'] else p.LINEAR) and
              all(stats[t]==0 for t in ('draws','proposals','ranked','check_draws','deliveries')),
              'known controls')
        return total
    check(model[0] in KINDS[3:] and stats['by_mode'][int(model[0]=='recheck')]>0,'selected mode')
    n = stats['count']
    d,c = min(n,2048*scale),min(n,1024*scale)
    r,b = stats['refinements'],stats['ranked']
    attempts = d+4*scale*r*(1+2*3*6*4)
    check((r==0 if n==d else 1<=r<=4) and d<=b<=n and
          stats['proposals']==attempts==b+stats['duplicates']+stats['incompatible'],'search work')
    cheap = stats['incompatible']
    check((b-d)*(len(y)-2)+cheap<=stats['paid_check_steps']<=(b-d+cheap)*(len(y)-2),'rejections')
    for m,g,h,a,u,v in [('draws','metadata_goals','selected_id_hits','estimate',d,2048),
                        ('check_draws','check_goals','check_id_hits','check',c,1024)]:
        z = stats[h]
        check((stats[m],stats[g])==(u,v) and 0<=z<=u*v and stats[a]==(1+z/(u*v))/2,'score estimate')
    expected = 2048*(d+b)+1024*(c+1)
    check(stats['terminal_evaluations']==expected and stats['deliveries']==29*expected//4,'search charge')
    return total


def separator(model,flag,reference,sign):
    """Return a shortest type of witness (1, 2, 4, 6 events), or None."""
    if flag!=sign:
        return OPEN[0]
    if (model==ROUTE)!=(reference==ROUTE):
        return OPEN[1]
    left,right = [p.machine(wire(m))[4:] for m in (model,reference)]
    def mismatch(t):
        return next(iter(np.argwhere(t).tolist()),None)
    row = mismatch(left[0][:,:8]^right[0][:,:8])
    if row:
        return probe(*row)
    long = None
    for j in range(8):
        grids,stay = [],[]
        for m,(a,d) in zip((model,reference),(left,right)):
            first = ~a[:,j]&d[:,j]
            final = a[:,j] if m[0]=='latch' else a[:,j]&d[:,j]
            grids.append(np.outer(first,final))
            stay.append(~a[:,j] if m[0]=='latch' else first)
        cross = mismatch(grids[0]^grids[1])
        if cross:
            return probe(cross[0],j,cross[1])
        difference = mismatch(stay[0]^stay[1])
        if difference and grids[0].any() and long is None:
            i,t = mismatch(grids[0])
            long = probe(i,j,difference[0],t)
    return long


def read(model,words):
    """Re-execute graph and independently track statuses and all committed fields."""
    by_len = defaultdict(list)
    for i,w in enumerate(words):
        p.validate(w,10)
        by_len[len(w)].append(i)
    result = [None]*len(words)
    for ids in by_len.values():
        trace = p.compare_states(model,np.asarray([words[i] for i in ids],dtype='i8'))
        for i,v in zip(ids,trace[:,-1].tolist()):
            result[i] = v
    return result


@lru_cache(None)
def resolution(model_key,head,ref_key,sign):
    model,reference = json.loads(model_key),json.loads(ref_key)
    w = separator(model,head,reference,sign)
    if w is None:
        return 0
    check((read(model,[w])[0]^head)!=(read(reference,[w])[0]^sign),'failed separating word')
    return len(w)


def rate(y,prediction):
    loss = sum(v!=w for v,w in zip(y,prediction,strict=True))
    return int(loss*2>len(y)),[loss,len(y)-loss]


def audit(buyer,g,k,case,grades,decisions,fits):
    tape,locks = case['tape'],case['locks']
    final = record_tape(buyer,k,tape,decisions)
    x,y = tape['x'],tape['y']
    check(set(locks)=={'16','32'},'lock deadlines')
    shifts = {}
    for t,f in locks.items():
        n = int(t)
        prefix = sha([x[:n],y[:n]])
        check(prefix==f['prefix'] and fits.setdefault(prefix,sha(f))==sha(f),'freeze')
        check(set(f['graphs'])==set(ARMS) and set(f['stats'])==set(ARMS[2:]),'arm coverage')
        for name,v in f['graphs'].items():
            m = v['model']
            check(wire(v)==wire(dict(model=m,**p.machine(wire(m))[2])),'graph')
            if name in ARMS[:2]:
                check(m==(ROUTE if name=='direct' and y[0]!=y[1] else p.LINEAR),'baseline')
                continue
            s = f['stats'][name]
            mass = decision(s,m,y[:n],k,1 if name=='prior' else 4)
            check(f['stats']['prior']['by_mode']==s['by_mode'],'scale support')
            if buyer=='entropy':
                if n==16:
                    a = tape['events'][16]['stats']
                    check(a['by_mode']==s['by_mode'] and a['prior_units']==mass,'16 support')
                else:
                    check(final==mass,'32 support')

    goals,refs = p.fresh(g),p.source(g)
    reference,sign = refs[k]
    def simulate(model):
        key = wire(model)
        if key not in shifts:
            shifts[key] = read(model,x+goals)
        return shifts[key]
    paid = [z^sign for z in simulate(reference)]
    check(y==paid[:32],'receiver labels')
    truth = paid[32:]
    split = []
    if k in KINDS[3:]:
        other = 'latch' if k=='recheck' else 'recheck'
        alt,flag = refs[other]
        split = [i for i,z in enumerate(simulate(alt)[32:]) if (z^flag)!=truth[i]]
    result = {}
    for n in (16,32):
        expected = dict(lock=sha(locks),truth=sha(truth),split=len(split),scores={})
        for t in ('16','32'):
            if int(t)>n:
                continue
            for name,v in locks[t]['graphs'].items():
                m = v['model']
                raw = simulate(m)
                head,losses = rate(y[:n],raw[:n])
                if int(t)==n and name in ARMS[2:]:
                    check(losses[head]==0 and head==locks[t]['stats'][name]['sign'],'fit mismatch')
                answers = [z^head for z in raw[32:]]
                correct = [u==w for u,w in zip(answers,truth,strict=True)]
                width = resolution(wire(m),head,wire(reference),sign)
                check((width or all(correct)) and (width in (1,2,4) or losses[head]==0),'behavior')
                label = name+'-'+t
                expected['scores'][label] = dict(sha=v['sha'],sign=head,paid=losses,answers=answers,
                    hits=sum(correct),parts=[sum(correct[i:i+64]) for i in range(0,256,64)],
                    focus=sum(correct[i] for i in split),short=width in (0,6),full=width==0,
                    mode=m[0]==reference[0],approve=m[1]==reference[1],renew=m[2]==reference[2])
                result[n,label] = width
        check(wire(grades[n])==wire(expected),'grade '+str((buyer,g,k,n)))
    return result


def run(root):
    sources = {f:sha((Path(p.__file__).resolve().parents[2]/f).read_bytes()) for f in FILES}
    histories,models = {},{}
    files = {f'{g}-{k}.json' for g in range(16) for k in KINDS}
    digest = []
    report = {}
    for b in ('entropy','fixed'):
        for stage in ('buy','16','32'):
            directory = root/stage/b
            check(load(directory/'key')==sources and {f.name for f in directory.glob('*.json')}==files,
                  'provenance and coverage '+str(directory))
        bills = {n:Counter() for n in (16,32)}
        widths = Counter()
        scores = defaultdict(lambda:[0]*len(KINDS))
        splits = Counter()
        for g in range(16):
            for i,k in enumerate(KINDS):
                f = f'{g}-{k}.json'
                case,bill = load(root/'buy'/b/f)
                check(len(bill['inference_ns'])==(30 if b=='entropy' else 0),'inference calls')
                grades = {n:load(root/str(n)/b/f)[0] for n in (16,32)}
                outcomes = audit(b,g,k,case,grades,histories,models)
                digest.append([b,g,k,sha(case),sha(grades[16]),sha(grades[32])])
                for n in bills:
                    bills[n].update(p.charges(case['tape']['x'][:n]))
                splits[k] += grades[32]['split']
                for (n,label),length in outcomes.items():
                    v = grades[n]['scores'][label]
                    widths[length] += 1
                    stage = str(n)+'/'+label
                    scores[stage+'/hits'][i] += v['hits']
                    if label.split('-')[0] in ARMS[2:]:
                        for metric in ('focus','short','full'):
                            scores[stage+'/'+metric][i] += v[metric]
        report[b] = dict(charges=bills,separators=widths,split=splits,scores=scores)
    return dict(sources=sha(sources),data=sha(digest),tapes=len(digest),grades=12*len(digest),
                unique_fits=len(models),unique_decisions=len(histories),order=KINDS,buyers=report)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,separators=(',',':')))
