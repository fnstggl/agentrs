"""Independent algebraic, selection and forecast checks on armature archives."""
import base64
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
import json
import lzma
from pathlib import Path
from random import Random

import numpy as np

AXES = (1,-1,2,-2,3,-3)
MASKS = ((),*combinations(range(6),3))
KINDS = ('coupled','play','keep','recode')
BUYERS = ('fixed','passive','feedback')
NOPT = 6*(15+6)*2


def check(test,why):
    if not test:
        raise ValueError(why)


def sig(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def digest(x):
    return sha256(x.astype('<i2').tobytes()).hexdigest()


def archive(h):
    raw = Path(f'armature/pilot-{h}.xz.b64').read_bytes()
    data = lzma.decompress(base64.b64decode(raw.strip(),validate=True))
    rows = list(map(json.loads,data.splitlines()))
    check([(d['group'],d['kind']) for d in rows]==[(h,k) for k in KINDS],'orders')
    return rows,sha256(data).hexdigest()


def draw(h):
    rng = Random(6127351+h)
    def vector(m):
        return [rng.randrange(-m,m+1) for _ in range(3)]
    def chain(pairs):
        links = []
        last = 0
        for drives in pairs:
            axis = rng.choice([a for a in sorted(AXES) if abs(a)!=last])
            v = vector(4)
            while v==[0]*3:
                v = vector(4)
            links.append([axis,v,drives,0])
            last = abs(axis)
        return links
    original = chain([[i] for i in range(6)])
    cycle = rng.sample(range(6),6)
    pairs = [sorted(pair) for pair in zip(cycle,cycle[1:]+cycle[:1])]
    rng.shuffle(pairs)
    changed = chain(pairs)
    play = mask(changed,rng.sample(range(6),3))
    old,lens,new = [vector(10) for _ in range(3)]
    while new==old:
        new = vector(10)
    return original,[(changed,lens),(play,lens),(original,old),(original,new)]


def stimuli(h):
    def words(key,count,length=6,alphabet=12):
        rng = Random(f'arm-dev/{h}/{key}')
        return [[rng.randrange(alphabet) for _ in range(length)] for _ in range(count)]
    start = [[i]*6 for i in range(6)]+words('positive',2,6,6)
    fixed = [[(j+i)%6+r for i in range(3) for r in (0,6)] for j in range(6)]
    fixed += [[i+6*((i+j)%2) for i in range(6)] for j in range(2)]
    public = dict(start=start,fixed=fixed,options=[words(f'buy/{i}',32) for i in range(8)],
                  late=words('late',16),design=words('design',32,12))
    return public,words('goals',128,12)


# Polarized unit axes. Column vector rotation by 90 degrees is nn' + [n]x.
UNIT = {a:np.eye(3,dtype=int)[abs(a)-1]*int(np.sign(a)) for a in AXES}
ROT = {a:np.stack([np.linalg.matrix_power(np.outer(u,u)+np.cross(u,np.eye(3,dtype=int)).T,i)
                   for i in range(4)]) for a,u in UNIT.items()}


def mask(g,indices):
    return [[axis,offset,drives,int(i in indices)] for i,(axis,offset,drives,p) in enumerate(g)]


def motion(g,tapes):
    x = np.asarray(tapes)
    frame = np.eye(3,dtype=int)
    total = np.zeros((*x.shape,3),int)
    for a,d,motors,play in g:
        hits = np.isin(x%6,motors)
        pulses = hits*np.where(x<6,1,-1)
        if play:
            prev = np.maximum.accumulate(hits*np.arange(1,x.shape[1]+1),axis=1)
            last = np.take_along_axis(np.column_stack([np.zeros(len(x),int),pulses]),prev,1)
            pulses[:,1:] *= last[:,:-1]*pulses[:,1:]>=0
        frame = frame@ROT[a][pulses.cumsum(1)%4]
        total += frame@np.asarray(d)-d
    return total


def moment(g):
    s = np.cumsum([r[1] for r in reversed(g)],axis=0)[::-1].copy()
    for i,(a,_,_,_) in enumerate(g):
        s[i,abs(a)-1] = 0
    return tuple((a,tuple(u),tuple(m),p) for (a,d,m,p),u in zip(g,s.tolist()))


def edges(d):
    # A^(-2)d2 / 2 = U-V = T.  Cross the first equation by the
    # earlier axis to eliminate the axial null space in one step.
    for a,b in product(AXES,repeat=2):
        A,B = ROT[a],ROT[b]
        v,w = UNIT[a],UNIT[b]
        twice = A[2]@d[1]
        if np.any(twice%2):
            continue
        t = twice//2
        if a==-b:
            if v@t==0 and np.array_equal(A@t-t,d[:4][[3,0,1,2]]):
                yield a,b,tuple(t),None
        else:
            numerator = -np.cross(v,A[3]@d[0]-t+np.cross(w,t))
            scale = 1+v@w
            if np.any(numerator%scale):
                continue
            u = numerator//scale
            z = u-t
            if v@u or w@z or np.max(abs(np.r_[u,z]))>24:
                continue
            pred = (A@(t+B@z)[:,:,None]).squeeze(-1)-u
            if np.array_equal(pred,d[:4][[3,0,1,2]]):
                yield a,b,tuple(u),tuple(z)


def match(edges):
    # Joint candidates are perfect matchings of twelve motor endpoints.
    # No traversal anchor, guessed cycle order or host structure.
    axes = [a for pair in edges for a in pair[:2]]
    points = [p for a,b,u,v in edges for p in ((u,v) if v is not None else (None,None))]
    def assign(free,paired):
        if free:
            x = free[0]
            for y in free[1:]:
                if x//2==y//2 or axes[x]!=axes[y]:
                    continue
                if None not in (points[x],points[y]) and points[x]!=points[y]:
                    continue
                yield from assign([j for j in free[1:] if j!=y],paired+[(x,y)])
            return
        joints = {value:i for i,pair in enumerate(paired) for value in pair}
        precedes = [(joints[2*i],joints[2*i+1]) for i in range(6)]
        reached = {0}
        for _ in range(5):
            reached |= {v for edge in precedes if reached.intersection(edge) for v in edge}
        if len(reached)<6:
            return
        values = [points[x] or points[y] for x,y in paired]
        for _ in range(6):
            for (_,_,t,v),(j,k) in zip(edges,precedes):
                if v is not None:
                    continue
                if values[k] is not None and values[j] is None:
                    values[j] = tuple(np.add(t,values[k]))
                elif values[j] is not None and values[k] is None:
                    values[k] = tuple(np.subtract(values[j],t))
        if any(z is None for z in values):
            return
        for (_,_,u,v),(j,k) in zip(edges,precedes):
            if v is None and tuple(np.subtract(values[j],values[k]))!=u:
                return
        verts = [(axes[x],tuple(map(int,values[i])),tuple(sorted((x//2,y//2))))
                 for i,(x,y) in enumerate(paired)]
        for rank in permutations(range(6)):
            if all(rank[j]<rank[k] for j,k in precedes):
                ordered = tuple(t for _,t in sorted(zip(rank,verts)))
                if all(abs(q[0])!=abs(r[0]) for q,r in zip(ordered,ordered[1:])):
                    yield ordered
    yield from assign(list(range(12)),[])


def choices(geometry,rest):
    # Forward DP counts every physical realization and retains the least
    # axial sequence ending in each tail, including the camera constraint.
    prior = {tuple(rest):(1,())}
    for j,(axis,u,m) in enumerate((*geometry,(1,(0,0,0),()))):
        k = abs(axis)-1
        limit = 4*(6-j)
        current = {}
        for t in range(-limit,limit+1):
            tail = (*u[:k],t,*u[k+1:])
            count,path = 0,None
            for x,(ways,history) in prior.items():
                gap = max(abs(a-b) for a,b in zip(x,tail))
                if gap>(4 if j else 10) or j and not gap:
                    continue
                count += ways
                if path is None or history<path:
                    path = history
            if count:
                current[tail] = count,path+(tail,)
        prior = current
    if prior:
        count,tails = next(iter(prior.values()))
        chain = [[a,[v-w for v,w in zip(x,y)],list(m),0]
                 for (a,u,m),x,y in zip(geometry,tails,tails[1:])]
        return count,chain


def decode(start):
    rest = np.array(start[0][1][0])
    traces = np.array([y[1:] for x,y in start[:6]])-rest
    options = [list(edges(d)) for d in traces]
    solutions = {}
    for selected in product(*options):
        for geometry in match(selected):
            found = choices(geometry,rest.tolist())
            if found:
                solutions[geometry] = found
    return options,list(solutions.values())


def paid_delta(rows):
    x,y = zip(*rows)
    ys = np.array(y)
    return x,ys[:,1:]-ys[:,0:1]


def fit(g,rows):
    x,y = paid_delta(rows)
    return np.array_equal(motion(g,x),y)


def prefix(old,start):
    options,all_shapes = decode(start)
    keep = fit(old,start)
    if keep:
        check(not all_shapes,'paired alternative to direct drives')
        return [old],1,(0,0,0)
    viable = [(n,g) for n,g in all_shapes if fit(g,start)]
    check(len(viable)==1,'solo and positive mixtures')
    n,shape = viable[0]
    cond = (sum(map(len,options)),sum(z[-1] is None for os in options for z in os),len(all_shapes))
    return [mask(shape,idx) for idx in MASKS],n,cond


def receipt(log,bank,n,keep,counts,stats):
    check(log['keep']==keep and log['count']==len(bank) and log['bank']==sig(bank),'join receipt')
    check(log['steps']==(NOPT+6*(1+(not keep)*len(bank)))*6*n,'compatibility work')
    bill = log['join']
    stats.update(solves=1,join=bill['work'],validation=log['steps'])
    if keep:
        check(bill==dict(capped=0,work=0),'keep shortcut')
        return
    check((bill['pair_choices'],bill['singular'],bill['shapes'])==counts,'geometry counts')
    check(bill['pair_trials']==216 and bill['mixed_fits']==1 and bill['play_trials']==21 and
          bill['accepted']==len(bank)==21-bill.get('play_skips',0),'survivors')
    charged = sum(bill[z] for z in ('pair_trials','join_checks','orders','axial_trials',
                                    'offset_trials','play_trials','pulses'))
    check(charged==bill['work']<=bill['limit']==500000 and bill['complete']==1 and
          bill['capped']==bill['timeout']==0,'join budget')


def acquisition(path,buyer,start,counts,keep,public,truth,stats):
    session,rows = path['session'],path['paid']
    check(len(rows)==32 and [x for x,y in rows[:8]]==public['start'] and
          [x for x,y in rows[16:]]==public['late'],'shared tapes')
    check([y for x,y in rows]==truth([x for x,y in rows]),'paid positions')
    receipt(session['prefix'],start,8,keep,counts,stats)
    bank,steps = start,0
    support = [len(bank)]
    for i,(offer,logged) in enumerate(zip(public['options'],session['commits'],strict=True)):
        words = {'fixed':[public['fixed'][i]],'feedback':offer,'passive':offer[:1]}[buyer]
        pred = np.array([motion(g,words) for g in bank])
        # Direct unequal ordered pairs over six observed positions.
        scores = np.any(pred[:,None]!=pred[None,:],axis=(-1,-2)).sum((0,1)).tolist()
        pick = scores.index(max(scores))
        entry = dict(rows=sig(rows[:8+i]),bank=sig(bank),n=len(bank),words=sig(words),
                     forecasts=digest(pred),scores=scores,pick=pick,word=words[pick])
        check(dict(entry,seal=sig(entry))==logged,'challenge commitment')
        word,ys = rows[8+i]
        check(word==words[pick],'selected tape')
        steps += (NOPT+len(bank)*6)*6*len(words)
        bank = [g for g,q in zip(bank,pred) if np.array_equal(q[pick],np.asarray(ys[1:])-ys[0])]
        support.append(len(bank))
    check(steps==session['steps'] and len(bank)==session['n'] and sig(bank)==session['bank'],
          'acquisition result')
    stats.update(commits=8,query=steps,resets=len(rows),pulses=6*len(rows))
    return bank,support


def library(old,rows):
    def edits():
        yield old
        for j,(a,v,m,p) in enumerate(old):
            for b in AXES:
                if b!=a:
                    yield old[:j]+[[b,v,m,p]]+old[j+1:]
            for i in range(6):
                if i not in m:
                    yield old[:j]+[[a,v,sorted(m+[i]),p]]+old[j+1:]
            yield old[:j]+[[a,v,m,1-p]]+old[j+1:]
    x,y = paid_delta(rows)
    bank = list(edits())
    losses = [int(((motion(g,x)-y)**2).sum()) for g in bank]
    index = losses.index(min(losses))
    return bank[index],dict(loss=losses,selected=index,steps=(NOPT+6*len(bank))*len(x)*6)


def grade(path,old,actual,goals,answers,cache,stats):
    check(sig(path['frozen'])==path['lock'],'freeze')
    graphs = dict(start=old,reference=actual,**path['frozen'])
    for n in ('16','32'):
        if n=='32':
            graphs.update({k+'32':g for k,g in path['rebuilt'].items()})
        scores = path['scores'][n]
        check(set(scores)==set(graphs),'competitors')
        for name,g in graphs.items():
            record = scores[name]
            if n=='32' and name in path['scores']['16']:
                check(record==path['scores']['16'][name],'frozen score')
            key = sig(g)
            if key not in cache:
                head = (answers[0,0]-np.sum([v for a,v,d,p in g],axis=0)).tolist()
                result = np.broadcast_to(answers[0,0],answers.shape).copy()
                result[:,1:] += motion(g,goals)
                gap = np.max(np.abs(result-answers),axis=-1)
                cache[key] = dict(head=head,positions=int((gap[:,1:]==0).sum()),
                    perfect=int((gap.max(1)==0).sum()),exact=int((gap[:,-1]==0).sum()),
                    correct=int((gap[:,-1]<=1).sum()),total_distance=int(gap[:,-1].sum()),
                    predictions=digest(result),bytes=record['bytes'],hash=record['hash'])
            check(record==cache[key],'fresh scores')
            stats.update(grades=1)
            if name in ('first','first32','vote','vote32'):
                check(record['perfect']==128,'perfect recovery')
                stats.update(join_grades=1)


def probe(bank):
    words = [[j+shift for j in m for shift in (0,6)] for m in permutations(range(6),3)]
    pred = np.array([motion(g,words) for g in bank])
    group = [words.index(w) for w in ([0,6,1,7,2,8],[3,9,4,10,5,11])]
    check(len(set(map(bytes,pred[:,group])))==21,'two-tape challenge')
    pick = next(i for i,col in enumerate(pred.swapaxes(0,1)) if len(set(map(bytes,col)))==21)
    return words[pick]


def audit(h):
    records,source = archive(h)
    old,pairs = draw(h)
    public,goals = stimuli(h)
    check(len(set(map(tuple,goals+public['design'])))==160,'fresh goals')
    stats,losses,history = Counter(),{},{}
    for d,(actual,camera) in zip(records,pairs,strict=True):
        kind = d['kind']
        check([old,actual,camera,sig(public)]==[d[z] for z in ('old','target','offset','inputs')],'draw')
        rest = np.sum([v for a,v,m,p in actual],axis=0)+camera
        def truth(words):
            points = np.broadcast_to(rest,(len(words),len(words[0])+1,3)).copy()
            points[:,1:] += motion(actual,words)
            return points.tolist()
        answers = truth(goals)
        check(d['goals']==sig(list(zip(goals,answers))),'goal digest')
        start = list(zip(public['start'],truth(public['start'])))
        keep = kind in ('keep','recode')
        bank,realizations,counts = prefix(old,start)
        if kind=='coupled':
            eight,question,shapes,physical = start,probe(bank),counts[2],realizations
        elif kind=='play':
            check(eight==start and physical==realizations,'twins')
        check(set(d['paths'])==set(BUYERS),'buyers')
        cache = {}
        for b,path in d['paths'].items():
            rows = path['paid']
            left,support = acquisition(path,b,bank,counts,keep,public,truth,stats)
            if not keep:
                history[kind+'_'+b] = support
            for n,key in ((16,'frozen'),(32,'rebuilt')):
                info = path['solves'][str(n)]
                result = path[key]
                chosen = [g for g in bank if fit(g,rows[:n])]
                check(len(chosen)==1 and chosen==left,'fresh pool')
                receipt(info,chosen,n,keep,counts,stats)
                check(result['first']==chosen[0]==result['vote'] and
                      info['vote']==dict(i=0,steps=0),'single solution')
                check(moment(actual)==moment(chosen[0]),'all-sequence sufficient condition')
                if keep:
                    check(all(g==old for g in result.values()),'shortcut')
                    continue
                stats.update(physical_match=int(actual==chosen[0]))
                member,detail = library(old,rows[:n])
                check(result['library']==member and info['library']==dict(detail,cpu=info['library']['cpu']),
                      'library')
                words,y = paid_delta(rows[:n])
                for name in ('beam','random'):
                    found = result[name]
                    log = info[name]
                    codes = [(a,list(pair),f) for a,pair,f in product(AXES,combinations(range(6),2),(0,1))]
                    def path_id(graph):
                        return [codes.index((a,m,f)) for a,d,m,f in graph]
                    check(path_id(found)==log['choice'] and log['choice'] in log['levels'][-1]['paths']
                          and log['error']==int(((motion(found,words)-y)**2).sum()),'beam output')
                    ids = path_id(actual)
                    drop = next((i for i,level in enumerate(log['levels'],1)
                                 if ids[:i] not in level['paths']),0)
                    losses.setdefault(f'{name}_{n}',Counter())[drop] += 1
                    stats[name+'_zero'] += int(any(not any(g[1]) for g in found))
                    head = path['scores'][str(n)][name+('32' if n==32 else '')]['head']
                    stats[name+'_camera'] += int(max(map(abs,head))>10)
            grade(path,old,actual,goals,np.array(answers),cache,stats)
        check(d['judge']['fits']==57 and d['judge']['programs']==len(cache) and
              d['judge']['steps']==len(cache)*128*13,'fit counters')
    return dict(group=h,file=source,solo=shapes,realizations=physical,probe=question,
                support=history,losses=losses,stats=stats)


if __name__=='__main__':
    print(json.dumps([audit(h) for h in range(8)],sort_keys=True))
