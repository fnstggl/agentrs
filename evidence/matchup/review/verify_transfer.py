"""Independent check of unsigned transfer, ridge fitting and recipient grades."""
import argparse
from collections import Counter
from itertools import product
from fractions import Fraction
import json
from pathlib import Path
from random import Random
import sys
import numpy as np

if __package__:
    from . import verify_held as v
else:
    import verify_held as v

pilot = v.pilot
check,same,near,raw,sha = v.check,v.same,v.near,v.raw,v.sha
ARMS = ('transfer','delete','wrong','restore','cold','posterior','full','support')
ALL = ('start',*ARMS,'reference')
KINDS = ('same','handoff')
SIDES = ('aligned','misleading')
SIGNS = np.asarray(list(product([-1,1],repeat=6)),np.int64)


def recipient(h,kind,side):
    alias = f'handoff/recipient/{h}/{kind}/{side}'
    rng = Random(alias)
    names = rng.sample(range(8),8)
    if names==list(range(8)):
        names = [1,2,3,4,5,6,7,0]
    recipient_group = h+(400000 if side=='misleading' else 0)
    slots = [edge[:3] for edge in pilot.laws(recipient_group)[kind][0]]
    law = []
    for i,j,d in slots:
        a,b = names[i],names[j]
        if not d:
            a,b = sorted((a,b))
        law.append([a,b,d,2*rng.randrange(2)-1])
    first = next(pilot.stream(alias,'first',1))[0]
    questions = [[first,first],*pilot.stream(alias,'eight',7,equal=True)]
    paid = [[x,y,pilot.answer(law,1,x,y)] for x,y in questions]
    return alias,names,slots,law,paid


def slots_of(spec):
    if not spec:
        return []
    slots = [list(v.LINKS[j]) for j,c in enumerate(spec['edges']) if c!=0]
    check(len(slots)<=6 and len(set(tuple(sorted(x[:2])) for x in slots))==len(slots),
          'invalid donor support')
    return sorted(slots)


def bind(payload,names):
    check(sorted(names)==list(range(8)),'role mapping')
    if payload is None:
        return []
    check(len(payload)<=6 and sorted(payload)==payload,'canonical payload')
    seen = set()
    result = []
    for row in payload:
        check(len(row)==3 and all(type(k) is int for k in row) and tuple(row) in v.LINKS,'wire format')
        i,j,d = row
        identity = frozenset((i,j))
        check(identity not in seen,'same pair twice')
        seen.add(identity)
        a,b = names[i],names[j]
        if not d:
            a,b = sorted((a,b))
        result.append(v.LINKS.index((a,b,d)))
    return sorted(result)


def design(rows):
    nominal,terms = pilot.features([z[:2] for z in rows])
    check(len(rows)==8 and rows[0][0]==rows[0][1] and not np.any(nominal),'balanced prefix')
    labels = np.array([y^rows[0][2]^1 for a,b,y in rows],float)
    return nominal+.5,terms.astype(float),labels


def fit(data,selected):
    """Woodbury update using only an eight-by-eight system, even for 84 coefficients."""
    intercept,features,y = data
    x = features[:,selected]
    beta = np.zeros(len(selected))
    kernel = x@x.T
    for it in range(1,21):
        p = 1/(1+np.exp(np.clip(-(intercept+x@beta),-40,40)))
        variance = p*(1-p)
        score = x.T@(y-p)-beta
        # Invert I+X'DX by conditioning on DX first.
        dual = np.linalg.solve(np.eye(len(x))+variance[:,None]*kernel,variance*(x@score))
        delta = score-x.T@dual
        beta += delta
        if max(abs(delta))<1.e-9:
            break
    p = 1/(1+np.exp(np.clip(-(intercept+x@beta),-40,40)))
    check(np.max(abs(x.T@(y-p)-beta))<2e-8,'ridge optimality')
    dense = np.zeros(84)
    dense[selected] = beta
    return dense,it


def verify_fallback(coeff,ids):
    """Orthogonal two-column gains, permitting numerical ties at the maximum."""
    previous = []
    check(len(ids)==6,'six fallback slots')
    for k in range(0,6,2):
        step = ids[k:k+2]
        i,j = v.choices(tuple(sorted(previous)),True)
        chosen = (i==step[0])&(j==step[1])
        check(chosen.sum()==1,'fallback legality')
        q = np.linalg.qr(v.X[:,previous],mode='reduced')[0]
        a = v.X-q@(q.T@v.X)
        g = a.T@a
        z = a.T@(v.X@coeff)
        diagonal = g.diagonal()
        scale = g[i,j]/diagonal[i]
        gain = z[i]**2/diagonal[i]+(z[j]-scale*z[i])**2/(diagonal[j]-scale*g[i,j])
        near(gain[chosen][0],gain.max(),'fallback maximum')
        previous.extend(step)


def fitting(rows,names,payload,alternative,slots,stats):
    """The public estimators never receive the true support fit as a proposal."""
    data = design(rows)
    keep = bool(np.all(data[-1]==1))
    full,steps = fit(data,list(range(84)))
    check(set(stats)==set(ARMS),'fit logs')
    default = stats['cold']['default']
    verify_fallback(full,default)
    wrong = [names[(j+1)%8] for j in range(8)]
    table = dict(transfer=(payload,names),delete=([],names),wrong=(payload,wrong),
                 restore=(json.loads(raw(payload)),names),cold=(None,names),posterior=(alternative,names))
    graphs = dict(start=[])
    def one(tag,wire,permutation):
        supplied = bind(wire,permutation)
        use = supplied or default
        estimate,iterations = fit(data,use)
        expected = dict(keep=keep,global_steps=steps,local_steps=iterations,default=default,
                        supplied=supplied,used=use,payload_bytes=0 if wire is None else len(raw(wire)))
        same({k:c for k,c in stats[tag].items() if k!='cpu'},expected,('fit log',tag))
        return [] if keep else v.integer(estimate)
    for tag,(wire,permutation) in table.items():
        graphs[tag] = one(tag,wire,permutation)
    check(stats['full']['global_steps']==steps,'full steps')
    graphs['full'] = [] if keep else v.integer(full)
    check(graphs['transfer']==graphs['restore'] and graphs['delete']==graphs['cold'],'identical rails')
    lock = sha(graphs)
    graphs['support'] = one('support',sorted(slots),names)
    return graphs,lock


class Questions(v.Questions):
    def __init__(self,alias):
        self.pairs = [*pilot.stream(alias,'primary',512,10),*pilot.stream(alias,'balanced',512,10,True)]
        self.words = [pilot.encode(*pair) for pair in self.pairs]
        check(len(set(map(tuple,self.words)))==1024,'fresh test pairs')
        self.design = pilot.features(self.pairs)
        self.cache = {}


def sign_projection(support,rows):
    """Privileged slots only. The only observations are the eight purchased rows."""
    check(len(set(support))==len(support)==6,'sign dimension')
    nominal,x,y = design(rows)
    keep = ((nominal[:,None]+x[:,support]@SIGNS.T>=0)==y[:,None]).all(0)
    check(keep.any(),'no consistent sign')
    labels = SIGNS[keep]
    weights = np.zeros(84,np.int64)
    weights[support] = 2*labels.sum(0)
    graph = dict(edges=weights.tolist(),base=2*len(labels),bias=len(labels))
    return ([] if np.all(y) else graph),labels


def uncertainty(support,rows,questions,graphs):
    """Post hoc exact sign posterior on a fixed support and a fixed list of queries."""
    graph,labels = sign_projection(support,rows)
    base,events = questions.design
    yes = (base[:,None]+events[:,support]@labels.T>=0).sum(1)
    disagreements = np.minimum(yes,len(labels)-yes)
    if len(labels)>1:
        # Any two different supported sign vectors have a constructive witness.
        term = support[int(np.flatnonzero(labels[0]!=labels[1])[0])]
        i,j,d = v.LINKS[term]
        u = [(1<<i)]+[0]*9
        u[d] += 1<<j
        w = [1<<i,0,1<<j]+[0]*7
        _,contrast = pilot.features([[u,w]])
        witness = (contrast[:,support]@labels[:2].T>=0)[0]
        check(witness[0]!=witness[1],'sign witness')
    error = {'bayes':disagreements}
    for k in ('transfer','cold','support','mean_signs'):
        bit = v.arithmetic(graph if k=='mean_signs' else graphs[k],questions.design)
        if k=='mean_signs':
            check(np.array_equal(bit,pilot.run(v.program(graph),questions.words)),
                  'mean sign deployment')
        error[k] = np.where(bit,len(labels)-yes,yes)
        check((error[k]>=disagreements).all(),'majority optimum')
    return dict(compatible=len(labels),errors={name:loss.reshape(2,512).sum(1).tolist()
                                        for name,loss in error.items()})


def replay(source,rival,record):
    group,kind,side = (record[k] for k in ('group','kind','condition'))
    check((group,kind)==(source['group'],source['kind'])==(rival['group'],rival['kind']),'lineage')
    donor = source['data']['16']
    other = rival['cap']['16']
    check(sha(rival)==source['rivals'] and sha(donor)==source['lock']==record['source'],'source lock')
    a,b = donor['graphs']['rolling'],other['graphs']['compressed']
    check(sha(v.program(a))==donor['exports']['rolling'],'donor graph')
    check(sha(v.program(b))==other['exports']['compressed']==record['competitor'],'competitor graph')
    payload,baseline = slots_of(a),slots_of(b)
    same(record['wire'],payload,'rolling slots')
    same(record['alternative'],baseline,'posterior slots')
    check(sha(payload)==record['seal'],'wire seal')
    alias,names,slots,law,rows = recipient(group,kind,side)
    same([record['names'],record['truth'],record['input']],[names,law,rows],'recipient')
    graphs,lock = fitting(rows,names,payload,baseline,slots,record['stats'])
    check(lock==record['lock'],'freeze')
    graphs['reference'] = law
    same(record['graphs'],graphs,'deployments')
    questions = Questions(alias)
    answers = np.array([pilot.answer(law,1,*pair) for pair in questions.pairs],np.uint8)
    check(record['test']==sha(list(zip(questions.words,answers.tolist()))),'goals')
    scores = {tag:questions.grade(g,1-rows[0][-1],answers) for tag,g in graphs.items()}
    same(record['score'],scores,'all grades')
    same(record['exports'],{tag:val['hash'] for tag,val in scores.items()},'export hash')
    check(scores['transfer']==scores['restore'] and scores['delete']==scores['cold'],'identical predictions')
    check(scores['reference']['iid']==scores['reference']['equal']==512,'reference')
    count = len(set(record['exports'].values()))
    bill = record['judge']
    check((bill['fits'],bill['programs'],bill['frames'])==(len(ALL),count,count*22528),'VM charge')
    support = bind(sorted(slots),names)
    check(set(support)=={v.LINKS.index(tuple(e[:3])) for e in law},'privileged mapping')
    return uncertainty(support,rows,questions,graphs)


def read(root,h):
    path = root/f'transfer-{h}.xz.b64'
    encoded = path.read_bytes()
    manifest = (root/'transfer.sha256').read_text().splitlines()
    check(len(manifest)==8 and manifest[h]==f'{sha(encoded)}  matchup/{path.name}','transfer checksum')
    data = v.lzma.decompress(v.base64.b64decode(encoded.strip(),validate=True))
    records = list(map(json.loads,data.splitlines()))
    check(data==b''.join(raw(z)+b'\n' for z in records),'canonical transfer')
    same([(z['group'],z['kind'],z['condition']) for z in records],
         list(product(range(100+4*h,104+4*h),KINDS,SIDES)),'recipient coverage')
    return records


def evidence(root):
    records,challenge = [],[]
    for h in range(8):
        key = lambda q:(q['group'],q['kind'])
        sources,rivals = [{key(x):x for x in v.read(root,label,h)} for label in ('held','rivals')]
        for record in read(root,h):
            try:
                extra = replay(sources[key(record)],rivals[key(record)],record)
            except Exception as e:
                raise ValueError((key(record),record['condition'],str(e))) from e
            records.append(record)
            challenge.append(extra)
        print('Replayed history',h,file=sys.stderr)
    return records,challenge


def fixture():
    """Paired examples distinguish structural transmission and signed assignment."""
    a = [1,-1,1,-1,1,-1]+[0]*78
    g = v.integer(a)
    slots = slots_of(g)
    check(slots_of(v.integer([-2*t for t in a]))==slots,'donor sign or scale leak')
    try:
        bind([slots[0],slots[0]],list(range(8)))
    except ValueError:
        pass
    else:
        raise ValueError('duplicate received role')
    zero = [0]*5
    rows = [[zero,zero,0] for _ in range(8)]
    q = type('Fixture',(),{})()
    fixture = [[3]+[0]*9,[1,0,2]+[0]*7]
    q.design = pilot.features([fixture]*1024)
    q.words = [pilot.encode(*fixture)]*1024
    result = uncertainty(list(range(6)),rows,q,dict(transfer=[],cold=[],support=[]))
    check(result['compatible']==64 and result['errors']['bayes']==[16384,16384],
          'balanced ambiguity')
    # Compare every same-time pair to its isolated counterpart. This fixes
    # all six signs without observing an intermediate score.
    laws = [[*v.LINKS[i],a[i]] for i in range(6)]
    for i in range(6):
        left = [1+(1<<(i+1)),0,0,0,0]
        right = [1,0,1<<(i+1),0,0]
        rows[i+1] = [left,right,pilot.answer(laws,1,left,right)]
    resolved = uncertainty(list(range(6)),rows,q,dict(transfer=[],cold=[],support=g))
    check(resolved['compatible']==1 and resolved['errors']['bayes']==[0,0] and
          resolved['errors']['mean_signs']==[0,0],'isolated support')
    return True


def summarize(records,extra,claim):
    cost,peak = Counter(),0
    for r in records:
        peak = max(peak,r['peak'])
        cost.update(cpu=r['cpu'],wall=r['wall'],comparisons=len(r['input']),
                    grade_cpu=r['judge']['all_cpu'],frames=r['judge']['frames'],
                    transfer_bytes=len(raw(r['wire'])))
        for k,log in r['stats'].items():
            cost[k+'_cpu'] += log['cpu']
            cost[k+'_steps'] += log['global_steps']+log.get('local_steps',0)
    same(dict(cost),claim['totals'],'resource sums')
    same(dict(peak=peak),claim['peak'],'recorded peak')
    panels,contrasts,analysis = {},{},{}
    for kind,side in product(KINDS,SIDES):
        key = kind+'/'+side
        units = [(r,c) for r,c in zip(records,extra,strict=True)
                 if (r['kind'],r['condition'])==(kind,side)]
        check(len(units)==32,'panel size')
        score = {tag:{axis:sum(r['score'][tag][axis] for r,c in units)
                      for axis in ('iid','equal')} for tag in ALL}
        overlap = {tag:[len(set(r['stats'][tag]['used'])&set(r['stats']['support']['used']))
                        for r,c in units] for tag in ('transfer','wrong','cold','posterior')}
        keep = sum(r['stats']['cold']['keep'] for r,c in units)
        panels[key] = dict(arms=score,keep=keep,overlap=overlap)
        for tag in ('start','delete','wrong','posterior','support','full'):
            delta = [r['score']['transfer']['iid']-r['score'][tag]['iid'] for r,c in units]
            contrasts[key+'/transfer-'+tag] = [sum(delta[i:i+4]) for i in range(0,32,4)]
        if side=='misleading':
            contrasts[key+'/harm'] = [-x for x in contrasts[key+'/transfer-delete']]
        def conditional(label,j):
            rate = sum(Fraction(c['errors'][label][j],c['compatible']) for r,c in units)/(32*512)
            return round(float(1-rate),8)
        analysis[key] = dict(keep=keep,
               observed_iid={tag:score[tag]['iid'] for tag in ('transfer','delete','wrong',
                             'posterior','full','support','start')},
               conditional_accuracy={tag:[conditional(tag,k) for k in (0,1)]
                                     for tag in ('bayes','mean_signs','support','transfer','cold')},
               ambiguous=sum(c['compatible']>1 for r,c in units),
               sign_histogram=dict(sorted(Counter(c['compatible'] for r,c in units).items())),
               exact_site_matches={tag:sum(counts) for tag,counts in overlap.items()})
    same(panels,claim['table'],'published transfer grades and overlap')
    paired = {k:v.interval(x,len(contrasts)) for k,x in contrasts.items()}
    same(paired,claim['paired'],'published history intervals')
    donors = [r for r in records if r['condition']=='aligned']
    return dict(donors=len(donors),recipients=len(records),history_count=8,
           payloads={name:dict(empty=sum(not r[name] for r in donors),
                               short=sum(len(r[name])<6 for r in donors))
                     for name in ('wire','alternative')},
           decisions=cost['comparisons'],deployments=len(ALL)*len(records),
           programs=sum(r['judge']['programs'] for r in records),frames=cost['frames'],
           mapping_count=len(set(tuple(r['names']) for r in records)),
           diagnostic_frames=22528*len(records),
           paired_contrasts=len(paired),ambiguous=sum(c['compatible']>1 for c in extra),
           denominator=16384,panels=analysis,receipt=sha(claim),challenge=fixture())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path,nargs='?',default=Path('matchup'))
    parser.add_argument('--test',action='store_true')
    args = parser.parse_args()
    if args.test:
        check(fixture(),'fixture')
        print('Fixture passed')
        return
    rows,extra = evidence(args.root)
    result = summarize(rows,extra,json.loads((args.root/'transfer.json').read_bytes()))
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
