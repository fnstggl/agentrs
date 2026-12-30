"""Internal independent check of D09 development rows, no simulator or learner imports."""
import json
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import numpy as np

if __package__:
    from . import reader as r
else:
    import reader as r

GROUPS = range(20,28)
TAPES = Random(27541).sample(range(100000,200000),16)
SPEC = np.array(r.LIB)
ALL = np.arange(len(r.LIB))
SMALL = dict(start=ALL[:6],library=ALL[(SPEC[:,4]<0)|((SPEC[:,4]==0)&(SPEC[:,5]==0))],
             practice=ALL[[(p<0 or (d==0 and (p,t) not in {(0,0),(1,1)}))
                           for a,b,c,d,p,t,h in r.LIB]], reorder=ALL[::-1])
PROBE = r.bitmap(np.random.default_rng(71).integers(0,64,(64,8)).tolist())


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):
    return sha256(encode(x)).hexdigest()


def fingerprint():
    files = ['interlock/'+k for k in ('child.py','study.py','train.py','training.jsonl',
                                      'host.py','CONTRACT.md','development.md')]
    files += ['lab/'+k+'.py' for k in ('induce_register','interlock','graph')]
    return sha({file:sha256(Path(file).read_bytes()).hexdigest() for file in files})


@lru_cache(None)
def assembly(spec,op=''):
    # Independent serialization. Evaluation below uses bit sets, not node execution.
    a,b,c,d,p,t,h = spec
    def contact(i):
        return ['gather',0,[x>>i&1 for x in range(64)]]
    code = [['input'],contact(d)]
    end = 1
    if p>=0:
        code.extend([['constant',0],['constant',1],contact(a),contact(b),contact(c)])
        if op:
            code.append(contact(a if op=='cut' else b))
        def logic(k,u,v):
            x,y,f,g = ((u,v,2,3),(u,3,v,2),(u,3,3,v),(v,3,2,u))[k]
            code.extend([['compare',x,y],['select',len(code),f,g]])
            return len(code)-1
        term = logic(p,4,7 if op else 5)
        q = len(code)
        code.append(['read',0])
        on,off = (term,q) if not t else (2,logic(2*t-2,q,term))
        code.extend([['compare',6,3],['select',len(code),on,off],['write',0,len(code)+1]])
        end = logic([0,2,3][h],1,q)
    r.check(len(code)<=32,'VM budget')
    return encode(dict(initial=[0] if p>=0 else [],nodes=code,out=end)),len(code)


def grades(trees,data,wires,kind,group,transfer=False):
    questions = r.judge(group,transfer)
    held = r.bitmap(questions)
    paid = r.bitmap([x for x,_ in data])
    labels = sum(y<<j for j,(_,y) in enumerate(data))
    expected = r.truth_bits(wires,kind,questions,transfer)
    scores,outputs = {},{}
    for name,tree in trees.items():
        op = name if name in ('sham','cut') else ''
        blob,steps = assembly(tuple(tree),op)
        model = list(tree)
        if op=='cut':
            model[1]=model[0]
        fit = r.head(r.eval_bits(model,paid),labels,len(data))
        bits = r.predict(r.eval_bits(model,held),fit,128)
        scores[name] = 128-(expected^bits).bit_count()
        outputs[name] = [sha256(blob).hexdigest(),fit,bits,steps*(8*len(data)+12*128)]
    return dict(score=scores,outputs=outputs)


def response(frames,ids):
    return np.fromiter((r.eval_bits(r.LIB[i],frames) for i in ids),np.uint64,len(ids))


def fit(bits,labels,n):
    # Evaluate all four possible heads in parallel. Preference for zero on ties.
    count = np.bitwise_count(bits).astype(np.int32)
    hits = np.bitwise_count(bits&labels).astype(np.int32)
    one = (2*hits>count).astype(np.uint64)
    zero = (2*(labels.bit_count()-hits)>n-count).astype(np.uint64)
    guess = one*bits | zero*((2**n-1)^bits)
    return np.bitwise_count(guess^labels),zero,one,np.bitwise_count(guess)


def statistics(ids,bits,labels,n):
    loss,zero,one,positives = fit(bits,labels,n)
    a,b,c,d,p,t,h = SPEC[ids].T
    base = np.column_stack([np.ones(len(ids)),p<0,*[p==x for x in range(4)],
             *[t==x for x in range(3)],*[h==x for x in range(3)],
             np.bitwise_count(bits)/n,zero,one,loss/n,positives/n])
    return base


def rank(ids,bits,labels,n,params,bank=()):
    return statistics(ids,bits,labels,n)@params + np.isin(ids,bank)*.01


def questions(votes,scores):
    center = votes.mean(0)
    diff = np.minimum(center,1-center)
    weights = np.exp(np.maximum(-8,scores-scores.max())*5)
    belief = (weights@votes)/weights.sum()
    paired = (votes[:,::2]^votes[:,1::2]).mean(0).repeat(2)
    return center,diff,np.column_stack([np.ones(len(diff)),diff,np.minimum(belief,1-belief),
                     paired,diff*paired,abs(belief-votes[scores.argmax()]),diff**2])


def live(row,prior,mode='learned'):
    tape,g,k,side = [row[key] for key in ('tape','group','kind','side')]
    wires = r.bind(g,side)
    rng = Random(918652+tape)
    initial = [[rng.choice((0,63)) for _ in range(7)]+[63*(i%2)] for i in range(8)]
    data = [(word,r.host(wires,k,word)) for word in initial]
    labels = r.truth_bits(wires,k,initial)
    bits = response(r.bitmap(initial),ALL)
    ids,bank,events,snaps,work = ALL,[],[],{},8*len(ALL)
    for n in range(8,33):
        # Both answers occur in commissioning. Only exact identity or reversal survive.
        valid = (bits==labels)|(bits==labels^(2**n-1))
        ids,bits = ids[valid],bits[valid]
        weights = rank(ids,bits,labels,n,prior['rank'],bank)
        bank = ids[np.argsort(-weights,kind='stable')[:8]].tolist()
        tree = r.LIB[bank[0]]
        if n in (8,9,10,12,16,24,32):
            snaps[n] = dict(program=list(tree),bank=bank,remaining=len(ids),work=work,
                vm=sha(assembly(tree)[0].decode()),state=sha([data,bank,ids.tolist(),weights.tolist()]))
            if mode=='learned':
                r.check(snaps[n]==row['states'][str(n)],f'state {n}')
        if n==32:
            break
        options = r.menu(tape,n-8)
        options_bits = response(r.bitmap(options),ids)
        masks = options_bits ^ ((bits!=labels).astype(np.uint64)*(2**32-1))
        votes = ((masks[:,None]>>np.arange(32,dtype=np.uint64))&1).astype(np.uint8)
        prob,diff,terms = questions(votes,weights)
        logits = terms@prior['buyer']
        j = dict(learned=int(logits.argmax()),blind=0,information=int(diff.argmax()))[mode]
        word = options[j]
        work += votes.size
        r.check(work<=10_000_000 and len(ids)*(n+64)<=64_000_000,'limits')
        event = dict(n=n,choice=j,word=word,logits=logits.tolist(),offers=sha(options),
             program=tree,proposals=SPEC[bank].tolist(),pred=float(prob[j]),
             anticipated=votes[weights.argmax(),j//2*2:j//2*2+2].tolist(),bank_hash=sha(bank),
             candidates=len(ids),charge=10,work=work)
        events.append(event)
        if mode=='learned':
            r.check(sha(event)==row['commitments'][n-8],f'commitment {n}')
        answer = r.host(wires,k,word)
        data.append((word,answer))
        bits |= ((options_bits>>j)&1)<<n
        labels |= answer<<n
    if mode=='learned':
        r.check(row['live']==row['identity']==sha([data,snaps,events]),'replay')
        r.check(row['replies']==[y for x,y in data] and row['charge']==320,'paid')
        r.check(set(row['states'])==set(map(str,snaps)) and len(row['commitments'])==24,'length')
        for field,name in [('choices','choice'),('predicted_pairs','anticipated'),('forecasts','pred')]:
            r.check(row[field]==[ev[name] for ev in events],field)
    else:
        tree = snaps[16]['program']
        scores = [grades({'x':tree},data[:n],wires,k,g)['score']['x'] for n in (16,32)]
        r.check(row['own'][mode]==dict(tree=tree,score=scores,work=work,charge=320,
                 tape=[[e['choice'],y] for e,(x,y) in zip(events,data[8:])]),mode)
    return data


def fresh(bits,y,n,prior,mode):
    ids = SMALL.get(mode,ALL)
    loss = fit(bits[ids],y,n)[0]
    pool = ids[loss==loss.min()]
    data = bits[pool]
    units = len(ids)*n
    if mode=='random':
        i = np.random.default_rng(911).integers(len(pool))
    elif mode in ('enumerate','library','start'):
        i = 0
    elif mode in ('conventional','best'):
        length,frames = (64,PROBE) if mode=='conventional' else (128,r.design())
        units += length*len(pool)
        predictions = [r.eval_bits(r.LIB[u],frames)^((2**length-1) if v!=y else 0)
                       for u,v in zip(pool,data)]
        matrix = np.array([[v>>j&1 for j in range(length)] for v in predictions])
        risk = ((matrix-matrix.mean(0))**2).sum(1)
        i = min(range(len(pool)),key=lambda j:(mode=='best' and r.LIB[pool[j]][3]!=0,risk[j]))
    else:
        z = rank(pool,data,y,n,prior['rank'])
        # Every exact survivor's first 8 examples fix its head. Leaving out
        # the last quarter necessarily gives zero loss for every eligible fit.
        if mode=='restart':
            r.check(not loss.min() and 3*n//4>=8 and 0<y%256<255,'restart premise')
        i = z.argmax()
    return list(r.LIB[pool[i]]),units


def controls(row,prior,data):
    raw = response(r.bitmap([x for x,_ in data]),ALL)
    labels = sum(y<<j for j,(_,y) in enumerate(data))
    states = row['states']
    trees,work = {},{}
    for name,n in (('live','16'),('identity','16'),('revision','32')):
        trees[name],work[name] = states[n]['program'],states['32']['work']
    trees['disabled'],work['disabled'] = list(r.LIB[0]),16
    for name,params in [('untrained',[0]*17),('scrambled',prior['shuffle']),
                        ('old',prior['rank']),('neutral',prior['rank'])]:
        bank,charge = [],8*len(ALL)
        for n in range(8,33 if name=='old' else 17):
            if n<=16:
                v,y = raw%(1<<n),labels%(1<<n)
            else:
                v = raw%65536 + (raw%(1<<(n-16)))*65536
                y = labels%65536 + (labels%(1<<(n-16)))*65536
            if bank:
                charge += len(ids)
            ids = ALL[(v==y)|(v==(y^((1<<n)-1)))]
            z = rank(ids,v[ids],y,n,params,bank)
            bank = ids[np.argsort(-z,kind='stable')[:8]].tolist()
        trees[name],work[name] = list(r.LIB[bank[0]]),charge
    for name in 'start library pooled restart reorder enumerate random conventional practice best'.split():
        trees[name],work[name] = fresh(raw%65536,labels%65536,16,prior,name)
    for name,mode in [('best32','best'),('rebuild','pooled'),('centroid32','conventional')]:
        trees[name],work[name] = fresh(raw,labels,32,prior,mode)
    for key in trees:
        r.check(trees[key]==row['trees'][key],f'tree {key}')
    r.check(row['trees']==trees and row['work']==work and max(work.values())<=10_000_000,'work')
    r.check(trees['pooled']==trees['restart'],'restart degeneracy')
    g,k,s = [row[name] for name in ('group','kind','side')]
    late = {'revision','old','neutral','rebuild','centroid32','best32'}
    for n in (16,32):
        models = {a:t for a,t in trees.items() if n==32 or a not in late}
        models.update({a:trees['live'] for a in ('cut','sham','restore')})
        out = grades(models,data[:n],r.bind(g,s),k,g)
        r.check(row['caps'][str(n)]==out,f'grade {n}')


def donation(row,other):
    g,k,s = [row[name] for name in ('group','kind','side')]
    wires = r.bind(g,s,True)
    words = r.menu(row['tape'],50)[::4]
    paid = [(w,r.host(wires,k,w,True)) for w in words]
    y = r.truth_bits(wires,k,words,True)
    bits = response(r.bitmap(words),ALL)
    loss = fit(bits,y,8)[0]
    p,t,h = token = row['trees']['live'][4:]
    tokens = dict(intact=token,restore=token,wrong=[p,(t+1)%3,h] if p>=0 else token,
                  misleading=other['trees']['live'][4:],deleted=[-1,-1,-1],empty=None)
    models,work = {},{}
    for key,value in tokens.items():
        ids = ALL if value is None else ALL[np.all(SPEC[:,4:]==value,axis=1)]
        work[key] = 8*len(ids)
        models[key] = list(r.LIB[ids[loss[ids].argmin()]])
    out = grades(models,paid,wires,k,g,True)
    r.check(row['transfer']==dict(**out,tokens=tokens,trees=models,work=work,cost=80,
            labels=[a for _,a in paid]),'donation')


def train(g,prior):
    # All 48 branch studies are public. Recover exact targets, permitted join
    # split, query utilities, ridge coefficients and candidate-word charges.
    rng = Random(217002+g)
    costs = dict(episodes=48,training_words=0,proposed_words=0,paired_replies=0)
    design,returns,probes,utility = [],[],[],[]
    for j in range(48):
        target = r.LIB[rng.choice(SMALL['practice'][6:])]
        r.check(target[4:6] not in ((0,0),(1,1)),'practice exclusion')
        seen = [[rng.choice((0,63)) for _ in range(7)]+[63*(i%2)] for i in range(8)]
        seen += r.menu(10000+g,j)[:2*(j%4)]
        n = len(seen)
        frames = r.bitmap(seen)
        y = r.eval_bits(target,frames)
        bits = response(frames,ALL)
        loss,left,right,_ = fit(bits,y,n)
        ids = ALL[loss==0]
        costs['training_words'] += n+56
        costs['proposed_words'] += n*len(ALL)+len(ids)*56
        features = statistics(ids,bits[ids],y,n)
        design.append(features-features.mean(0))
        def forecast(words):
            packed = r.bitmap(words)
            raw = response(packed,ids)
            mask = left[ids]*(raw^(2**len(words)-1)) | right[ids]*raw
            shifts = np.arange(len(words),dtype=np.uint64)
            return ((mask[:,None]>>shifts)&1).astype(np.uint8),((r.eval_bits(target,packed)>>shifts)&1)
        votes,answers = forecast(r.menu(10000+g,j)[8:])
        test,labels = forecast(r.menu(30510+g,j))
        quality = (test==labels).mean(1)
        returns.append(quality-quality.mean())
        probes.append(questions(votes,np.zeros(len(ids)))[2])
        utility.append(quality[(votes==answers).argmax(0)]-quality[0]-.002)
        costs['paired_replies'] += int((answers[::2]!=answers[1::2]).sum())
    r.check(prior['history']==g and all(prior['cost'][k]==v for k,v in costs.items()),'training bill')
    for name,items,values in [('rank',design,returns),('shuffle',design,returns),('buyer',probes,utility)]:
        x,y = np.vstack(items),np.concatenate(values)
        if name=='shuffle':
            y = np.random.default_rng(293+g).permutation(y)
        r.check(np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y).tolist()==prior[name],f'training {name}')


def member(rows,priors):
    keys = list(product(GROUPS,range(2),r.CLASSES))
    r.check([(row['group'],row['side'],row['kind']) for row in rows]==keys,'membership')
    r.check(list(priors)==list(GROUPS),'practice membership')
    signature = fingerprint()
    for row,(g,s,k) in zip(rows,keys):
        r.check(row['signature']==signature and row['prior']==sha(priors[g]),'manifest')
        r.check(row['tape']==TAPES[(g-20)*2+s],'tape')
        r.check(set(row['own'])=={'information','blind'} and set(row['caps'])=={'16','32'},'controls')


def totals(rows):
    result = dict(cases=len(rows))
    for cap in ('16','32'):
        scores = [q['caps'][cap]['score'] for q in rows]
        result[cap] = {name:sum(x[name] for x in scores) for name in scores[0]}
        out = [q['caps'][cap]['outputs'] for q in rows]
        result['same_pooled'+cap] = sum(x['live']==x['pooled'] for x in out)
        result['same_cut_predictions'+cap] = sum(x['live'][2]==x['cut'][2] for x in out)
    result['same_rebuild'] = sum(q['trees']['revision']==q['trees']['rebuild'] for q in rows)
    result['transfer'] = {name:sum(q['transfer']['score'][name] for q in rows)
                          for name in rows[0]['transfer']['score']}
    for name in ('blind','information'):
        result[name] = [sum(q['own'][name]['score'][j] for q in rows) for j in range(2)]
    result['starts_without_register'] = sum(q['trees']['live'][4]<0 for q in rows)
    result['late_unanimous'] = sum(x in (0,1) for q in rows for x in q['forecasts'][8:])
    result['correct_donation'] = sum(tuple(q['trees']['live'][4:])==
                  dict(latch=(0,0,0),reset=(1,1,0),keep=(-1,)*3,relabel=(-1,)*3)[q['kind']] for q in rows)
    return result


def verify(rows,priors):
    member(rows,priors)
    for g in GROUPS:
        train(g,priors[g])
    for j,row in enumerate(rows):
        prior = priors[row['group']]
        paid = live(row,prior)
        for mode in ('information','blind'):
            live(row,prior,mode)
        controls(row,prior,paid)
        donation(row,rows[j+1 if j%4==0 else j-j%4])
    bill = dict(practice=sum(p['cost']['proposed_words'] for p in priors.values()),
        practice_words=sum(p['cost']['training_words'] for p in priors.values()),
        live=sum(q['work']['live'] for q in rows),
        own=sum(a['work'] for q in rows for a in q['own'].values()),
        rebind=sum(sum(q['transfer']['work'].values()) for q in rows),
        charge_per_buyer=sum(q['charge'] for q in rows),
        charge_recipients=sum(q['transfer']['cost'] for q in rows))
    return dict(by_kind={k:totals([q for q in rows if q['kind']==k]) for k in r.CLASSES},
                bill=bill,signature=fingerprint())


if __name__=='__main__':
    raw = Path('interlock/rows.jsonl').read_bytes()
    p = list(map(json.loads,Path('interlock/training.jsonl').read_bytes().splitlines()))
    r.check([x['history'] for x in p]==list(GROUPS),'practice order')
    result = verify(list(map(json.loads,raw.splitlines())),{x['history']:x for x in p})
    result['input_sha'] = sha256(raw).hexdigest()
    print(json.dumps(result,sort_keys=True))
