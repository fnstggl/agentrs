"""Read the exposed and constant-tape coating diagnostics separately."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import base64
import json
import lzma
import math
import sys

if __package__:
    from . import check_meter as w
else:
    import check_meter as w

check=w.check
POLICIES=('uniform','pair','active')
ARMS=('base','skip','library','single','random','anneal','pooled')
STAGES=((16,16),(16,32),(32,32))


def read(folder):
    m=json.loads((folder/'manifest.json').read_bytes())
    compressed=[]
    for i,d in enumerate(m['pieces']):
        data=(folder/f'{i}.xz.b64').read_bytes()
        check(w.sha(data)==d,'piece hash')
        compressed.append(base64.b64decode(data))
    plain=lzma.decompress(b''.join(compressed))
    all_rows=json.loads(plain)
    check(w.sha(plain)==m['sha'] and len(plain)==m['size'] and w.canonical(all_rows)==plain,'archive')
    expected={f'{i:03}.{t}' for i,t in product(range(120),('infer','assess'))}
    check(m['files']==240 and set(all_rows)==expected,'coverage')
    return m['sha'],all_rows


def legal(model):
    k,t=model
    check(k in ('Keep','Offset','Single','Double'),'candidate law')
    if k in w.KINDS[3:]:
        check(type(t) is list and t==sorted(set(t)) and len(t)==17,'selected shape')
        w.pieces(tuple(t))
    else:
        check(t==[],'extra stamp')
    return k,t or range(17)


def measures(model,x):
    k,t=legal(model)
    return [w.trace(k,t,q)[-1] for q in x]


def options(x,y):
    # For fixed scale, invert the rounding interval exactly with a ceiling.
    check(all(type(u) is int and u*y[0]>0 for u in y),'orientation')
    configs={}
    cheap={k:measures([k,[]],x) for k in ('Keep','Offset')}
    for a in range(9,24):
        b=abs(y[0])-w.value(17,a,0,1)
        if not 1<=b<=12:
            continue
        m=[-((4-8*(abs(u)-b))//a) for u in y]
        if any(not 17<=v<=102 or w.value(v,a,b,1)!=abs(u) for u,v in zip(y,m,strict=True)):
            continue
        for k,r in cheap.items():
            if r==m:
                configs[k,a,b]=m
        for j,k in enumerate(w.KINDS[3:],1):
            if m[:3]!=([17]*3 if j==1 else [17,34,34]):
                continue
            def allowed(v,line):
                eligible=len(set(line))
                if j==2:
                    eligible+=sum(line.count(p)>=2 for p in set(line))
                return 17*min(j,len(line))<=v<=min(64*j,17*eligible)
            if all(allowed(v,t) for v,t in zip(m,x,strict=True)):
                configs[k,a,b]=m
    check(configs,'no public model profile')
    return configs


def sq(m,t):
    return sum((p-q)**2 for p,q in zip(m,t,strict=True))


def entry(z,choices,x):
    cost,tag,model,a,b=z
    k,tile=legal(model)
    key=k,a,b
    check(key in choices and type(cost) is int and cost>=0,'candidate profile')
    check(tag in (('cheap',) if k in ('Keep','Offset') else ('fixed','swap','draw')),'candidate method')
    if tag=='fixed':
        check(tile==list(range(17)),'wrong fixed mask')
    observed=measures(model,x)
    check(sq(observed,choices[key])==cost,'recorded loss')
    return observed


def stage(log,x,y,total,plans=None):
    buy=plans is None
    options_ = options(x,y)
    check(log['profiles']==[list(t) for t in options_],'calibration profiles')
    cheap=[]
    native=[]
    slots=0
    for k,a,b in options_:
        if k in ('Keep','Offset'):
            cheap.append([0,'cheap',[k,[]],a,b])
            slots+=1
        else:
            native.append([k,a,b,'swap',4096 if buy else 131072])
            if not buy:
                native.append([k,a,b,'draw',128])
            slots+=8 if buy else 193
    check([v[:-1] for v in log['logs']]==native,'billed search')
    for _,_,_,method,spent,accepted in log['logs']:
        restarts=128 if method=='draw' else (8 if buy else 64)
        check(type(accepted) is int and 0<=accepted<=spent-restarts,'move counts')
        total['acquisition_evaluations' if buy else 'fit_evaluations']+=spent
    check(type(log['commit']) is str and len(log['commit'])==64,'candidate commitment')
    if not native:
        check(w.sha(cheap)==log['commit'],'control commitment')
    low,matched=log['min'],log['matched']
    check((low==0)==(matched>0) and len(cheap)<=matched<=slots,'matched range')
    if buy:
        z=log['short']
        check(1<=len(z)<=min(12,slots),'shortlist size')
        check(z[0][0]==low and sum(v[0]==0 for v in z)==min(matched,12),'shortlist optimum')
        check(z==sorted(z,key=lambda v:(v[0],v[1]!='cheap')),'shortlist order')
        check(z[:len(cheap)]==cheap,'cheap priority')
        for i,v in enumerate(z):
            check(v[1] in ('cheap','swap') and (i<2 or v[0]<=low+8),'shortlist cutoff')
            entry(v,options_,x)
        total['shortlisted']+=len(z)
        return
    winner=log['winner']
    entry(winner,options_,x)
    total['verified_winner_losses']+=1
    check(set(plans)==set(ARMS) and winner[0]==low and plans['pooled']==winner[2],'selected')
    check(plans['base']==['Keep',[]] and plans['skip']==['Offset',[]],'installed controls')
    if cheap:
        check(winner==cheap[0],'control priority')
    if not native:
        check(all(plans[tag]==winner[2] for tag in ARMS[2:]),'fallback')
        return
    # The fixed subset is completely specified. Compute all its costs against all profiles.
    fixed=[]
    for (k,a,b),t in options_.items():
        if k in w.KINDS[3:]:
            model=[k,list(range(17))]
            fixed.append([sq(measures(model,x),t),'fixed',model,a,b])
    best=min(fixed,key=lambda v:v[0])
    check(plans['library']==best[2] and best[0]>=low,'fixed rival')
    if winner[1]=='fixed':
        check(winner==best,'fixed optimum')
    for tag in ('random','single','anneal'):
        model=plans[tag]
        costs=[sq(measures(model,x),t) for (k,a,b),t in options_.items() if k==model[0]]
        check(costs and min(costs)>=low,'selected rival contradiction')
        if tag=='single':
            first=costs[0]
        if tag=='random':
            best_draw=min(costs)
    check(best_draw<=first,'draw comparator')
    if winner[1] in ('draw','swap'):
        check(plans[{'draw':'random','swap':'anneal'}[winner[1]]]==winner[2],'winning method')


def selection(pred):
    # The sum over unordered pairs equals n times sum of squares minus squared sum.
    spread=[]
    for values in zip(*pred,strict=True):
        spread.append(sum((v-u)**2 for j,v in enumerate(values) for u in values[:j]))
    return sorted(range(len(spread)),key=lambda i:(-spread[i],i))[:4],max(spread)==0


def acquire(row,tape,total):
    x,y=row['x'],row['y']
    policy=row['policy']
    check(len(x)==len(y)==32 and x[:3]==[[0],[0,0],[0,0,0]],'length and anchors')
    check(w.bill(x)==row['bill'],'price')
    rng=Random(183000+tape)
    def line():
        return [0]+[rng.randrange(64) for _ in range(2+rng.randrange(4))]
    if policy=='pair':
        directions=sorted({min(j,w.negate(j)) for j in range(1,64)})
        check(len(directions)==33,'direction orbits')
        length=1 if y[0]==y[1] else 2
        check(x[3:]==[[0]+[v]*length for v in directions[:29]],'pair order')
    else:
        n=8 if policy=='active' else 32
        check(x[3:n]==[line() for _ in range(3,n)],'uniform purchases')
    check(len(row['buy'])==(6 if policy=='active' else 0),'batch count')
    for j,log in enumerate(row['buy']):
        n=8+j*4
        stage(log,x[:n],y[:n],total)
        menu=[line() for _ in range(128)]
        check(w.sha(menu)==log['menu'],'offer tape')
        sign=1 if y[0]>0 else -1
        pred=[[w.value(m,a,b,sign) for m in measures(model,menu)] for _,_,model,a,b in log['short']]
        check(w.sha(pred)==log['forecast'],'forecast')
        pick,flat=selection(pred)
        check(pick==log['selection'] and x[n:n+4]==[menu[i] for i in pick],'active ranking')
        check(log['values']==[[v[i] for i in pick] for v in pred],'selected values')
        total.update(menus=1,flat_menus=int(flat),forecast_values=128*len(pred))
    check(set(row['plans'])==set(row['checks'])=={'16','32'},'caps')
    for cap in (16,32):
        stage(row['checks'][str(cap)],x[:cap],y[:cap],total,row['plans'][str(cap)])


def verify_fit(saved,m,y,goals,n):
    params=w.fit(m[:n],y[:n])
    rank=1+int(len(set(m[:n]))>1)
    check(saved['rank']==rank,'rank')
    check(all(math.isclose(float(v),p,abs_tol=1e-9,rel_tol=1e-12)
              for v,p in zip(params,saved['w'],strict=True)),'fit parameters')
    pred=w.predict(m,params,1 if y[0]>0 else -1)
    fresh=pred[32:]
    check(saved['pred']==w.sha(fresh),'goal predictions')
    check(saved['bill']==w.score(y[:n],pred[:n]),'paid accuracy')
    check(saved['q']==w.score(goals,fresh),'goal accuracy')
    return rank


def assess(row,scores,total,totals,ranks):
    g,k,p=row['key'],row['kind'],row['policy']
    tile,a,b,s=w.stamp(g,k)
    x,y=row['x'],row['y']
    q=w.goals(g)
    strings=x+q
    truth=[w.value(w.trace(k,tile,line)[-1],a,b,s) for line in strings]
    check(truth[:32]==y and scores['target']==w.sha(truth[32:]),'reconstructed outcome')
    check(set(scores['scores'])=={'16','32'},'locks')
    cache={}
    for lock in ('16','32'):
        models=dict(row['plans'][lock],oracle=[k,tile])
        records=scores['scores'][lock]
        check(set(records)==set(models),'arm coverage')
        for tag,model in models.items():
            if tag!='oracle':
                legal(model)
            raw=w.assemble(*model)
            stored=records[tag]
            check(w.sha(raw)==stored['sha'] and len(raw)==stored['bytes'],'D01 identity')
            total['exports']+=1
            if raw not in cache:
                feature=[]
                for word in strings:
                    predicted=w.execute(raw,word)
                    check(predicted==w.trace(model[0],model[1] or range(17),word),'D01 prefix')
                    feature.append(predicted[-1])
                    total['graph_prefix_counts']+=len(predicted)
                cache[raw]=feature
            z=cache[raw]
            caps=('16','32') if lock=='16' else ('32',)
            check(set(stored['fit'])==set(caps),'fit coverage')
            for key in caps:
                fit=stored['fit'][key]
                rank=verify_fit(fit,z,y,truth[32:],int(key))
                total['heads']+=1
                stage=lock+'-'+key
                if rank==1:
                    ranks[p,k,tag]+=1
                if tag in ('oracle','pooled'):
                    totals[p,k,tag,stage].append(fit['q'][0])
            if tag=='pooled' and k in w.KINDS[3:]:
                total['changed_locks']+=1
                total['zero_loss_locks']+=int(row['checks'][lock]['min']==0)
                correct=model[0]==k and w.pieces(tuple(model[1]))[0] in w.pieces(tile)
                total['translated_locks']+=int(correct)
    total['distinct_exports_within_case']+=len(cache)


def run(path,isolated):
    from collections import defaultdict
    sha,records=read(path)
    base=71600 if isolated else 71500
    total=Counter()
    totals=defaultdict(list)
    prices={p:Counter() for p in POLICIES}
    ranks=Counter()
    index=product(range(base,base+8),POLICIES,w.KINDS)
    for i,(g,p,k) in enumerate(index):
        left,right=[records[f'{i:03}.{t}'] for t in ('infer','assess')]
        for part in (left,right):
            check(part['ix']==[g,k,p] and w.sha(part['record'])==part['sha'],'member')
            check(len(part['time'])==2 and all(math.isfinite(t) and t>=0 for t in part['time']) and
                  type(part['peak']) is int and part['peak']>0,'accounting fields')
        row=left['record']
        check((row['key'],row['kind'],row['policy'])==(g,k,p),'record identity')
        acquire(row,5791 if isolated else g,total)
        assess(row,right['record'],total,totals,ranks)
        prices[p].update(w.bill(row['x']))
        prices[p]['duplicates']+=32-len(set(map(tuple,row['x'])))
    grade=[]
    for (p,k,tag,stage),scores in sorted(totals.items()):
        check(len(scores)==8,'group size')
        grade.append([p,k,tag,stage,sum(scores),min(scores),sum(10*m<9*128 for m in scores)])
    return dict(input_archive=sha,isolated=isolated,keys=[base,base+7],verified=total,bill=prices,
                rank_one=[[*key,n] for key,n in sorted(ranks.items())],acceptable=grade)


if __name__=='__main__':
    isolated='--isolated' in sys.argv
    args=[q for q in sys.argv[1:] if q!='--isolated']
    folder=Path(args[0]) if args else Path('coating')/('isolated_coating' if isolated else 'paired')
    print(w.canonical(run(folder,isolated)).decode())
