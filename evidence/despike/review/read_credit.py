"""Review the post-screen pair holdouts and oracle availability separately."""
from collections import Counter,defaultdict
import gzip
import json
import resource
import time
import numpy as np
from despike.review.read_world import require,sha,eligible
if __package__:
    from . import read_binding as R
else:
    import read_binding as R

NAMES=('intact','wrong','misleading')


def selection(fit,test,v,ages):
    x,y=fit
    s=v['selected']
    R.W.validate(s)
    require(v['sha']==sha(R.D.lower(s).encode()))
    head,loss=R.W.fit(R.apply(s,R.roll(x)),np.ravel(y))
    q=R.W.display(R.apply(s,R.roll(test)),head).reshape(2,4)
    count=48*15//len(ages) if ages else 0
    if count:
        require(ages in s and 0<=v['choice']<count)
    else:
        require(v['choice']is None and v['options']==sha([]))
    require(v['ticks']==24*(32+294912+96+count))
    require(v['head']==head and v['forecasts']==q.tolist(),'forecast or head')
    return q


def held(t,arms,data):
    scores=Counter()
    require(len(data)==3)
    for j,row in zip((2,4,6),data,strict=True):
        train=[i for i in range(8)if i//2!=j//2]
        require(row['training']==train and row['held']==j)
        fit=([t['x'][i]for i in train],[t['y'][i]for i in train])
        test=t['x'][j:j+2]
        reports=row['out']
        require(set(reports)==set(NAMES)|{'absent'})
        common=reports['absent']
        for name,v in reports.items():
            ages=arms[name]['work']['ages']
            require(v['bank']==common['bank'])
            if not ages:
                require(v==common)
            q=selection(fit,test,v,ages)
            loss=int(np.count_nonzero(q!=t['y'][j:j+2]))
            require(v['loss']==loss)
            scores[name]+=loss
    return dict(scores)


def generator(log,arms):
    base=arms['absent']['work']
    require(log['count']==3072 and log['force']is True and log['chains']==48)
    require(log['ticks']==32*(32+2*48*3072+96))
    require(log['proposals']==sha(base['local']))
    for a in arms.values():
        w=a['work']
        require(w['ticks']==log['ticks']+32*w['count'])
        require(all(w[k]==v for k,v in log.items()if k not in ('count','force','ticks')))


def examiner(offers,tape,x,truth):
    """Fit the two possible directions using all eight recordings, score later."""
    paid=R.roll(tape['x'])
    y=np.ravel(tape['y'])
    heads=[R.W.fit(R.apply(s,paid),y)[0]for s in offers]
    return [int(np.count_nonzero(R.W.display(R.apply(s,x),a)==truth))
            for s,a in zip(offers,heads,strict=True)]


def run():
    stages=[]
    for f in ('reuse','credit'):
        data=json.loads(gzip.decompress((R.W.HERE/(f+'.json.gz')).read_bytes()))
        require([(r['g']-1000,r['k'])for r in data]==R.W.CASES)
        stages.append(data)
    bills=[]
    launches=[]
    stats=Counter()
    deltas=defaultdict(list)
    for r,c in zip(*stages,strict=True):
        g,k=c['g'],c['k']
        arms=r['arms']
        tape=r['tape']
        truth_model,flip=R.target(g,k)
        R.purchase(tape,g,k,truth_model,flip)
        require(c['sha']==tape['sha']and c['stream']==R.T.fixed(g,'cover')[1])
        generator(c['generator'],arms)
        validation=held(tape,arms,c['folds'])
        require(c['loss']==validation)
        stats['folds']+=3
        stats['forecasts']+=4*24
        stats['generators']+=1
        tests,truth=R.context(g,truth_model,flip)
        x=R.roll(np.vstack(tests)).astype('u1')
        default=arms['absent']['score']['hits']
        require(c['report'].keys()==set(NAMES))
        for key in NAMES:
            w=arms[key]['work']
            offers=R.alternatives(w['local'],w['ages'])
            require(sha(offers)==w['options'])
            hits=examiner(offers,tape,x,truth)
            stats['oracle_offers']+=len(hits)
            gain=validation['absent']-validation[key]
            item=dict(local=default,forced=default,maximum=default,diagnostic=default,
                      held_gain=gain,available=len(offers))
            if hits:
                idx=w['losses'].index(min(w['losses']))
                best=hits[idx]
                local=w['errors'][w['first']]-6*(w['first']==0)
                item.update(available_hits=hits,maximum=max(hits),forced=best,
                            diagnostic=best if gain>=2 else default,paid_gain=local-min(w['losses']))
                if key!='wrong':
                    forced=arms['always'if key=='intact'else'always-misleading']['score']
                    require(forced['hits']==best and forced['ok'])
                stats[key+' eligible']+=int(gain>=2)
            require(item==c['report'][key],'option score or diagnostic')
            deltas[k+'/'+key].append([gain,item['diagnostic']-default,
                                       item['forced']-default,item['maximum']-default])
            launches.append([g,k,key,c['sha'],sha(c['folds']),sha(item)])
        bills.append(c['charge'])
    return dict(stats=stats,work=R.total(*bills),paired=deltas,digest=sha(launches))


if __name__=='__main__':
    t=time.process_time()
    results=run()
    results['reader']=dict(cpu=time.process_time()-t,kib=resource.getrusage(0).ru_maxrss)
    print(json.dumps(results,sort_keys=True,separators=(',',':')))
