"""After selection only. Could any retained structure repair the observed gap?"""
from itertools import combinations
from collections import Counter
import sys
from .records import read,archive,require,measure,digest,canonical,eligible
from .review import hall
from .local import score

PAIRS = tuple(combinations(range(10),2))
ABC = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrs'


def decode(entry):
    mode,energy,miss,word = entry
    require(len(word)==24,'program length')
    slots = [ABC.index(c) for c in word]
    jobs = [PAIRS[i] if mode else (i,) for i in slots]
    return hall.model(('single','reserve','fill')[mode],jobs)


def labels(train,y):
    counts = Counter(zip(train,y,strict=True))
    return [int(counts[0,1]>counts[0,0]),int(counts[1,1]>=counts[1,0])]


def count(h,z):
    return sum(v!=w for v,w in zip(h,z,strict=True))


def analysis(t,f,g,reported,mode):
    if t['k'] not in ('Reserve','Fill'):
        return {}
    case = t['g'],t['k']
    true,flip = hall.world(*case)
    require(t['sha']==g.get('sha',t['sha'])==f['sha']==reported['sha'],'source')
    target = b''.join(map(bytes,g['y']))
    paid = b''.join(map(bytes,t['y']))
    pos = sum(target)
    out = {}
    for n,suffix in ((16,''),(32,'-cold')):
        w = f['log'][str(n)]
        arms = w['bank']
        models = [decode(a) for a in arms]
        rates = {}
        for kind in ('reserve','fill'):
            ix = [i for i,(k,j) in enumerate(models) if k==kind]
            if ix:
                values = score([models[i][1] for i in ix],kind,flip,g)
                rates.update({i:int(a[1]) for i,a in zip(ix,values,strict=True)})
        for i,model in enumerate(models):
            if model[0]=='single':
                rates[i] = count(hall.display(hall.evaluate(g['x'],model),flip),target)
        mask = [i for i,a in enumerate(arms) if a[1]==w['best']]
        consistent = [i for i,a in enumerate(arms) if a[2]==0]
        answers = [hall.evaluate(t['x'],m) for m in models]
        require(all(count(hall.display(a[:n*14],flip),paid[:n*14])==arm[2]
                    for a,arm in zip(answers,arms,strict=True)),'paid losses')
        exact = [i for i in consistent if hall.witness(models[i],true) is None]
        for cap in ([16,32] if n==16 else [32]):
            errors = []
            for i,row in enumerate(answers):
                head = labels(row[:cap*14],paid[:cap*14])
                loss = (pos if head[0]==0 else len(target)-pos) if head[0]==head[1] else (
                    rates[i] if head[0]==flip else len(target)-rates[i])
                errors.append(loss)
            item = reported['arms'][mode+suffix][str(cap)]
            main = w['main']
            require(errors[main]==round((1-item['q'])*len(target)) or not item['ok'],'head')
            j = min(range(len(errors)),key=errors.__getitem__)
            check_head = labels(answers[j][:cap*14],paid[:cap*14])
            require(errors[j]==count(bytes(check_head[q] for q in hall.evaluate(g['x'],models[j])),
                                     target),'held extreme')
            out[f'{n}/{cap}'] = dict(retained=len(models),minimum=len(mask),consistent=len(consistent),
                exact=exact,picked=main,alternative=w['alt'],best=j,errors=errors,eligible=item['ok'],
                tied=min(errors[i] for i in mask),minimum_error=errors[j],chosen=errors[main])
    return out


def unit(t,f,g,reported,mode):
    data,cost = measure(analysis,t,f,g,reported,mode)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=cost,table=data,banks=digest(canonical(f['log'])))


if __name__=='__main__':
    b = sys.argv[1]
    a,x = read('tapes-'+b),read('goals')
    for m in sys.argv[2:] or ('real','flat'):
        f,q = read(m+'-'+b),read('go-'+m+'-'+b)
        archive('support-'+m+'-'+b,lambda g,k:unit(a[g,k],f[g,k],x[g,k],q[g,k],m))
