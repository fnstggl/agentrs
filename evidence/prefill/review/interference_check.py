"""After grading, compare real, predicted and intersection-only field transitions."""
from collections import Counter
from pathlib import Path
import json
import sys

if __package__:
    from . import fields as f
else:
    import fields as f


def exposed(words):
    return {(v//7-1,w[-1]-154) for w in words if w[-1]>=154
            for v in w[1:-2] if 7<=v<154}


def affected(spec):
    return {(i,j) for i,readers in enumerate(f.layout(spec)) for j in readers}


def fields(mode,edges,words,reverse):
    """Update defaults for all affected readers. Retain zero submissions as visits."""
    affected = [[j for j in range(21) if (i,j) in edges] for i in range(21)]
    records = []
    for w in words:
        defaults = [0]*21
        visits = [0]*21
        for t in w[1:-2]:
            writer,v = divmod(t-7,7)
            for j in affected[writer]:
                visits[j] += 1
                defaults[j] = v if mode=='last' else min(6,defaults[j]+v)
        j = w[-1]-154
        visible = f.arithmetic(j%7,w[-2],defaults[j])
        records.append((6-visible if reverse else visible,defaults[j],visits[j]))
    return records


def explain(queries,spec,model,seen,reverse,predicted,actual,answers,empty):
    goal,used = affected(spec),affected(model)
    common = used & goal
    stats = Counter({'seen-true':len(common & seen),'seen-false':len((used-goal) & seen),
                     'unseen-true':len(common-seen),'unseen-false':len((used-goal)-seen)})
    detail = Counter()
    rows = [fields(spec[0],goal,queries,reverse),
            fields(model[0],used,queries,predicted),
            fields(model[0],common,queries,predicted),
            fields(spec[0],common,queries,reverse)]
    for i,(truth,full,restricted,fixed) in enumerate(zip(*rows)):
        t,p,z,u = truth[0],full[0],restricted[0],fixed[0]
        f.check(t==actual[i] and p==answers[i],'independent rating')
        h = empty[i]==t
        good = p==t
        cut = z==t
        stats.update({'hits':int(good),'empty':int(h),'repair':int(good and not h),
                      'break':int(h and not good),'no-false-writes':int(cut),
                      'right-rule':int(u==t)})
        if h and not good:
            missing = truth[2]==0
            stats.update({'spurious':int(missing),'actual-zero-or-collision':int(not missing)})
            if not missing:
                detail['nonempty_floor_alias' if truth[1]!=0 else 'nonempty_zero'] += 1
        if cut and not good:
            f.check(full[2]>restricted[2],'no extra assignment')
            nonzero = restricted[1]!=0
            stats.update({'removed-error':1,'obscured':int(nonzero),'created':int(not nonzero)})
            detail['latent_nonzero_empty_score'] += int(nonzero and h)
        if good and not cut:
            stats['lost-accident'] += 1
            detail['lost_with_missed_input'] += int(truth[2]>restricted[2])
    f.check(stats['hits']-stats['empty']==stats['repair']-stats['break']
            and stats['no-false-writes']-stats['hits']==stats['removed-error']-stats['lost-accident']
            and stats['created']+stats['obscured']==stats['removed-error']
            and stats['spurious']+stats['actual-zero-or-collision']==stats['break'],
            'counter partition')
    return stats,detail


def run(root,source):
    def load(part):
        return json.loads((root/part).read_bytes())[0]
    rows,aggregate,extra = {},{},{}
    for buyer in ('fixed','cluster','information'):
        for g in range(16):
            queries = f.fresh(g)
            for kind in ('last','total'):
                name = f'/{buyer}/{g}-{kind}.json'
                learned = load('effects'+name)
                earlier = load('buy'+name)
                tape = earlier['tape']
                f.check(learned['tape']==f.sha(tape),'public tape')
                spec,sign = f.source(g)[kind]
                actual = f.final(f.simulate(spec,queries),sign)
                f.check(tape['y']==f.final(f.simulate(spec,tape['x']),sign),'history')
                empty = f.final(f.simulate(f.INSTALLED,queries),sign)
                for n in (16,32):
                    stage = str(n)
                    h,c = load('eval'+stage+name), load(stage+name)
                    x,y = tape['x'][:n],tape['y'][:n]
                    f.check(h['truth']==c['truth']==f.sha(actual)
                            and c['scores']['direct-'+stage]['answers']==empty,'target or baseline')
                    seen = exposed(x)
                    for method in ('live','local','prior','extended'):
                        rec,grades = (learned,h) if method=='live' else (earlier,c)
                        lock = rec['locks'][stage]
                        graph = lock['graphs'][method]
                        model = graph['model']
                        item = grades['scores'][method+'-'+stage]
                        f.check(grades['lock']==f.sha(rec['locks']) and lock['prefix']==f.sha([x,y])
                                and item['sha']==graph['sha']==f.compiled(f.wire(model))[1]['graph'],
                                'program commitment')
                        flag,losses = f.orient(f.final(f.simulate(model,x)),y)
                        f.check(flag==sign==item['flag'] and losses==item['paid'],'refit')
                        metrics,detail = explain(queries,spec,model,seen,sign,flag,actual,
                                                 item['answers'],empty)
                        f.check(metrics['hits']==item['hits'],'selected hits')
                        key = f'{buyer}.{kind}.{n}.{method}'
                        rows.setdefault(key,[]).append(metrics)
                        agg_key = f'{method}-{n}'
                        aggregate.setdefault(agg_key,Counter()).update(metrics)
                        extra.setdefault(agg_key,Counter()).update(detail)
    f.check(len(rows)==48 and all(len(v)==16 for v in rows.values()),'panel size')
    f.check(f.wire(rows)==f.wire(json.loads(source.read_bytes())), 'interference records')
    return dict(method_prefixes=48*16, ratings=48*16*128,digest=f.sha(rows),
                totals=aggregate,overlap=extra)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path('prefill/interference.json')),sort_keys=True,indent=2))
