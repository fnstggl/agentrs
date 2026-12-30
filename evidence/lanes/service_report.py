"""Audit every submitted prediction, count failures and pair streams by group."""
import base64
from collections import Counter
import json
import lzma
from lab.graph import check
from work.route import canonical
from rheology.report import inference
from . import service as s


def read(h):
    archive=s.ROOT/f'service-{h}.xz.b64'
    rows=json.loads(lzma.decompress(base64.b64decode(archive.read_bytes().strip(),validate=True)))
    for row,r in zip(rows,s.read(h),strict=True):
        k=r['kind']
        d=r['paths']['active']
        tasks={n:s.host.stream(h,f'service/{n}',16,4) for n in s.TIMES}
        goals={str(n):[s.host.answer(*s.host.draw(h)[k],q) for q in tasks[n]] for n in tasks}
        check((row['group'],row['kind'],row['paid'])==(h,k,s.buyer.sha(d['paid'])))
        check(row['questions']==s.buyer.sha(list(tasks.values())) and row['target']==s.buyer.sha(goals))
        check(set(row['results'])=={a+'_'+w for a in s.METHODS for w in ('multi','final')})
        for name,m in row['results'].items():
            arm,w=name.split('_')
            check(set(m['log'])==(set(goals) if w=='multi' else {'32'}))
            for n,t in m['log'].items():
                check(t['head']==r['head'] and t['cpu']<=m['cpu'])
                check(t['miss']==(t['cpu']>15 or t['peak']>512*1024 or t['bytes']>4<<20))
                check(t['hit']==(0 if t['miss'] else sum(x==y for x,y in zip(t['answers'],goals[n],strict=True))))
                if arm in ('bank','tables','erase'):
                    ref=row['results']['erase_'+w]['log'][n]
                    check(ref['answers']==t['answers'] and ref['hash']==t['hash'])
                if n in ('16','32') and (arm in ('bank','tables','erase','cold','start') or w=='final'):
                    method='functional' if arm in ('cold','functional') else 'start' if arm=='start' else 'structural'
                    # Service protects the original bytecode before invoking
                    # either solver. Pilot completion uses a threshold recoding.
                    if d['cap'][n]['keep']:
                        method='start'
                    check(d['scores'][n][method+('32' if n=='32' else '')]['hash']==t['hash'])
    return rows


def report():
    units=[read(h) for h in s.GROUPS]
    table={}
    contrasts={}
    for w,deadlines in (('multi',s.TIMES),('final',(32,))):
        def take(a):
            return [[r['results'][a+'_'+w] for r in group] for group in units]
        for arm in s.METHODS:
            groups=take(arm)
            cases=[v for group in groups for v in group]
            logs=[t for v in cases for t in v['log'].values()]
            work=Counter()
            for v in cases:
                work.update(v['work'])
            name=arm+'_'+w
            table[name]=dict(cpu=sum(x['cpu'] for x in cases),wall=sum(x['wall'] for x in cases),
                  peak=max(t['peak'] for t in logs),retained=max(t['bytes'] for t in logs),
                  work=work,miss=sum(t['miss'] for t in logs),
                  hit=[sum(x['log'][str(n)]['hit'] for x in cases) for n in deadlines])
            if arm=='bank':
                continue
            # Bounded difference in fractions of the common per-path CPU budget.
            contrasts[name+'/work']=[sum(.9*min(y['cpu'],15)-min(x['cpu'],15)
                for x,y in zip(a,b))/60 for a,b in zip(take('bank'),groups)]
            for n in map(str,deadlines):
                contrasts[name+'/'+n]=[sum(x['log'][n]['hit']-y['log'][n]['hit']
                    for x,y in zip(a,b))/64 for a,b in zip(take('bank'),groups)]
    return dict(table=table,contrasts=inference(contrasts))


if __name__=='__main__':
    print(canonical(report()).decode())
