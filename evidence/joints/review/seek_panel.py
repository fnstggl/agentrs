"""Independent application scores and paired comparisons on all eight schedules."""
from collections import Counter
from hashlib import sha256
from itertools import product,permutations
from math import fsum
from pathlib import Path
import sys
if __package__:
    from . import seek_grades as d
else:
    import seek_grades as d
s,h,m,require=d.s,d.h,d.m,d.require
STAGES=('16','frozen','32')


def cells(folder):
    refs=h.read(folder,'goals')
    values={}
    ambiguity={}
    for buyer in d.BUYERS:
        tapes=h.read(folder,'tapes',buyer)
        records=[h.read(folder,stem,buyer) for stem in ('grade','grade-learned')]
        for law in s.LAWS:
            masks=[]
            for g in s.GROUPS:
                key=g,law
                t=tapes[key]
                x,y=t['data']['x'],t['data']['y']
                require(t['sha']==s.sha([x,y]),'tape')
                site=s.site(*key)
                truth=site.prices(refs[key]['x'])
                require(truth==refs[key]['truth'],'price')
                z=m.choices(x)
                j=m.line.WORLD.index((bool(site.shift),list(site.masks)))
                match=z==z[:,j,None]
                masks.append([int(match[:n].all(axis=0).sum()) for n in (16,32)])
                methods={}
                for r in records:
                    row=r[key]
                    require(row['goals']==refs[key]['digest'] and row['sha']==t['sha'],'source')
                    methods.update(row['arms'])
                require(set(methods)==set(d.METHODS),'roster')
                for arm,stage in product(d.METHODS,STAGES):
                    n=16 if stage=='16' else 32
                    q=methods[arm][stage]
                    head=s.head(q['fit_z'],y[:n])
                    a,b,c=s.quality(head,q['z'],truth)
                    point,long=(float(a),float(b)) if q['within'] else (0.,0.)
                    require(abs(point-q['q'])<1e-12 and abs(long-q['long'])<1e-12,'score')
                    value=values.setdefault((buyer,law,arm,stage),[[],[]])
                    value[0].append(point)
                    value[1].append(long)
            ambiguity[buyer,law]=masks
    return values,ambiguity


def paired(a,b):
    require(len(a)==len(b)==8,'groups')
    delta=[u-v for u,v in zip(a,b)]
    mean=fsum(delta)/8
    return [mean,sum(z>0 for z in delta),sum(z==0 for z in delta),
            sum(z<0 for z in delta),max(-1.,mean-d.RADIUS),min(1.,mean+d.RADIUS)]


def columns():
    for law in s.LAWS:
        for stages in (('16',),('frozen','32')):
            for buyer in d.BUYERS:
                for (a,t),(b,u) in permutations(product(d.METHODS,stages),2):
                    yield (buyer,law,a,t),(buyer,law,b,u)
            for method in d.METHODS:
                for first,second in permutations(d.BUYERS,2):
                    for t,u in product(stages,repeat=2):
                        yield (first,law,method,t),(second,law,method,u)


def family(values):
    chain=sha256()
    totals=Counter()
    for x,y in columns():
        result=paired(values[x][0],values[y][0])
        chain.update(s.canonical([x,y,result])+b'\n')
        totals['within' if x[0]==y[0] else 'between']+=1
        totals['unrestricted']+=int(result[-2:]==[-1.,1.])
    require(totals['between']==d.BETWEEN and totals['within']==d.WITHIN,'contrast family')
    return dict(ordered=d.FAMILY,radius=d.RADIUS,commit=chain.hexdigest(),**totals)


def readout(values,masks,buyer,k):
    def vec(a,stage):
        return values[buyer,k,a,stage][0]
    data={}
    for method in ('live','pooled','challenge','map','project','oracle','cut'):
        data[method]=[fsum(vec(method,stage))/8 for stage in STAGES]
    improvements=paired(vec('live','32'),vec('live','16'))
    changes=Counter()
    for i,(early,late) in enumerate(masks[buyer,k]):
        left=vec('live','16')[i]
        right=vec('live','32')[i]
        require(1<=late<=early,'clean history extension')
        reduced='fewer' if late<early else 'equal'
        outcome='higher' if right>left else ('lower' if right<left else 'tie')
        changes[reduced+'_'+outcome]+=1
    return dict(means=data,ambiguous=[sum(i>1 for i in a) for a in zip(*masks[buyer,k])],
                association=changes,cold_change=improvements[:4])


def selection_changes(folder):
    # Check the two interventions on the retained 16-purchase programs.
    results={}
    for label,buyers in (('original',s.BUYERS),('added',m.ARMS)):
        counts=Counter()
        for buyer in buyers:
            for (g,k),r in h.read(folder,'learned',buyer).items():
                if k not in s.LAWS[3:]:
                    continue
                rows={name:x['16'] for name,x in r['arms'].items()}
                base=rows['live']
                require(base['info']['pair']==rows['untrained_ranking']['info']['pair']
                        and rows['untrained_proposal']['info']['pair']==rows['uniform']['info']['pair'],
                        'paired nomination')
                counts['cases']+=1
                for variant in ('untrained_proposal','untrained_ranking','pooled','uniform'):
                    counts[variant]+=int(rows[variant]['raw']!=base['raw'])
        results[label]=dict(counts)
    return results


def table(folder):
    values,masks=cells(folder)
    record=family(values)
    record['substitutions']=selection_changes(folder)
    record['groups']=s.sha([[list(key),v] for key,v in values.items()])
    record['all_cells']=len(values)
    record['changed']={b:{k:readout(values,masks,b,k) for k in s.LAWS[3:]} for b in d.BUYERS}
    return record


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical(table(root)).decode())
