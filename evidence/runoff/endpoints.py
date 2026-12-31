"""Paired revision and transfer metrics separated from the locked decisions."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from math import sqrt,log
import sys
from prefill.select_data import run,read
from work.route import canonical,commit_once,digest
from lab.graph import check
from .host import detail,charges
from .diagnose import RECORDS,twin

HOME = Path(__file__).with_name('closing')
PHASES = ('buy','choose','grade')


def paths():
    for i in range(128):
        for part in PHASES:
            yield f'{i:03}.{part}'


def results():
    data = read(HOME,paths)
    groups = defaultdict(list)
    cost = defaultdict(Counter)
    compiled = defaultdict(Counter)
    gaps = []
    for i,ix in enumerate(RECORDS):
        g,k,arm = ix
        name = 'revision' if i<64 else arm
        rows = []
        for phase in PHASES:
            row = data[f'{i:03}.{phase}']
            check(row['ix']==list(ix) and row['sha']==digest(canonical(row['data'])))
            rows.append(row['data'])
            c = cost[name+'/'+phase]
            c.update(cases=1,cpu=row['cpu'],wall=row['wall'])
            c['peak'] = max(c['peak'],row['peak'])
        a,b,c = rows
        for tape in a.values():
            check(charges(tape['x'])==tape['bill'])
            cost[name+'/paid'].update(tape['bill'])
        if i<64:
            if not arm:
                mate,first = a,b['checkpoint']
            else:
                check(a['main']['y'][:16]==mate['main']['y'][:16] and first==b['checkpoint'])
                twin_gap = [abs(detail(twin(g,k,0),w)[1]-detail(twin(g,k,1),w)[1]) for w in a['main']['x']]
                check(max(twin_gap[:16])==0 and max(twin_gap[16:])>4)
                gaps.append(dict(key=g,kind=k,first=next(j for j,d in enumerate(twin_gap,1) if d),gap=max(twin_gap)))
        else:
            check(b['locks']['intact']==b['locks']['restored'] and b['locks']['deleted']==b['locks']['empty'])
            check(c['rows']['intact']==c['rows']['restored'] and c['rows']['deleted']==c['rows']['empty'])
        for tag,r in c['rows'].items():
            key = '/'.join((name,k,tag))
            choice = b['checkpoint']['early'] if tag=='early' else b['locks'][tag]
            counter = compiled[key]
            counter.update(hits=r['score'][0],absolute=r['score'][1],solved=int(r['score'][0]>=116),
                           active=int(choice.get('active',False)),tested=choice.get('tested',0),sent=choice.get('sent',0))
            if name=='revision' and tag not in ('early','frozen'):
                counter['changed'] += int(choice['sha']!=b['checkpoint']['early']['sha'])
            groups[key].append(r['score'][0])
    tests = 0
    size = Counter()
    for key in groups:
        a,b,_ = key.split('/')
        size[a,b] += 1
        if a=='revision':
            z = groups[key]
            groups[key] = [sum(z[i:i+2]) for i in range(0,len(z),2)]
        check(len(groups[key])==16)
    tests = sum(j*(j-1)//2 for j in size.values())
    return dict(outcomes=compiled,by_group=groups,billing=cost,gaps=gaps,
                contrasts=tests,radius=sqrt(2*log(2*tests/.05)/16))


if __name__=='__main__':
    if sys.argv[1]=='results':
        r = results()
        if len(sys.argv)>2:
            commit_once(Path(sys.argv[2]),canonical(r)+b'\n')
        print(r['billing'],r['contrasts'],r['radius'])
        for k,v in r['outcomes'].items():
            print(k,v['hits'],v['changed'],v['active'])
    else:
        run(sys.argv[1],Path(sys.argv[2]),HOME,paths)
