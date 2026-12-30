"""Post-score diagnostic. No feedback into the learner or its evidence."""
from audit import HERE, check, json, world, Program
from collections import defaultdict, Counter


def walk(m,w):
    s=m.initial
    for x in map(int,w):
        yield s,x
        s,_=m.step(s,x)


def analysis(i,k,n,w):
    env=world(i,k)
    f=env[1]
    r=json.loads((HERE/f'pilot{i}{k}.json').read_text())
    a=r['active']
    words=(env[2][:8]+[e['w'] for e in a['log']]+env[2][16:])[:n]
    m=Program.load(a['raw']['live'] if n==16 else a['more']['raw'])
    training={}
    hist=defaultdict(Counter)
    final=defaultdict(Counter)
    for u in words:
        for j,key in enumerate(walk(m,u)):
            training.setdefault(key,u[:j+1])
    path=list(walk(m,w))
    u=training[path[-1]]
    check(f(w)[-1]!=f(u)[-1])
    # Locate the first merge of incompatible histories along this common
    # suffix. The chosen output cell is forced to be wrong for one history.
    for v in env[3]:
        y=f(v)
        for j,key in enumerate(walk(m,v)):
            hist[key][y[j]]+=1
        final[key][y[-1]]+=1
    def minimum(data):
        return sum(min(c['0'],c['1']) for c in data.values())
    # The resulting bound even allows an oracle output table on the
    # entire state and current action, chosen after seeing test labels.
    return dict(id=i,kind=k,n=n,history=w,paid=u,address=path[-1],
                truth=f(w)[-1],paid_truth=f(u)[-1],bits_lost=minimum(hist),
                final_lost=minimum(final),all_seen=all(key in training for key in path))


if __name__=='__main__':
    for line in (HERE/'verified.jsonl').read_text().splitlines():
        i,k,n,arm,result=json.loads(line)
        if arm!=('live' if n==16 else 'active_revised'):
            continue
        w=result['witness']
        if w not in (None,'missing'):
            print(json.dumps(analysis(i,k,n,w)))
