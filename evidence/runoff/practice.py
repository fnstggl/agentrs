"""Training port. Store only observed public outcomes in fixed-size practice shards."""
from pathlib import Path
import time,json,sys,resource
from work.route import canonical,digest,commit_once
from lab.graph import check
from .host import source,port,charges
from .local import rounds


def schedule():
    return [[4],[22]]+[[18*i+17]*6 for i in range(8)]+rounds()[:22]


def meter(j):
    key = 9100000+j
    kind,c,p,g = source(key,('Direct','Transit')[j%2])
    return port((kind,c,p[:1+j%3],g),key)


def practice(root):
    root.mkdir(exist_ok=True,parents=True)
    x = schedule()
    sha = digest(canonical(x))
    shards = []
    for part in range(100):
        path = root/f'data-{part:03}'
        if not path.exists():
            start,clock = time.process_time(),time.monotonic()
            y = []
            for j in range(100*part,100*(part+1)):
                ask = meter(j)
                y.append([ask(w.copy()) for w in x])
            record = dict(part=part,words=sha,reply=digest(canonical(y)),rows=y,
                          cpu=time.process_time()-start,wall=time.monotonic()-clock,
                          peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(path,canonical(record)+b'\n')
        data = json.loads(path.read_bytes())
        rows = data.pop('rows')
        check(data['part']==part and data['words']==sha and data['reply']==digest(canonical(rows))
              and len(rows)==100 and all(len(v)==32 for v in rows))
        shards.append(data)
        if part%20==19:
            print(part+1,sum(u['cpu'] for u in shards),flush=True)
    return dict(x=x,each=charges(x),shards=shards)


if __name__=='__main__':
    result = practice(Path(sys.argv[1]))
    if len(sys.argv)>2:
        commit_once(Path(sys.argv[2]),canonical(result)+b'\n')
    print(result['each'],digest(canonical([s['reply'] for s in result['shards']])))
