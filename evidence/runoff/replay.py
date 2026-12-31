"""Check the complete pilot stream, including the local search and selection path."""
import sys,json,time
from pathlib import Path
from work.route import digest,canonical,commit_once
from lab.graph import check
from .archive import cases
from .local import acquire
from .pilot import lock,judge
from .review import flood


def from_log(tape):
    n = 0
    def reply(w):
        nonlocal n
        check(n<len(tape['x']) and w==tape['x'][n])
        n += 1
        return tape['y'][n-1]
    return reply


def replay(a,b,c):
    g,k,p = a['ix']
    tape = a['data']
    x,y,events = acquire(from_log(tape),p)
    check(x==tape['x'] and y==tape['y'] and canonical(events)==canonical(tape['events']))
    models = lock(tape)
    check(canonical(models)==canonical(b['data']))
    check(canonical(judge(g,k,tape,models))==canonical(c['data']))
    return [r['sha'] for r in (a,b,c)]


def run():
    start = time.process_time()
    rows = []
    for a,b,c in reversed(list(cases())):
        rows.append(replay(a,b,c))
        if len(rows)%20==0:
            print(len(rows),time.process_time()-start,flush=True)
    recovered = []
    for r in reversed(json.loads(Path(__file__).with_name('review').joinpath('flood_tapes.json').read_bytes())):
        record = r['record']
        new = flood.run(from_log(record))
        check(canonical(new)==canonical(record))
        recovered.append(digest(canonical(new)))
    check(len(rows)==120 and len(recovered)==40)
    return dict(ordered_local=digest(canonical(rows)),ordered_flood=digest(canonical(recovered)),
                buyers=len(rows)+len(recovered),readbacks=32*(len(rows)+len(recovered)),
                local_locks=2*len(rows),local_grades=36*len(rows),flood_locks=2*len(recovered))


if __name__=='__main__':
    t = time.process_time()
    raw = canonical(run())
    print(raw.decode(),time.process_time()-t)
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),raw+b'\n')
