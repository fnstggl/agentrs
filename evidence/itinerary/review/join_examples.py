"""Deterministic independent fixtures and measured join work."""
import json
import random
import resource
import time

if __package__:
    from . import join
else:
    import join


def run(page, root, word):
    for c in word:
        root = page[1+4*c+root]
    return root


def read(t, p, x, d):
    rows=[]
    for a,b in x:
        row=[]
        for r in [0,1]:
            u = run(a,(a[0]+r)%4,p) if t else (b[0]+r)%4
            row.append((run(b,u,p)+d)%4)
        rows.append(row)
    return rows


def specimen(seed,t,word=None):
    rng = random.Random(seed)
    if word is None:
        word = [rng.randrange(6) for _ in range(18)]
    identity = list(range(4))*6
    x = [[[k]+identity,[k]+identity] for k in [0,1]]
    x.append([[0]+[2]*24,[0]+identity])
    for _ in range(29):
        cols = [rng.sample(range(4),4) for _ in range(6)]
        x.append([[0]+identity,[0]+[q for a in cols for q in a]])
    d = (seed%2 if not word else seed%4)
    return x,read(t,word,x,d),[t,word]


def exercise():
    out=[]
    for seed,t,w in [(8115,0,None),(8116,1,None),(8117,1,None),(8118,0,None),
                     (8119,0,[]),(8120,0,[]),(8121,0,[4]),(8122,1,[0]*12+[1]*6)]:
        x,y,truth = specimen(seed,t,w)
        for n in [16,32]:
            at = time.process_time()
            prediction,log = join.solve(x[:n],y[:n])
            seconds = time.process_time()-at
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            assert read(*prediction,x[:n],log['offset'])==y[:n]
            assert log['complete']
            if log['full_bank']:
                assert truth[1] in log['candidates']
            if log.get('witness'):
                b=log['witness']
                assert [run(b['page'],b['page'][0],b[k]) for k in ('a','b')]==b['destinations']
                assert len(set(b['destinations']))==2
            z = {k:log[k] for k in ('count','long_count','bridges','comparisons',
                    'verification_rows','distinct_at_least','full_bank','max_prefix_bucket')}
            out.append(dict(seed=seed,n=n,truth=truth,selected=prediction,match=prediction==truth,
                            cpu=seconds,kib=peak,**z))
    return out


if __name__=='__main__':
    print(json.dumps(exercise(),sort_keys=True,separators=(',',':')))
