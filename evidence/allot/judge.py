"""Execute saved graphs in a clean process. No solver imports."""
import sys
import numpy as np
from lab.allot import build,execute,refit
from work.route import canonical,digest,require
from .collect import read,archive,measure
from . import host


def evaluate(raw,x,y,w,target):
    counts = execute(raw,x+w)
    head = refit(counts[:len(x)],y)
    out = head[0]+head[1]*counts[len(x):]
    d = np.abs(out-target)
    return dict(sha=digest(raw.encode()),counts=counts.tolist(),pred=out.tolist(),
                head=head.tolist(),absolute=float(d.sum()),hits=int((d<=.9).sum()))


def witness(s):
    # A common slot score admits both easy and impossible requests
    # with identical low bit. Blocking one can mask the rest.
    scores = [host.project(s['v'][0],j) for j in range(256)]
    for slot in range(256):
        u = host.project(s['v'][1],slot)
        for low in range(2):
            a = [j for j in range(low,256,2) if scores[j]<=u]
            b = [j for j in range(low,256,2) if scores[j]>u]
            if not a or not b:
                continue
            easy,hard = a[0],b[0]
            questions = [[[hard,easy],[slot]*2],[[easy,hard],[slot]*2]]
            cases = [[[hard]+[easy]*7,[slot]*8],[[hard]*8,[slot]*8],[[easy]*7+[hard],[slot]*8]]
            initial = build('Aligned',[host.axis(0)]*2).dump()
            require(len(set(execute(initial,cases)))==1,'collision')
            outcomes = {k:[host.matches(dict(s,k=k),t) for t in questions+cases]
                        for k in host.LAWS[3:]}
            require(outcomes=={'Queue':[0,1,0,0,7],'Flexible':[1,1,7,0,7]},'separation')
            return dict(short=questions,long=cases,outcomes=outcomes)
    return None


def correct(t):
    g,k = t['g'],t['k']
    s = host.site(g,k)
    x,y = t['data']['x'],t['data']['y']
    words = host.goals(g)
    truth = [host.clean(s,a) for a in words]
    p = build(k,s['v'])
    raw = p.dump()
    z = execute(raw,x+words)
    require(z.tolist()==[host.matches(s,r) for r in x+words],'interpretation')
    exact = s['sign']*(s['offset']+s['scale']*z[32:])
    require(max(abs(exact-truth))<1e-12 and min(abs(-exact-truth))>.9,'sentinels')
    grades = {str(n):evaluate(raw,x[:n],y[:n],words,truth) for n in (16,32)}
    proof = witness(s) if k in host.LAWS[3:] else None
    return dict(caps=grades,bytes=len(raw),ops=len(p.ops),cells=len(p.initial),
                target=truth,goal_sha=digest(canonical(words)),proof=proof,exact=128,wrong=0)


def check(c,limit):
    return c['cpu']<=limit and c['kib']<=4194304


def test(t,f):
    g,k = t['g'],t['k']
    x,y = t['data']['x'],t['data']['y']
    w = host.goals(g)
    s = host.site(g,k)
    target = [host.clean(s,a) for a in w]
    caps = {}
    for label,n,m in [('16',16,16),('frozen',16,32),('cold',32,32)]:
        part = f['caps'][str(n)]
        require(part['sha']==digest(canonical([x[:n],y[:n]])),'wrong receipts')
        ok = check(t['cost'],30) and check(part['cost'],15)
        out = {}
        for name,h in part['models'].items():
            raw = build(h['kind'],h['v']).dump()
            require(digest(raw.encode())==h['sha'] and len(raw)==h['bytes'],'round trip')
            q = evaluate(raw,x[:m],y[:m],w,target)
            out[name] = dict(**q,eligible=ok,credit=q['hits'] if ok else 0)
            if label=='frozen':
                require(q['sha']==caps['16'][name]['sha'],'frozen bytes')
        caps[label] = out
    return dict(caps=caps)


def run(arm,buyer):
    tapes = read('tapes',buyer)
    fits = None if arm=='oracle' else read(arm,buyer)
    def unit(g,k):
        t = tapes[g,k]
        if fits is None:
            result,c = measure(correct,t)
        else:
            result,c = measure(test,t,fits[g,k])
        return dict(g=g,k=k,cost=c,**result)
    archive('grade-'+arm,buyer,unit)


if __name__=='__main__':
    run(*sys.argv[1:])
