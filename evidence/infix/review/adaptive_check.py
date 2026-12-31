"""Exercise the unmodified interactive buyer, serving only rated packed words."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
import json
from random import Random
from infix.review import calibrate
if __package__:
    from . import preflight_check as q
else:
    import preflight_check as q


def isolated(every):
    return [[1]]+[[1,7*b+7+5] for b in range(20+int(every))]


LEVELS = list(permutations(range(3)))
IDENTITY = list(range(21))
EXAMPLES = {every:isolated(every) for every in (False,True)}
SIG = [q.combine(f,1,5) for f in range(7)]


@lru_cache(None)
def semantic(style,packed):
    return q.reduce_word((style,IDENTITY),packed)


def challenge(style,keys,reverse,every,decisions=None,buyer=calibrate.identify):
    """Index the next question only by replies observed before the call."""
    start = EXAMPLES[every]
    expected = [1]+[SIG[b%7] for b in keys[:len(start)-1]]
    n = 0
    tail = []
    answers = []
    branch = 1
    coded = range(6,-1,-1) if reverse else range(7)
    def port(w):
        nonlocal n,branch
        if n<len(start):
            q.require(w==start[n],'wrong isolation')
            z = expected[n]
        else:
            q.require(len(tail)<8,'excess question')
            q.verify_word(w,limit=6)
            q.require(len(w)==6,'rank question length')
            packed = tuple(w)
            if decisions is not None:
                q.require(decisions.setdefault(branch,packed)==packed,'anticipation')
            # Replace each physical button with the identity button of equal meaning.
            a,b,c,d,e = (7*keys[(t-7)//7]+7+t%7 for t in w[1:])
            z = semantic(style,(w[0],a,b,c,d,e))
            tail.append(packed)
            branch = branch*7+coded[z]
        answers.append(coded[z])
        n+=1
        return answers[-1]

    (mode,mapping),flip,tape = buyer(port,all_keys=every)
    q.require(mode==style and flip is reverse,'style or polarity')
    if style=='immediate':
        q.require(sorted(mapping)==IDENTITY and [k%7 for k in mapping]==[k%7 for k in keys],
                  'immediate letters')
    else:
        q.require(mapping==keys,'structural decode')
    q.require(tape['x'][:len(start)]==start and list(map(tuple,tape['x'][len(start):]))==tail and
              tape['y']==answers,'purchase log')
    q.require(len(tail)==(2 if style=='immediate' else 8),'incorrect stop')
    if decisions is not None and style=='immediate':
        q.require(decisions.setdefault(branch,None) is None,'inconsistent early stop')
    return bytes(answers[len(start):])


def sweep(reverse):
    # Keys 0..2 are min, 3..5 max, etc. Key 20 is not isolated.
    choices = [[tuple(7*level+f for level in perm) for perm in LEVELS] for f in range(7)]
    decisions = {}
    digest = sha256()
    count = Counter()
    for law in ('immediate','priority','pending'):
        for assignment in product(*choices):
            keys = [k for triple in assignment for k in triple]
            answers = challenge(law,keys,reverse,False,decisions)
            digest.update(answers)
            count[law]+=1
            if law=='immediate':
                break
    depths = Counter()
    for prefix,query in decisions.items():
        if query is None:
            continue
        depth = 0
        while prefix>1:
            depth+=1
            prefix//=7
        depths[depth]+=1
    q.require(list(count.values())==[1,6**7,6**7],'coverage')
    q.require(depths=={0:1,1:3,**{d:12*6**(d-2) for d in range(2,8)}},'question tree')
    return dict(counts=count,queries_at_depth=[depths[i] for i in range(8)],
                raw_tail_sha=digest.hexdigest())


def stress():
    rng = Random(12139183)
    costs = {}
    count = 0
    for last in range(21):
        for _ in range(4):
            p = [i for i in IDENTITY if i!=last]
            rng.shuffle(p)
            keys = p+[last]
            for style,reverse,every in product(('priority','pending','immediate'),(False,True),(False,True)):
                a = challenge(style,keys,reverse,every)
                start = EXAMPLES[every]
                ratings = 6*len(a)+sum(map(len,start))
                calls = len(a)+len(start)
                name = ('all' if every else 'infer')+'-'+('immediate' if style=='immediate' else 'structural')
                costs[name] = dict(calls=calls,ratings=ratings,buttons=ratings-calls,
                                   packed=ratings,settings=2*ratings-calls)
                count+=1
    return dict(tests=count,costs=costs)


def run():
    return dict(certificate=[sweep(False),sweep(True)],renaming=stress(),
                files={f:q.sha((q.ROOT/'infix/review'/f).read_bytes())
                       for f in ('calibrate.py','preflight_check.py')})


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
