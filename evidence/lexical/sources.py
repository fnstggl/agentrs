"""Host only. The search never receives a parser, a mode, or a permutation."""
import csv
import random
import shlex
import json


def jobs():
    # Does the next separator still separate fields? This conventional
    # prefix oracle costs one query per prefix, not one per string.
    def fields(s):
        return len(next(csv.reader([s], escapechar=chr(92), doublequote=True)))
    def comma(s):
        return int(fields(s+',a')>fields(s+'a'))
    def shell(s):
        # Can the input be tokenized as a complete shell-like argument list?
        # This only tokenizes, no evaluation or execution.
        try:
            shlex.split(s,comments=False,posix=True)
            return 1
        except ValueError:
            return 0
    for name,fun,alpha in [('csv',comma,'a,"\\ b'),('shell',shell,'a\'"\\ b')]:
        for block in range(4):
            alphabet=random.Random(28793+block).sample(alpha,6)
            def answer(w,f=fun,alphabet=alphabet):
                s='';y=''
                for c in w:
                    s+=alphabet[int(c)]
                    y+=str(f(s))
                return y
            yield name,block,answer
    for name in ('keep','relabel'):
        for block in range(4):
            flag=random.Random(28793+block).sample('010110',6)
            def answer(w,flag=flag,reverse=int(name=='relabel')):
                return ''.join(str(int(flag[int(c)])^reverse) for c in w)
            yield name,block,answer


def tape(block):
    rng=random.Random(780781+block)
    words={}
    for n,width in [(32,12),(128,24)]:
        while len(words)<n:
            words[''.join(str(rng.randrange(6)) for _ in range(width))]=None
        yield list(words)
        words={}


if __name__=='__main__':
    for name,b,f in jobs():
        print(json.dumps([name,b,[f(w) for w in next(tape(b))[:2]]]))
