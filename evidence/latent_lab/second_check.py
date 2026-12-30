"""Replay only on public, unsealed generated reference machines."""
import hashlib
import json
import sys
import subprocess
from collections import deque
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lab'))
from graph import Program


def exact(machine, program, fit):
    queue = deque([(0, program.initial, '')])
    done = set()
    while queue:
        a, b, word = queue.popleft()
        if (a, b) in done:
            continue
        done.add((a, b))
        if len(done) > 20000:
            return 'censored'
        for x in range(6):
            i = 6*a+x
            s, bit = program.step(b,x)
            if fit[bit] != machine['emit'][i]:
                return word + str(x)
            queue.append((machine['dest'][i], s, word + str(x)))
    return None


def validate(ok):
    if not ok:
        raise ValueError('mismatch')


def streams(seed):
    state = seed + 100
    for _ in range(128):
        w = ''
        for _ in range(24):
            state = (1664525*state + 1013904223) % 2**32
            w += str((state*6) >> 32)
        yield w


def check(m, record):
    def answer(w):
        s, y = 0, ''
        for ch in w:
            i = 6*s + int(ch)
            y += str(m['emit'][i])
            s = m['dest'][i]
        return y
    data = record['data']
    validate(len(set(w for w,y in data)) == len(data) == 32)
    validate(all(answer(w) == y and len(w) == 12 for w,y in data))
    validate([t['w'] for t in record['log']] == [w for w,y in data[8:16]])
    qs = list(streams(record['seed']))
    truth = [answer(w) for w in qs]
    for n in (16,32):
        for arm, claim in record['scores'][str(n)].items():
            raw=record['raw'][arm]
            if not raw:
                validate(claim is None)
                continue
            result = subprocess.run([sys.executable,'-I','-B',str(HERE/'verify.py'),'--deploy'],
                  text=True, input=json.dumps([raw,data[:n],qs]), capture_output=True, check=True)
            head, pred = json.loads(result.stdout)
            validate(head == claim['head'] and len(pred)==128)
            for pos, name in [(slice(None),'whole'),(-1,'final')]:
                validate(sum(a[pos]==b[pos] for a,b in zip(pred,truth))==claim[name])
            validate(sum(i==j for i,j in zip(''.join(pred),''.join(truth),strict=True))==claim['bits'])
            diff=exact(m,Program.load(raw),head)
            print(json.dumps([record['seed'],record['silent'],n,arm,claim['whole'],diff]))


if __name__=='__main__':
    parts=[(HERE/f'grow_b{i}.jsonl').read_bytes() for i in range(1,7)]
    validate(hashlib.sha256(b''.join(parts[:4])).hexdigest()==(HERE/'interrupt.txt').read_text().split()[0])
    for i,part in enumerate(parts):
        fixture=json.loads((HERE/f'grow_a{i+1}.jsonl').read_text().splitlines()[0])
        active,silent=map(json.loads,part.splitlines())
        validate(active['data'][:8]==silent['data'][:8] and active['data'][16:]==silent['data'][16:])
        validate([w for w,y in active['data'][:8]]==fixture['initial'])
        for r in [active,silent]:
            validate(r['seed']==i)
            check(fixture['truth'],r)
