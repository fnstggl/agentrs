"""python fixes89/check.py /path/to/original/twins.py /path/to/original/deployment.py

Test only explicitly pinned definitions. No project imports, CUDA jobs or sealed data.
"""
import ast
import hashlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HASH = dict(gpu='2a3f7550e8f60aaf1a7fbedd65c7e5ea3a1815271352bddb3b358f496b821755',
            cpu='4573211ead877a6a1faa58b64c4cc20ad08f69f72184eca02a75d6f61d328d99')


def sources(name, source):
    raw = Path(source).read_bytes()
    allowed = {HASH[name]}
    if name == 'gpu':
        allowed.add('3350df6b479f0db945b375596e976712290cacba292857eebca16521cc87cece')
    if hashlib.sha256(raw).hexdigest() not in allowed:
        raise ValueError('unexpected base for ' + name)
    patch = Path(__file__).with_name(name + '.patch')
    revised = subprocess.check_output(['patch', '-s', '-F', '0', '-o', '-', str(Path(source).resolve())],
                                      input=patch.read_bytes())
    for s in (raw, revised):
        compile(s, name, 'exec')
        yield ast.parse(s)


def extract(tree, names, scope):
    selected = [n for n in tree.body if getattr(n, 'name', '') in names]
    assert len(selected) == len(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), 'test', 'exec'), scope)
    return scope


class Reader:
    """Cache protocol double. No tensor or numerical parity claim."""
    def begin(self, shop, rng):
        self.n, self.now, self.updates = 8, None, []
        self.j = np.zeros((1, 0))
    def listen(self, j, y):
        self.n += len(y)
        self.j = np.zeros((1, self.n-8))
        self.now = None
    def believe(self):
        if self.now is None:
            self.updates.append(self.n)
            self.now = self.halves = self.n
    def part(self, kinds, seed):
        return self.halves


def simulate(tree, n):
    live = extract(tree, ['Live'], dict(Reader=Reader))['Live']()
    live.begin(None, None)
    for i in range(8, n, 8):
        live.believe()
        live.listen(range(8), [0]*8)
    if n < 32:
        live.believe()
    return live.part(None, 11), live.updates


def receipts(extra=None):
    mask = np.zeros((2, 2, 64), dtype=bool)
    mask[:, :, :8] = True
    z = {'arm:plant@16':np.zeros((2,2,256,4)), 'budget:plant@16':np.array(16),
         'cost:plant@16':np.full((2,2),16.)}
    for k in ('used','released','selected','ranked','fitted'):
        m = z[k+':plant@16'] = mask.copy()
        if k == extra:
            m[1, 1, 8] = True
    return z


def main(gpu, cpu):
    if not __debug__:
        raise ValueError('run without optimization')
    before, after = sources('gpu',gpu)
    assert simulate(before,32) == (24,[8,16,24])
    for n in [8,16,24,32]:
        assert simulate(after,n) == (n,list(range(8,n+1,8)))
    print('Live control flow with cache double: original 24/32, repaired 8/8 16/16 24/24 32/32')
    before, after = sources('cpu',cpu)
    def load(t):
        return extract(t,['seen','judge'],dict(np=np, NE=SimpleNamespace(FIRST=8),
                       NS=SimpleNamespace(judge=lambda p,v,z,q,g: {'accepted':q})))
    a,b = load(before), load(after)
    def seen(z):
        return b['seen'](z)['plant@16']
    assert a['seen'](receipts('released'))['plant@16']['allowed']
    assert seen(receipts())['allowed']
    for q in ('released','selected','ranked','fitted'):
        z=receipts(q)
        z['used:plant@16'][1,1,8]=True
        z['cost:plant@16'][1,1]=17
        for d in [z,receipts(q)]:
            s=seen(d)
            assert not s['allowed'] and s['labels, mean and most'][1]==17
        z.pop(q+':plant@16')
        assert not seen(z)['allowed']
    z=receipts()
    z['budget:plant@16']=np.array(32)
    assert not seen(z)['allowed']
    refused=['plant@16:OVER:plant@16','plant@16:SAME:plant@16']
    r=b['judge']({'history':np.arange(2)}, {'part':np.zeros(2),'unseen':np.zeros((2,2))},
                 receipts('released'),refused)
    assert r['accepted']==[] and r['refused']==refused and 'same' not in r
    print('CPU seen and judge: original accepts 17 as 16, repaired refuses all four hidden channels and both contrasts')


if __name__=='__main__':
    main(*sys.argv[1:])
