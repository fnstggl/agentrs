"""python -B check.py path/to/clean/deployment.py (or pipe it to stdin).

Only the two pinned judge definitions run, with synthetic arrays and a
recording scorer. No repository module, file containing answers, or job.
"""
import ast
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from types import SimpleNamespace
import sys
import tempfile
import numpy as np

PIN = '4573211ead877a6a1faa58b64c4cc20ad08f69f72184eca02a75d6f61d328d99'
FIXED = 'maker own at 32, after@32'
TEST = 'maker own, after@16'
BAD = 'planted@16'


def extract(raw):
    def score(pub, prv, z, ask, groups):
        return dict(scored=sorted(q[4:] for q in z if q.startswith("arm:")), comparisons=ask)
    env = dict(np=np, NE=SimpleNamespace(FIRST=8), NS=SimpleNamespace(judge=score))
    body = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)
            and n.name in ('seen', 'judge')]
    assert len(body) == 2
    exec(compile(ast.Module(body=body, type_ignores=[]), 'pinned', 'exec'), env)
    return env['seen'], env['judge']


def arm(name, n=8):
    mask = np.zeros((2,2,64), dtype=bool)
    mask[:, :, :n] = True
    return {'arm:'+name:np.full((2,2,256,4), .25),
            'budget:'+name:np.array(int(name.split('@')[1]) if '@' in name else 32),
            'cost:'+name:np.full((2,2), float(8+n)),
            **{q+':'+name:mask.copy() for q in ('used','released','fitted')}}


def main(raw):
    if not __debug__ or sha256(raw).hexdigest() != PIN:
        raise ValueError("assertions and pinned unmodified deployment.py required")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'deployment.py'
        path.write_bytes(raw)
        revised = check_output(['patch','-s','-F','0','-o','-',str(path)],
                               input=Path(__file__).with_name('cpu.patch').read_bytes())
    old_seen, old_judge = extract(raw)
    seen, judge = extract(revised)
    pub = dict(history=np.array([0,0]))
    prv = dict(part=np.array([0,1]), unseen=np.array([[0,1],[1,1]]))
    z = arm(BAD)
    z['released:'+BAD][0,0,8] = True
    del z['fitted:'+BAD], z['cost:'+BAD]
    assert old_seen(z)[BAD]['allowed']
    assert not seen(z)[BAD]['allowed'] and seen(z)[BAD]['at least'] == 17
    z.update(arm(TEST))
    q = BAD + ':OVER:' + TEST
    assert old_judge(pub,prv,z,[q])['comparisons'] == [q]
    print('Exact GPU plant: original accepts 17 as 16, revised refuses')
    for channel in ('released','fitted','selected','ranked','used'):
        # Include every receipt, so missing fields cannot explain refusal.
        d = arm(TEST)
        d['ranked:'+TEST] = d['released:'+TEST].copy()
        d['selected:'+TEST] = d['released:'+TEST].copy()
        assert seen(d)[TEST]['allowed']
        d[channel+':'+TEST][1,1,8] = True
        assert not seen(d)[TEST]['allowed']
        if channel != 'used':
            d['used:'+TEST][1,1,8] = True
            d['cost:'+TEST][1,1] = 17
            assert not seen(d)[TEST]['allowed']
    for key, value in [('budget', np.array(32)), ('budget', np.array(16.)),
                       ('cost', np.array(16)), ('cost', np.full((2,2),15)),
                       ('fitted', np.zeros((2,1,64),bool)), ('used', np.zeros((2,2,64))),
                       ('selected', np.zeros((2,2,64),bool)), ('ranked', np.zeros((2,2,64),bool))]:
        d = arm(TEST)
        d[key+':'+TEST] = value
        assert not seen(d)[TEST]['allowed']
    d = arm(TEST)
    d['used:'+TEST][0,1,0:2]=False,True
    d['used:'+TEST][0,1,10]=True
    assert not seen(d)[TEST]['allowed']
    print('Hidden reads, false summaries, wrong cap, wrong row IDs, malformed and partial masks refused')
    # A fitting-only row is charged, repeated reads count once.
    d = arm(TEST,4)
    d['fitted:'+TEST][:,:,4:8] = True
    d['used:'+TEST][:,:,4:8] = True
    d['cost:'+TEST][:]=16
    assert seen(d)[TEST]['allowed']
    assert seen(arm('live'))['live']['allowed']
    assert seen(arm('stop at 8',0))['stop at 8']['allowed']
    assert not seen(arm('stop at 8',8))['stop at 8']['allowed']
    # Invalid but fully populated arm must not leak into absolute results.
    z.update(arm('wrong@16'))
    z['cost:wrong@16'][1,1]=9
    z.update(arm('forced',24))
    z.update(arm(FIXED,24))
    g = np.zeros((2,2,8454))
    z['graph:forced'] = g
    k = 'graph:' + FIXED.split('@')[0]
    z[k] = g.copy()
    z[k][1,1,-1] = 1
    pair = 'forced:SAME:'+FIXED
    ok = 'forced:OVER:'+TEST
    reject = [q,'wrong@16:SAME:forced','unknown:OVER:forced',BAD+':SAME:forced']
    r = judge(pub,prv,z,reject+[pair,ok])
    assert r['refused'] == reject and r['comparisons'] == [ok]
    assert r['scored'] == sorted([TEST,FIXED,'forced'])
    assert all(sorted(d) == r['scored'] for d in r['costs'].values())
    facts = r['same']['forced and '+FIXED]
    assert facts['fields that ever differ']==[8453] and facts['largest difference of a forecast']==0
    z[k] = g[:,:,:54]
    assert judge(pub,prv,z,[pair])['refused'] == [pair]
    print('Valid overlaps and distinct reads counted. Invalid scores, costs, SAME and OVER filtered.')
    print('Endpoint graph alias found. Last-field difference detected despite equal predictions. Thumbnail refused.')


if __name__ == '__main__':
    main(Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else sys.stdin.buffer.read())
