"""Reduce per-stream curves. Run with --verify for arithmetic checks only."""
import csv,json,sys
from pathlib import Path
import numpy as np

ARMS=['frozen','fresh','global','local','practised','fixed_125','fixed_375','fixed_750']
SETS=['intact','partial','replaced']
PATH=Path('local.tsv')
OUT=Path('LOCAL.md')
SEEDS=range(73000,73012)

def save():
    with PATH.open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['seed','condition','method','loss_curve','accuracy_16','cpu_s','prior'])
        for i in SEEDS:
            d=json.loads(Path(f'results/extra_{i}.json').read_text())
            old=json.loads(Path(f'results/local_{i}.json').read_text())
            assert d['seed']==i==old['seed']
            for stage,z in [('primary',old),('repeat',d)]:
                w.writerow([i,'clock',stage,'','',round(z['cpu'],6),''])
            for name in SETS:
                v=d['sets'][name]
                a=np.asarray(v['avg'])
                np.testing.assert_allclose(a[:,:5],np.asarray(old['sets'][name]['avg'])[:,:5],rtol=0,atol=1e-9)
                assert a.shape==(7,len(ARMS),2)
                for j,m in enumerate(ARMS):
                    w.writerow([i,name,m,json.dumps(a[:,j,0].round(8).tolist()),round(a[5,j,1],8),'',
                                json.dumps(np.round(v['prior'],8).tolist()) if m=='practised' else ''])

def report():
    with PATH.open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    key={(int(r['seed']),r['condition'],r['method']):r for r in rows}
    assert len(rows)==len(key)==len(SEEDS)*(2+len(SETS)*len(ARMS))
    def time(t): return sum(float(key[i,'clock',t]['cpu_s']) for i in SEEDS)
    out=['# Exceptions to a learned relationship','',
         'Twelve independent streams with 32 fresh tasks each per condition. Every task has 48 unseen questions. Lower log loss in nats is better. Ties for highest probability share accuracy credit. Means weight each stream equally. Intervals are paired descriptive 95% t intervals across streams. These are exploratory comparisons.','',
         'Frozen shares all predictions inside each learned group. Fresh treats all 25 input combinations separately. Global averages those two models using their likelihoods. Local allows a persistent exception for each combination and averages over five possible rates. Practised uses the same local model plus 16 extra practice tasks of 16 observations each to learn which rates to expect within the condition. Its starting boundary is supplied. No evaluation labels update that prior. Fixed rows hold the redraw probability at 0.125, 0.375 or 0.750. A redraw can return the old answer.','',
         'All conditions reuse the same initial 64 problems of 32 observations each per stream. In partial, four cell assignments change groups in each problem. The new group may have the same name on that problem. Replaced permutes all cells afresh on each task. The host keeps the pair, queries, response recoding, and corruption draws matched across conditions.','',
         f'Combined CPU seconds across methods were {time("primary"):.2f} for the first study and {time("repeat"):.2f} for the same draws with fixed controls. Primary predictions and accuracy matched across runs to 1e-9 on the stream averages. The repeat supplies secondary controls and adds no independent data. All arms share computations. No per-method speed comparison.','']
    for name in SETS:
        out += ['## '+name,'','| Method | 0 | 1 | 2 | 4 | 8 | 16 | 32 | Accuracy at 16 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        loss={}
        for arm in ARMS:
            v=[key[i,name,arm] for i in SEEDS]
            curves=np.array([json.loads(r['loss_curve']) for r in v])
            assert curves.shape==(12,7) and np.isfinite(curves).all()
            loss[arm]=curves[:,5]
            acc=np.mean([float(r['accuracy_16']) for r in v])
            out.append('| '+arm+' | '+' | '.join(f'{s:.4f}' for s in curves.mean(0))+f' | {acc:.4f} |')
        out+=['','Paired reduction in loss at 16 observations','']
        for a,b in [('local','global'),('local','fresh'),('local','frozen'),('practised','local'),('practised','fresh'),('local','fixed_125'),('local','fixed_375'),('local','fixed_750')]:
            z=loss[b]-loss[a]
            m=z.mean()
            d=2.200985*z.std(ddof=1)/np.sqrt(12)
            out.append(f'- {a} over {b} {m:+.4f} [{m-d:+.4f}, {m+d:+.4f}]')
        out.append('')
    return '\n'.join(out)+'\n'

if __name__=='__main__':
    if '--verify' not in sys.argv:
        save()
        OUT.write_text(report())
    if report()!=OUT.read_text(): raise ValueError('local report differs')
    print('Local exceptions report verified')
