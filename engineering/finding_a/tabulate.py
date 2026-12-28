"""Stream-paired descriptive intervals and one-sided exact sign tests."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import binomtest, t

def contrast(x):
    positive = int((x>0).sum())
    n = len(x)
    half = t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)
    p = binomtest(positive,n,.5,alternative='greater').pvalue
    print(f'{x.mean():.5f} [{x.mean()-half:.5f}, {x.mean()+half:.5f}] {positive}/{n} p={p:.5g}')

def table(path):
    data = json.loads(Path(path).read_text())
    entries = data['streams']
    print('Budgets', data['budgets'], 'CPU s', sum(e['cpu'] for e in entries))
    if 'overlap' in entries[0]:
        for f in ['overlap','trust']:
            print(f,{k: round(float(np.mean([e[f][k] for e in entries])),4) for k in entries[0][f]})
    for f,arms in entries[0]['errors'].items():
        print(f)
        vals = {k:np.array([e['errors'][f][k] for e in entries]) for k in arms}
        for k,array in vals.items():
            print(k,np.round(array.mean(0),5))
        if 'raw' in arms:
            for a,b in [('32','128'),('128','512'),('512','2048'),('2048','8192'),
                        ('raw','8192'),('broken','8192'),('true','8192')]:
                print(a,b,end=' ')
                contrast((vals[a]-vals[b])[:,data['budgets'].index(32)])
            print('late vs early gain over raw',end=' ')
            contrast((vals['raw']-vals['8192'])[:,5] - (vals['raw']-vals['8192'])[:,2])
    return data


def contrast_table(data):
    rows = data['streams']
    for code in ('fit_cpu','labels'):
        print(code,{k: round(float(np.mean([row[code][k] for row in rows])),4) for k in rows[0][code]})
    for f in rows[0]['errors']:
        vals = {k:np.asarray([row['errors'][f][k] for row in rows]) for k in rows[0]['errors'][f]}
        print(f)
        for a,b in [('original','paired'),('original','b2048'),('original','b8192'),
                    ('b32','b8192'),('b32','b128'),('b128','b512'),('b512','b2048'),
                    ('b2048','b8192'),('p8192','b8192'),('fixed_raw','b8192'),
                    ('b_wrong_weights','b8192'),('b_uniform','b8192')]:
            print(a,b,end=' ')
            contrast((vals[a]-vals[b])[:,3])
        for a in ('original','fixed_raw','b32'):
            print('late gain over',a,end=' ')
            contrast((vals[a]-vals['b8192'])[:,3] - (vals[a]-vals['b8192'])[:,1])



def calibrations(data):
    rows = data['streams']
    for f in ('switch','wave'):
        vals = {k:np.asarray([row['errors'][f][k] for row in rows]) for k in rows[0]['errors'][f]}
        for mode in ('original','related','recurring'):
            print(f,mode)
            names = [mode+str(c)+'_direct' for c in data['counts']]
            for a,b in list(zip(names,names[1:]))+[(names[0],names[-1]),('ensemble',names[-1]),('fixed_raw',names[-1])]:
                print(a,b,end=' ')
                contrast((vals[a]-vals[b])[:,2])
            for a in ('ensemble',names[0]):
                print('late gain over',a,end=' ')
                contrast((vals[a]-vals[names[-1]])[:,2] - (vals[a]-vals[names[-1]])[:,0])

def gate_contrasts(data):
    for f in ('switch','wave'):
        print(f)
        rows=data['streams']
        vals={k:np.array([r['errors'][f][k] for r in rows]) for k in rows[0]['errors'][f]}
        for a in ('early8192','blind8192','freeze8','ensemble','full32'):
            diff=vals[a]-vals['full8192']
            print(a,'minus full at 32',end=' ')
            contrast(diff[:,3])
            print('advantage change between 8 and 32',end=' ')
            contrast(diff[:,3]-diff[:,0])
        print('change with practice in full vs early at 32',end=' ')
        contrast((vals['early8192']-vals['full8192']-vals['early32']+vals['full32'])[:,3])

def replay_table(base,rep):
    for f in ('switch','wave'):
        assert [v['seed'] for v in base['streams']]==[r['seed'] for r in rep]
        print(f)
        last=np.array([v['errors'][f]['related8192_direct'][2] for v in base['streams']])
        names=[str(n)+'_direct' for n in base['counts'][:-1]]
        x=[np.array([v['errors'][f][n] for v in rep]) for n in names]+[last]
        print('constant penalty per example',np.mean(x,axis=1).round(6))
        for a,b in zip(x,x[1:]):
            contrast(a-b)
        print('32 replayed vs 8192 unique',end=' ')
        contrast(x[0]-last)

if __name__=='__main__':
    info=table(sys.argv[1])
    first=info['streams'][0]
    if 'fit_cpu' in first:
        contrast_table(info)
    elif 'times' in first:
        calibrations(info)
        if len(sys.argv)>2:
            replay_table(info,json.loads(Path(sys.argv[2]).read_text()))
    elif 'full8192' in first['errors']['switch']:
        gate_contrasts(info)
