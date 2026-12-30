"""Decompose every 16 to 32 loss on the active recorded tapes."""
from recount import *
data=[json.loads(s) for s in open('study.jsonl')][3:]
images=load_sample_images().images
hard=[r for r in data if r['law']=='hard']
for pol in ['blind','disagree','passive']:
    diffs=[u['report']['16'][0]['live']-v['report']['16'][0]['live']
           for u,v in zip([r for r in hard if r['policy']=='active'],
                          [r for r in hard if r['policy']==pol])]
    print(pol,Counter(np.sign(diffs).tolist()),sum(diffs))
for r in hard:
    if r['policy']!='active':continue
    i,j=r['programs']['live'],r['cold']['32']
    if i==j:continue
    print('site seed',r['site'],r['seed'],'lock',i,patterns()[i],'cold',j,patterns()[j])
    x,y=source(images[r['site']],r['seed'],'hard')
    pair=decode(r['groups'],x)
    for k in [i,j]:
        pred=refit(pair,k,y,r['tape'][:16])
        print('program',k,'errors 1:16 17:32 test',
              [int((pred[z]!=y[z]).sum()) for z in
               (r['tape'][:16],r['tape'][16:],np.arange(72,200))],
              'inverted at 32',int(np.sum(pred!=refit(pair,k,y,r['tape']))))
