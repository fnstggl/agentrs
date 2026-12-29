import json,numpy as np
from scipy import stats
D='/tmp/claude-0/s/586355047453/scratchpad/verify_compound1/'
R=[json.loads(l) for l in open(D+'scratch.jsonl')]
def iv(d): d=np.array(d);n=len(d);q=stats.t.ppf(.975,n-1)*d.std(ddof=1)/n**.5; return f'{d.mean():+.4f} [{d.mean()-q:+.4f},{d.mean()+q:+.4f}] {int((d>0).sum())}/{n}'
print(len(R),'kinds',[r['kind'] for r in R],'sec',{a:round(np.mean([r['sec'][a] for r in R])) for a in R[0]['sec']})
print('max |own rerun - stored|',max(abs(r['loss']['own'][m]-r['stored']['after 16'][m]) for r in R for m in ('128','1024')))
for r in R: r['best scratch']={m:(r['loss']['rival'][m] if r['kept']['rival']<r['kept stored']['scratch, triples'] else r['stored']['scratch, triples'][m]) for m in ('128','1024')}
for m in ('128','1024'):
    s=lambda a:np.array([r['stored'][a][m] for r in R]); l=lambda a:np.array([r['loss'][a][m] for r in R]); b=np.array([r['best scratch'][m] for r in R])
    print(m,'means: own',s('after 16').mean().round(4),'triples',s('scratch, triples').mean().round(4),'rival',l('rival').mean().round(4),'best scratch',b.mean().round(4),'inner only',l('own, inner words only at its places').mean().round(4),'raw strong',s('raw, strong').mean().round(4),'true',s('true').mean().round(4))
    print('  own over stored triples',iv(s('scratch, triples')-s('after 16'))); print('  own over rival',iv(l('rival')-s('after 16'))); print('  own over best scratch',iv(b-s('after 16'))); print('  rival over triples',iv(s('scratch, triples')-l('rival')))
    print('  own over inner only',iv(l('own, inner words only at its places')-s('after 16'))); print('  foreign over rival',iv(l('rival')-s('foreign')))
o=np.array([r['loss']['own, strong']['1024'] for r in R]); v=np.array([r['loss']['rival, strong']['1024'] for r in R]); w=np.array([r['stored']['raw, strong']['1024'] for r in R])
print('strong readers, 1024: own',o.mean().round(4),'rival',v.mean().round(4),'raw',w.mean().round(4)); print('  own over rival',iv(v-o)); print('  own over raw',iv(w-o)); print('  rival over raw',iv(w-v))
