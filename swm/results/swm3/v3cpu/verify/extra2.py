import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import stream as ST, precision as PR, bodies as BO
from common import *
from scipy import stats
D=ST.D
two=lambda w,s_,g:D[w,s_,g,'stream']['operation'] in ('angle','nearer')
print('angle+nearer only: over within',ST.contrast('stream','within',cond=two)); print('   over swap',ST.contrast('stream','swap',cond=two)); print('   over grouped',ST.contrast('stream','grouped',cond=two))
def p(v): v=np.array(v); return stats.ttest_1samp(v,0).pvalue
tr=lambda f:[np.mean([f(o,k) for o in PR.OPS]) for k in (1,2,3,4)]
c=PR.cell
for g in ('true pairs','found'):
    print(g,'p D1',p(tr(lambda o,k:c(o,k,1,g,'loosened')-c(o,k,16,g,'loosened'))),'p D2',p(tr(lambda o,k:c(o,k,16,g,'climbed')-c(o,k,16,g,'loosened'))))
b=BO.cell
for x,y in (('learned','random'),('random, long','random')): print(x,y,'p trainings',p(tr(lambda o,k:b(o,k,'true pairs',y)-b(o,k,'true pairs',x))))
_,_,w,t4=ST.contrast('stream','within',ret=True); print('stream p',p(t4),p(w)); _,_,w,t4=ST.contrast('stream','recent',ret=True); print('recent p',p(t4),p(w))
print('precision: unchanged new-restart max',max(abs(r['new']-r['restart']) for r in PR.S if r['arm']=='unchanged'),'other arms mean abs',np.mean([abs(r['new']-r['restart']) for r in PR.S if r['arm'] not in('unchanged','unchanged, other name')]))
print('bodies: unchanged new-restart max',max(abs(r['new']-r['restart']) for r in BO.S if r['arm']=='unchanged'))
# pairs vs operation, 2x2 at 16 origins
print('pairs given body16',s(t(tr(lambda o,k:c(o,k,16,'found','loosened')-c(o,k,16,'true pairs','loosened')))),'pairs given true op',s(t(tr(lambda o,k:c(o,k,0,'found','true')-c(o,k,0,'true pairs','true')))))
print('new-row use: learned minus blind',BO.con('learned','learned',m='new',m2='replay')[:30])
