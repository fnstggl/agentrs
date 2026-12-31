"""Independent scoring process for the diagnostic branches, including every no edit."""
import sys
import numpy as np
from lab.condition import execute
from .records import archive,read,require,eligible,canonical,digest,measure
from .later import trials,special,extra_archive,extra_read
from .grade import score
from .release import expand
from .host import monitor


def judge(t,trial,goal,extra):
    require(trial['sha']==t['sha']==digest(canonical([t['x'],t['y']])),'tape')
    original=trial['source']
    outputs={}
    def test(v,x,y,fee):
        raw=expand(v['raw'])
        require(digest(raw.encode())==v['sha'],'executable')
        if v['sha'] not in outputs:
            outputs[v['sha']]=execute(raw,goal['x'])
        ok=eligible(fee) and eligible(t['cost'],10)
        q=score(execute(raw,x),outputs[v['sha']],y,goal,ok)
        return dict(q,artifact=v['sha'],edit=v['index'],changed=v['sha']!=original['sha'])
    rows={}
    for branch,(x,y) in trials(t,extra).items():
        marks={}
        for n in (24,32):
            z=trial['branches'][branch][str(n)]
            a,d=x[:n],y[:n]
            require(z['prefix']==digest(canonical([a,d])),'prefix')
            new=z['fresh']
            first=test(original,a,d,original['cost'])
            fresh=test(new,a,d,z['fresh_cost'])
            vals=[float(np.logaddexp.reduce(q['ll'])-np.log(6)) for q in (first,fresh)]
            use=vals[1]>vals[0]
            require(z['choice']==dict(support=vals,replaced=use),'criterion')
            revised=test(new if use else original,a,d,z['revised_cost'])
            marks[str(n)]=dict(frozen=first,fresh=fresh,revised=revised)
        rows[branch]=marks
    return rows


def unit(t,trial,goal,extra=False):
    d,c=measure(judge,t,trial,goal,extra)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],rows=d,cost=c)


def special_grade(g,values):
    x=np.random.default_rng(g+200000).integers(36,size=(128,24)).tolist()
    results=[]
    for item in values:
        t=item['tape']
        k=t['k']
        env=special(item['r'],k,item['change'])
        z=[monitor(env,w) for w in x]
        goal=dict(x=x,z=z,a=50,b=34)
        marked=unit(t,item['fit'],goal,True)
        truth=[monitor(env,w) for w in t['x']]
        if item['change']:
            require(prior[:24]==truth[:24] and prior[24][0]==-truth[24][0]!=0,'first separation')
        else:
            prior=truth
        results.append(dict(marked,truth=digest(canonical(goal)),r=item['r'],change=item['change']))
    return results


if __name__=='__main__':
    if sys.argv[1]=='common':
        ts=read('tapes-horizon')
        q=read('late')
        goals=read('goals')
        archive('late-grade',lambda g,k:unit(ts[g,k],q[g,k],goals[g,k]))
    else:
        require(sys.argv[1]=='twins','mode')
        ts={z['g']:z['rows'] for z in extra_read('twins')}
        extra_archive('twins-grade',lambda g:special_grade(g,ts[g]))
