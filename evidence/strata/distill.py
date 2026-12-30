"""Recreate beliefs from each protected prefix and deploy one finite register."""
import base64
import json
import lzma
import resource
import subprocess
import sys
from time import process_time,monotonic
import numpy as np
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import register as reg,pooled,compile as graph,host,teach,report
from .acquire import TMP,ROOT,GROUPS,BUYERS,sha

NAMES=('learned','initial','early','middle','scramble','static','dense','cluster','random',
       'blind','cut','sham','restore','complete','complete_mean')


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+r.ru_utime+r.ru_stime


def parameters(h):
    nets={}
    commitments={}
    for n,name in zip((0,*teach.STEPS),('initial','early','middle','learned')):
        models,r=teach.restore(h,n)
        nets[name]=models[0][0].eval()
        commitments[name]=r['digests'][0]
        if name=='learned':
            nets['scramble']=models[1][0].eval()
            commitments['scramble']=r['digests'][1]
    return nets,commitments


def code(z):
    return graph.build(z) if isinstance(z,list) else reg.build(z)


def posterior(d,cap):
    x=d['fits'][cap]
    raw,f=graph.normalize(d['paid'][:int(cap)])
    check(x['head']==f and x['paid']==sha(d['paid'][:int(cap)]))
    programs,masses,meter=pooled.bank(raw)
    check(all(v==x['solver'][k] for k,v in meter.items() if k!='predictions'))
    check(programs[x['solver']['selected']]==x['raw']['pooled'])
    return programs,masses,meter


def induce(d,cap,nets):
    x=d['fits'][cap]
    t=process_time()
    info={}
    if x['keep']:
        plans=dict.fromkeys(NAMES,graph.OLD)
        info['protected']=True
    else:
        programs,masses,meter=posterior(d,cap)
        base,lag=reg.features(programs,masses)
        info.update(protected=False,regenerate=process_time()-t,
            programs=sha(programs),mass=sha(masses),summary=digest(base.tobytes()+lag.tobytes()),
            slots={},work=meter)
        plans={}
        for name,net in nets.items():
            plans[name],info['slots'][name]=reg.learned(net,base,lag)
        plans['blind'],info['slots']['blind']=reg.learned(nets['learned'],base,np.zeros_like(lag))
        plans['static']=reg.dense(base)
        plans['dense']=reg.dense(base,lag)
        for name in ('cluster','random'):
            plans[name],info[name]=reg.classical(base,lag,random=name=='random')
        z=plans['learned']
        plans['cut']=reg.intervene(z,'cut')
        plans['sham']=reg.intervene(z,'sham')
        plans['restore']=reg.intervene(plans['sham'],'sham')
        check(plans['restore']==z)
        # Evaluate compression with an exhaustively enumerated posterior
        # only when it exists. Absent diagnostics are marked separately.
        e=d['exact']['fits'][cap]['stats']
        if e['complete']:
            a,g=reg.features(e['witnesses'],e['weights'])
            plans['complete'],info['slots']['complete']=reg.learned(nets['learned'],a,g)
            plans['complete_mean']=reg.dense(a,g)
        else:
            plans['complete']=plans['complete_mean']=None
    check(set(plans)==set(NAMES))
    hashes={k:digest(code(v).dump().encode()) if v is not None else None for k,v in plans.items()}
    check(hashes['learned']==hashes['restore'])
    wrong={}
    paid=d['paid'][:int(cap)]
    words=[w for w,y in paid]
    if not x['keep']:
        for name,z in plans.items():
            if z is None:
                continue
            y=reg.forecast(z,words)
            wrong[name]=int((y!=[v for w,v in paid]).sum())
        check(reg.forecast(plans['cut'],words).tolist()==reg.forecast(plans['static'],words).tolist())
    return dict(plans=plans,hashes=hashes,info=info,wrong=wrong,paid=sha(paid),cpu=process_time()-t)


def assess(paths,r):
    words=host.goals(r['group'])
    goals=[[q,host.read(r['ref'],r['head'],q)] for q in words]
    check(sha(goals)==r['goals'])
    cost={}
    for n in ('16','32'):
        codes=[]
        specs=[]
        indexes={}
        cases={}
        for b,d in paths.items():
            axes={}
            for cap in (['16'] if n=='16' else ['16','32']):
                result=d['fits'][cap]
                check(result['paid']==sha(r['paths'][b]['paid'][:int(cap)]))
                for method,v in result['plans'].items():
                    name=method+('32' if cap=='32' else '')
                    if v is None:
                        axes[name]=None
                        continue
                    raw=code(v).dump()
                    check(digest(raw.encode())==result['hashes'][method])
                    if raw not in indexes:
                        indexes[raw]=len(codes)
                        codes.append(raw)
                        specs.append(v)
                    axes[name]=indexes[raw]
            cases[b]=[r['paths'][b]['paid'][:int(n)],axes]
        t=cpu()
        reply=subprocess.run([sys.executable,'-m','strata.judge'],input=canonical([codes,cases,goals]),
                    stdout=subprocess.PIPE,check=True)
        scores,meter=json.loads(reply.stdout)
        cost[n]=dict(meter,all_cpu=cpu()-t)
        predicted={}
        for b,a in scores.items():
            d=paths[b]
            for name,v in a.items():
                i=cases[b][1][name]
                if i is None:
                    check(name.startswith('complete') and v['missing'])
                    continue
                check(v['hash']==digest(codes[i].encode()))
                if i not in predicted:
                    spec=specs[i]
                    y=reg.model.predict([spec],words)[0] if isinstance(spec,list) else reg.forecast(spec,words)
                    predicted[i]=digest((64-y if r['head'] else y).astype('u1').tobytes())
                check(v['pred']==predicted[i])
            for suffix in ([''] if n=='16' else ['','32']):
                check(a['learned'+suffix]==a['restore'+suffix])
                check(a['learned'+suffix]['pred']==a['sham'+suffix]['pred'])
                check(a['cut'+suffix]['pred']==a['static'+suffix]['pred'])
            if n=='32':
                check(all(a[k]==v for k,v in d['scores']['16'].items()))
            d['scores'][n]=a
    return cost


def unit(r,nets,commitments):
    t,start=cpu(),monotonic()
    paths={}
    for b in BUYERS:
        d=r['paths'][b]
        lock=induce(d,'16',nets)
        seal=sha(lock)
        late=induce(d,'32',nets)
        check(sha(lock)==seal)
        paths[b]=dict(fits={'16':lock,'32':late},seal=seal,scores={})
    meter=assess(paths,r)
    return dict(group=r['group'],kind=r['kind'],weights=commitments,goals=r['goals'],paths=paths,
          judge=meter,cpu=cpu()-t,wall=monotonic()-start,peak=resource.getrusage(0).ru_maxrss,
          child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def run(h,save=False):
    check(h in GROUPS)
    teach.configure()
    nets,public=parameters(h)
    rows=[]
    for r in report.read(h):
        p=TMP/f'live-{h}-{r["kind"]}.json'
        if not p.exists() and not save:
            commit_once(p,canonical(unit(r,nets,public)))
        row=json.loads(p.read_bytes())
        check((row['group'],row['kind'],row['weights'],row['goals'])==(h,r['kind'],public,r['goals']))
        check(all(v['seal']==sha(v['fits']['16']) for v in row['paths'].values()))
        rows.append(row)
        print(h,r['kind'],round(row['cpu'],3),flush=True)
    if save:
        logs=[json.loads(teach.path(h,n).with_suffix('.json').read_bytes()) for n in teach.STEPS]
        commit_once(ROOT/f'compiled-{h}.xz.b64',base64.b64encode(lzma.compress(canonical([logs,rows])))+b'\n')


if __name__=='__main__':
    archive=sys.argv[1]=='archive'
    for i in GROUPS if archive else map(int,sys.argv[1:]):
        run(i,archive)
