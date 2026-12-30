"""Blind scoring of every protected, unprotected and newly rebuilt program."""
import base64
import json
import lzma
import subprocess
import sys
import resource
from time import monotonic,process_time
from lab.graph import Program,check
from work.route import canonical,commit_once,digest
from . import acquire,checkpoint,model,soft,compile as graph
from .acquire import ROOT,TMP,GROUPS,BUYERS,host,sha


def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+r.ru_utime+r.ru_stime


def roles(d,n,ref):
    specs={'reference':ref}
    for cap in (['16'] if n==16 else ['16','32']):
        suffix='' if cap=='16' else cap
        f=d['fits'][cap]
        for name,g in f['graphs'].items():
            specs[name+suffix]=g
        for name in ('soft','exact'):
            r=d[name]['fits'][cap]
            specs[name+suffix]=graph.OLD if r['keep'] else r['spec']
            specs['raw_'+name+suffix]=r['spec']
    return specs


def compile_all(paths,n,ref):
    codes=[]
    programs=[]
    saved={}
    cases={}
    for b,d in paths.items():
        axes={}
        for name,g in roles(d,n,ref).items():
            if g is None:
                axes[name]=None
                continue
            vm=soft.build(g) if isinstance(g,dict) else graph.build(g)
            code=vm.dump()
            if code not in saved:
                saved[code]=len(codes)
                codes.append(code)
                programs.append(g)
            axes[name]=saved[code]
        cases[b]=[d['paid'][:n],axes]
    return codes,programs,cases


def complete(s,spec,ref,flip,words):
    if isinstance(spec,dict):
        y=soft.batch(spec,words)
        verdict=dict()
    else:
        y=model.predict([spec],words)[0]
        w=graph.separate(spec,ref)
        if w:
            check(graph.build(spec).run(w)[-1]!=host.read(ref,0,w))
        verdict=dict(equivalent=w is None,witness=None if w is None else w[0],
                     effective=sha(graph.key(spec)),mode=spec[2])
    check(s['pred']==digest((64-y if flip else y).astype('u1').tobytes()))
    return verdict


def grade(paths,ref,flip,words):
    goals=[[q,host.read(ref,flip,q)] for q in words]
    stats={}
    for n in (16,32):
        codes,specs,cases=compile_all(paths,n,ref)
        tick=cpu()
        result=subprocess.run([sys.executable,'-m','strata.judge'],input=canonical([codes,cases,goals]),
                              stdout=subprocess.PIPE,check=True)
        scores,meter=json.loads(result.stdout)
        cap=str(n)
        stats[cap]=dict(meter,all_cpu=cpu()-tick)
        memo={}
        for b,s in scores.items():
            d=paths[b]
            check(s['reference']['iid']==s['reference']['smooth']==[512,0])
            for name,i in cases[b][1].items():
                out=s[name]
                check(out['head']==flip)
                if i is None:
                    check(out['hash'] is None and out['missing'])
                    continue
                check(out['hash']==digest(codes[i].encode()))
                if i not in memo:
                    memo[i]=complete(out,specs[i],ref,flip,words)
                out.update(memo[i])
            suffix='' if n==16 else cap
            check(all(s[k+suffix]['hash']==v for k,v in d['fits'][cap]['exports'].items()))
            for arm in ('exact','soft'):
                c=d[arm]['fits'][cap]
                for prefix in ('','raw_'):
                    check(s[prefix+arm+suffix]['hash']==c[prefix+'hash'])
            if n==32:
                check(all(s[k]==v for k,v in d['scores']['16'].items()))
            d['scores'][cap]=s
    return sha(goals),stats


def unit(h,k):
    tick,t=cpu(),monotonic()
    ref,flip=host.group(h)[k]
    paths={}
    for b in BUYERS:
        d=acquire.read(h,k,b)
        check(all(host.read(ref,flip,q)==v for q,v in d['paid']))
        for name in ('soft','exact'):
            d[name]=checkpoint.read(name,h,k,b,d)
        d['scores']={}
        paths[b]=d
    words=host.goals(h)
    check(len({sha(w) for w in words})==1024)
    goals,stats=grade(paths,ref,flip,words)
    return dict(group=h,kind=k,ref=ref,head=flip,paths=paths,goals=goals,
             judge=stats,cpu=cpu()-tick,wall=monotonic()-t,peak=resource.getrusage(0).ru_maxrss,
             child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def run(h,archive=False):
    check(h in GROUPS)
    data=[]
    for k,(g,f) in host.group(h).items():
        p=TMP/f'case-{h}-{k}.json'
        if not archive and not p.exists():
            commit_once(p,canonical(unit(h,k)))
        r=json.loads(p.read_bytes())
        check((r['group'],r['kind'],r['ref'],r['head'])==(h,k,g,f))
        for b,d in r['paths'].items():
            check(all(d[key]==val for key,val in acquire.read(h,k,b).items()))
            for name in ('soft','exact'):
                check(d[name]==checkpoint.read(name,h,k,b,d))
        data.append(canonical(r)+b'\n')
        print(h,k,round(r['cpu'],3),flush=True)
    if archive:
        commit_once(ROOT/f'pilot-{h}.xz.b64',base64.b64encode(lzma.compress(b''.join(data)))+b'\n')


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    for i in GROUPS if save else map(int,sys.argv[1:]):
        run(i,save)
