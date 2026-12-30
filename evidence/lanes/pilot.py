"""Complete the routing pilot. No future comparisons in the fitting interface."""
import base64
import json
import lzma
import resource
import subprocess
import sys
from time import process_time,monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import acquire,buyer,cold,host,inspect_fit as audit,equivalence
from .acquire import ROOT,TMP,BUYERS,GROUPS
from .buyer import sha
from .compile import build,encode


def cpu():
    u=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+u.ru_utime+u.ru_stime


def fit(rows):
    norm,head=buyer.normalize(rows)
    tick=process_time()
    spec,stats=cold.solve(norm)
    code=cold.build(spec).dump()
    errors=sum(cold.predict(spec,[a,b])!=y for a,b,y in norm)
    check(stats['empty'] or not errors)
    return dict(paid=sha(rows),spec=spec,stats=stats,head=head,hash=digest(code.encode()),
                errors=errors,cpu=process_time()-tick)


def configs(path,n,reference):
    plans={'reference':reference,'sentinel':'sentinel'}
    for cap in (['16'] if n==16 else ['16','32']):
        suffix='' if cap=='16' else cap
        for name,g in path['cap'][cap]['graphs'].items():
            plans[name+suffix]=g
        plans['functional'+suffix]=path['functional'][cap]['spec']
    if n==32:
        plans['chronological']=path['revision']['selected']
    return plans


def compile_plan(name,g):
    if g is None:
        return None,None
    if name.startswith('functional'):
        return cold.build(g),audit.functional_key(g)
    if name=='sentinel':
        return audit.sentinel(),None
    return build(g),equivalence.signature(g)


def judge(paths,reference,flip,tests):
    goals=[[encode(q),host.answer(reference,flip,q)] for q in tests]
    queries=audit.masks(tests)
    truth=equivalence.signature(reference)
    stats={}
    for n in (16,32):
        codes=[]
        known={}
        programs=[]
        cases={}
        for b,d in paths.items():
            axes={}
            for name,g in configs(d,n,reference).items():
                vm,key=compile_plan(name,g)
                if vm is None:
                    axes[name]=None
                    continue
                code=vm.dump()
                if code not in known:
                    known[code]=len(codes)
                    codes.append(code)
                    programs.append((vm,key))
                axes[name]=known[code]
                check(programs[axes[name]][1]==key)
            cases[b]=[d['paid'][:n],axes]
        tick=cpu()
        result=subprocess.run([sys.executable,'-m','lanes.judge'],input=canonical([codes,cases,goals]),
                              stdout=subprocess.PIPE,check=True)
        scores,record=json.loads(result.stdout)
        stats[str(n)]=dict(record,all_cpu=cpu()-tick)
        exact={}
        for b,s in scores.items():
            d=paths[b]
            cap=str(n)
            check(s['reference']['iid'][0]==s['reference']['ties'][0]==512)
            check(s['sentinel']['iid'][0]==s['sentinel']['ties'][0]==0)
            for name,i in cases[b][1].items():
                out=s[name]
                check(out['head']==flip)
                if i is None or name=='sentinel':
                    continue
                check(out['hash']==digest(codes[i].encode()))
                if i not in exact:
                    exact[i]=audit.compare(*programs[i],truth,queries,flip,out)
                out['exact']=exact[i]
            suffix='' if n==16 else cap
            check(all(s[k+suffix]['hash']==v for k,v in d['cap'][cap]['exports'].items()))
            check(s['functional'+suffix]['hash']==d['functional'][cap]['hash'])
            if n==32:
                check(all(s[k]==v for k,v in d['scores']['16'].items()))
                if all(m['structural']['complete'] for m in d['cap'].values()):
                    check(s['chronological']==s['unprotected32'])
            d['scores'][cap]=s
    return sha(goals),stats


def unit(h,k):
    tick,t=cpu(),monotonic()
    ref,flip=host.draw(h)[k]
    paths={}
    for b in BUYERS:
        d=acquire.read(h,k,b)
        for i,entry in enumerate(d['session']['log'],8):
            check(entry['prefix']==sha(d['paid'][:i]) and entry['query']==d['paid'][i][:2])
            check(entry['seal']==sha({x:entry[x] for x in ('prefix','query','decision')}))
        for a,c,y in d['paid']:
            check(host.answer(ref,flip,[a,c])==y)
        d['functional']={str(n):fit(d['paid'][:n]) for n in (16,32)}
        d['scores']={}
        paths[b]=d
    tests=host.stream(h,'goals',512,4)+host.stream(h,'ties',512,4,True)
    final={sha(q[-2:]) for q in tests}
    check(len(final)==1024 and not final.intersection(sha(q[:2]) for d in paths.values() for q in d['paid']))
    goals,stats=judge(paths,ref,flip,tests)
    return dict(group=h,kind=k,graph=ref,head=flip,goals=goals,public=sha(host.public(h)),paths=paths,
           judge=stats,cpu=cpu()-tick,wall=monotonic()-t,peak=resource.getrusage(0).ru_maxrss,
           child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def run(h,archive=False):
    check(h in GROUPS)
    data=[]
    for k,(g,f) in host.draw(h).items():
        p=TMP/f'case-{h}-{k}.json'
        if not archive and not p.exists():
            commit_once(p,canonical(unit(h,k)))
        r=json.loads(p.read_bytes())
        check((r['group'],r['kind'],r['graph'],r['head'])==(h,k,g,f))
        for b,d in r['paths'].items():
            check(all(d[a]==v for a,v in acquire.read(h,k,b).items()))
        data.append(canonical(r)+b'\n')
        print(h,k,round(r['cpu'],3),flush=True)
    if archive:
        commit_once(ROOT/f'pilot-{h}.xz.b64',base64.b64encode(lzma.compress(b''.join(data)))+b'\n')


if __name__=='__main__':
    save=sys.argv[1]=='archive'
    for h in GROUPS if save else map(int,sys.argv[1:]):
        run(h,save)
