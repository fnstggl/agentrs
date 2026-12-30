"""One writer per unit, reproducible policy/replay/clean-refit campaign from evidence/."""
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import resource
import subprocess
import sys
import time

import numpy as np
from lab.graph import Program, check
from lab import g2_live as live
from lab.scoped import compile_vm, context, mask, predict, fit
from . import document
from .teach import load, hash_model
from .route import HERE, canonical, digest, commit_once, atomic, require

ARMS = ['information','planner','coverage','random','disagreement','permanent',
        'live0','live100','live1000','live10000','flat','narrow','iterate','scrambled',
        'one','cut','withhold','invert','blind']
CAPS = (16,32)
CACHE = HERE/'.cache'/'panel'
NETS = lru_cache(None)(load)


def settings(arm):
    check(arm in ARMS)
    if arm.startswith('live'):
        return 'live', NETS('live',int(arm[4:])), {}
    if arm in ('flat','narrow','iterate','scrambled'):
        return 'live',NETS(arm,1000),{}
    if arm in ('one','cut','blind'):
        return arm,NETS('live',1000),{}
    if arm in ('withhold','invert'):
        return 'live',NETS('live',1000),dict(feedback=arm)
    if arm=='permanent':
        return 'information',None,dict(permanent=True)
    return arm,None,{}


def intervention(raw, cut):
    # Only compiler-emitted opcodes. Insert one equivalent read for the
    # sham, instead of the older register read used by the intervention.
    obj = json.loads(raw)
    ops = obj['nodes']
    pos = {'write':(2,), 'select':(1,2,3), 'compare':(1,2), 'read':(),
           'input':(), 'constant':()}
    node = next(z for z in ops if z[0]=='select' and ops[z[2]][0]=='read'
                and ops[z[3]][0]=='read' and ops[z[2]][1]==0 and ops[z[3]][1]==3)
    for row in ops:
        for i in pos[row[0]]:
            row[i] += 1
    ops.insert(0,['read',int(cut)])
    node[2] = 0
    obj['out'] += 1
    return Program(obj).dump()


def isolated(raw, data, words):
    def one(n):
        payload = canonical([raw,data[:n],words])
        proc = subprocess.run([sys.executable,'-I','-B','-S',str(HERE/'refit_child.py')],
                              input=payload,stdout=subprocess.PIPE,check=True)
        r = json.loads(proc.stdout)
        require(r['graph']==digest(raw.encode()),'child hash')
        return r
    return {str(n): one(n) for n in CAPS}


def investigate(case,arm,record=None):
    policy,net,opts = settings(arm)
    before = hash_model(net) if net is not None else None
    events = []
    tape = []
    def ask(w):
        x = context(w)
        check(len(events)==len(tape)+1 and events[-1]['x']==x)
        if record is None:
            y = document.buy(case,w)
        else:
            expected,y = record[len(tape)]
            require(expected==x,'diverged action')
        tape.append([x,y])
        return y
    examples = document.examples(case,0)
    r = live.run(examples,ask,events.append,policy,net,swap=1,**opts)
    if net is not None:
        require(hash_model(net)==before,'prior changed')
    return r,events,tape,before


def unit(case,arm):
    t = time.process_time()
    result,events,tape,prior = investigate(case,arm)
    elapsed = time.process_time()-t
    t = time.process_time()
    replica = investigate(case,arm,tape)
    replayed = time.process_time()-t
    check(len(tape)==24 and len(events)==24)
    first = canonical([result,events,tape,prior])
    second = canonical(replica)
    require(first==second,'replay diverged')
    if arm=='live1000':
        commit_once(CACHE/f'{case}.full',first)
    data = result['data']
    rows = [(context(w),y) for w,y in data]
    swapped = set(Random(1099).sample(range(64),32))
    held = [document.fresh(x,7913,int(x in swapped)) for x in range(64)]
    target = sum(document.render(case,w)<<x for x,w in enumerate(held))
    check(not set(held).intersection(w for w,_ in data))
    def quality(tree,n):
        pred = mask(tree)
        return 64-(predict(pred,fit(pred,rows[:n]))^target).bit_count()
    def grades(deployment):
        return [64-(deployment[str(n)]['bits']^target).bit_count() for n in CAPS]
    def fixed(tree):
        return [quality(tree,n) for n in CAPS]
    g = live.grammar()
    snaps = result['snapshots']
    chosen = result['freeze']
    raw = compile_vm(chosen)
    check(snaps[16]['sha']==digest(raw.encode()))
    deployment = isolated(raw,data,held)
    scores = dict(live=grades(deployment),replay=fixed(replica[0]['freeze']),base=fixed(0))
    require(scores['live']==scores['replay']==fixed(chosen),'runtime disagreement')
    inter = {}
    if arm in ('information','live1000','live10000'):
        for label,vm in [('cut',intervention(raw,True)),('sham',intervention(raw,False)),
                         ('restore',compile_vm(snaps[16]['tree']))]:
            inter[label] = isolated(vm,data,held)
            scores[label] = grades(inter[label])
        check(scores['live']==scores['restore']==scores['sham'])
        check(inter['restore']==deployment)
    # Same data, different clocks. Record before full-32 re-selection.
    for mode in ('full','once','library'):
        t16 = live.pooled(rows[:16],mode)[0]
        t32 = live.pooled(rows,mode)[0]
        scores[mode] = fixed(g.tree(t16[0]))
        scores[mode+'32'] = [scores[mode][0], quality(g.tree(t32[0]),32)]
        if mode == 'full':
            scores['random'] = fixed(g.tree(Random(401).choice(t16)))
            scores['reverse'] = fixed(g.tree(t16[-1]))
    scores['reopen'] = [scores['live'][0],quality(snaps[32]['tree'],32)]
    scores['shared_first'] = fixed(g.tree(min(snaps[16]['slots'])))
    exposure = {n:quality(z['tree'],n) for n,z in snaps.items()}
    ref = target ^ (((1<<64)-1) if rows[0][1] else 0)
    exact = g.indices.get(ref)
    check(exact is not None)
    info = dict(available=bool(exact in live.pooled(rows[:16])[0]),
                retained=exact in snaps[16]['slots'], chosen=ref==mask(chosen),
                consistent=snaps[16]['count'])
    return dict(case=case,arm=arm,tape=tape,freeze=chosen,deployment=deployment,
                interventions=inter,units=result['units'],scores=scores,curve=exposure,
                provenance=info,live_sha=digest(first),replay_sha=digest(second),
                prior=prior,work=snaps[32]['work'],cpu=[elapsed,replayed],
                bytes=len(raw),log_bytes=len(first),forecast=[e['forecast'] for e in events],
                slots16=snaps[16]["slots"],snapshots={str(n):v["tree"] for n,v in snaps.items()})


def signature():
    code = ['work/'+p+'.py' for p in ['trial','document','teach','refit_child']]
    code += ['lab/'+p+'.py' for p in ['g2_live','graph','scoped','scoped_net']]
    return digest(canonical({p:digest(Path(p).read_bytes()) for p in code}))


def campaign(arms=ARMS):
    CACHE.mkdir(exist_ok=True)
    sig = signature()
    for arm in arms:
        for case in range(16):
            path = CACHE/f'{arm}-{case}.json'
            if not path.exists():
                before,cpu,wall = resource.getrusage(-1).ru_utime,time.process_time(),time.monotonic()
                row = unit(case,arm)
                row.update(code=sig,total_cpu=time.process_time()-cpu,wall=time.monotonic()-wall,
                           child_user=resource.getrusage(-1).ru_utime-before,peak=resource.getrusage(0).ru_maxrss)
                commit_once(path,canonical(row))
            r = json.loads(path.read_bytes())
            require((r['case'],r['arm'],r['code'])==(case,arm,sig),'foreign checkpoint')
            yield r


if __name__ == '__main__':
    data = []
    for row in campaign():
        data.append(row)
        if row['case']==15:
            print(row['arm'],np.sum([r['scores']['live'] for r in data[-14:]],axis=0),flush=True)
    commit_once(HERE/'panel.jsonl', b''.join(canonical(r)+b'\n' for r in data))
