"""Preserve the invalid v1 run, separate the terminal perturbation from the real decision."""
from pathlib import Path
import resource
import sys
import numpy as np
from work.route import canonical,commit_once,digest
from rollup.practice import now,since
from lab.infix import orientation,apply_head
from lab.prefill import results,check
from lab.sparse_writes import build
from .host import goals,answers
from .select import recover,revision
from .screen import BUYERS,KINDS,load
from .late import alternatives,choose

NUM = tuple(str(n) for n in range(25,33))
BASE = ('16','24','32','replay','zero')
VALID = set(BASE)|{'swap'+n for n in NUM}


def repair(old,original):
    check(set(old)==set(BASE)|set(NUM) and len(old)==12)
    check(original['prefix']!=old['32']['prefix'] and 'y' in old['32'] and 'y' not in original)
    picks = {('swap'+k if k in NUM else k):v for k,v in old.items()}
    picks['32'] = original
    check(set(picks)==VALID and len(picks)==13)
    check(all(picks['swap'+k]==old[k] for k in NUM))
    return picks


def reindex(root,b,g,k,nets):
    name = f'{g}-{k}.json'
    prior = load(root/'controls'/f'{b}-{name}')[0]
    tape = load(root/'buy'/b/name)[0]['tape']
    frozen = load(root/'select'/b/name)[0]
    check(prior['tape']==frozen['tape']==digest(canonical(tape)))
    orig = choose(nets,tape['x'],tape['y'])
    lock = frozen['locks']['32']
    check(orig==dict(prefix=lock['prefix'],graph=lock['graphs']['live'],stats=lock['stats']['live']))
    picks = repair(prior['picks'],orig)
    for tag,x in alternatives(tape['x'])[0].items():
        rec = picks['swap'+tag if tag in NUM else tag]
        check(digest(canonical([x,rec['y']]))==rec['prefix'])
    return dict(prior=digest(canonical(prior)),tape=prior['tape'],picks=picks,substitutes=prior['substitutes'])


def fresh(root,b,g,k,src):
    name = f'{g}-{k}.json'
    t = load(root/'buy'/b/name)[0]['tape']
    old = load(root/'judge32'/b/name)[0]
    early = load(root/'judge16'/b/name)[0]
    check(digest(canonical(t))==src['tape'] and set(src['picks'])==VALID)
    tests = goals(g)
    truth = np.asarray(answers(g,k,tests))
    arms = {('swap'+k if k in NUM else k):v for k,v in alternatives(t['x'])[0].items()}
    check(set(arms).isdisjoint(('16','24','32')))
    out = {}
    for key,entry in src['picks'].items():
        x = arms[key] if key in arms else t['x'][:int(key)]
        y = entry['y'] if key in arms else t['y'][:int(key)]
        check(entry['prefix']==digest(canonical([x,y])) and answers(g,k,x)==y)
        raw = build(entry['graph']['model']).dump()
        check(entry['graph']['sha']==digest(raw.encode()))
        rev,cost = orientation(results(raw,x),y)
        z = apply_head(results(raw,tests),rev)
        if key in ('16','32'):
            ref = (old if key=='32' else early)['scores']['live-'+key]
            check(z.tolist()==ref['answers'] and cost==ref['paid'] and rev==ref['flag'])
        out[key] = dict(sha=entry['graph']['sha'],paid=cost,flag=rev,hits=int((z==truth).sum()),
                        answers=z.tolist())
    return dict(lock=digest(canonical(src)),truth=digest(canonical(truth.tolist())),grades=out)


def run(root,phase):
    check(phase in ('replacement','followup'))
    stamp = revision()
    for f in ('prefill/late.py','prefill/late.md','prefill/judge.py'):
        stamp[f] = digest(Path(f).read_bytes())
    check(load(root/'controls/key')==stamp)
    stamp['prefill/late_recover.py'] = digest(Path('prefill/late_recover.py').read_bytes())
    folder = root/phase
    folder.mkdir(exist_ok=True,parents=True)
    commit_once(folder/'key',canonical(stamp))
    if phase=='replacement':
        nets = recover(root)
    else:
        check(load(root/'replacement/key')==stamp)
        check(len(list((root/'replacement').glob('*.json')))==240)
    for b in BUYERS:
        for g in range(16):
            for k in KINDS:
                file = f'{b}-{g}-{k}.json'
                if (folder/file).exists():
                    continue
                t = now()
                if phase=='replacement':
                    data = reindex(root,b,g,k,nets)
                else:
                    data = fresh(root,b,g,k,load(root/'replacement'/file)[0])
                bill = dict(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                commit_once(folder/file,canonical([data,bill]))
            print(b,phase,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
