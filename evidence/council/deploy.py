"""Construct paid-prefix programs. Never import the goal generator or judge."""
import json
import sys
from lab.council import build
from .interface import history
from .records import CACHE, ROOT, read, archive, measure, digest, require, canonical, commit_once, path
from .proposals import NAMES, code, decode, generate, rank, setup

EDITS = dict(cut='vote',clock='history',sham='sham')
LABELS = (*NAMES,'union','direct','evidence','cut','clock','sham','restore')


def bill(*terms):
    return dict(cpu=sum(t['cpu'] for t in terms),wall=sum(t['wall'] for t in terms),
                kib=max(t['kib'] for t in terms))


def decide(label,section):
    default = label if label in section['banks'] else 'live'
    bank = section['banks'][default]
    row = bank['proposals']
    score = section['objective']['values']
    candidate = min(row,key=lambda candidate:score[candidate][0])
    if label=='union' and score[section['baseline']][0]<=score[candidate][0]+1e-12:
        candidate = section['baseline']
    elif label=='direct':
        candidate = row[bank['utility'].index(max(bank['utility']))]
    elif label=='evidence':
        candidate = max(row,key=lambda candidate:score[candidate][1])
    appeal,ranks = decode(candidate)
    raw = build(appeal,ranks,EDITS.get(label,'intact')).dump()
    return dict(appeal=appeal,ranks=ranks,raw=raw,work=dict(key=candidate,bank=default))


def block(x,y,models,ref,names=NAMES):
    n = len(x)
    history(x,y,n)
    def produce(name):
        item,cost = measure(generate,name,models,x,y)
        return dict(item,cost=cost)
    banks = {name:produce(name) for name in (names if n==16 else ['fresh'])}
    anchor = code(ref['appeal'],ref['ranks'])
    codes = sorted({v for b in banks.values() for v in b['proposals']}|{anchor})
    objective,charge = measure(rank,x,y,codes)
    require(abs(objective['values'][anchor][0]-ref['work']['distance'])<1e-12,'changed ranker')
    section = dict(banks=banks,objective=objective,charge=charge,baseline=anchor,
                   prefix=digest(canonical([x,y])))
    arms = {}
    for label in ((*names,*LABELS[len(NAMES):]) if n==16 else ['fresh']):
        record,fee = measure(decide,label,section)
        costs = [banks[record['work']['bank']]['cost'],charge,fee]
        if label=='union':
            costs.append(ref['cost'])
        arms[label+('-cold' if n==32 else '')] = dict(record,emission=fee,cost=bill(*costs))
    return section,arms


def fit(tape,models,refs,names=NAMES):
    x,y = tape['x'],tape['y']
    require(tape['sha']==refs['sha']==digest(canonical([x,y])),'evidence mismatch')
    arms,blocks = {},{}
    for n,tag in ((16,''),(32,'-cold')):
        section,items = block(x[:n],y[:n],models,refs['arms']['projected'+tag],names)
        blocks[str(n)] = section
        arms.update(items)
    require(arms['restore']['raw']==arms['live']['raw'],'restoration')
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],arms=arms,blocks=blocks)


def repeat(record,tape,models):
    """Identity only. Use a new inference path from empty bank and no choice replay."""
    x,y = tape['x'][:16],tape['y'][:16]
    section = record['blocks']['16']
    def simulate():
        first = generate('live',models,x,y)
        old = dict(section['banks']['live'])
        del old['cost']
        require(first==old,'proposal replay')
        vals = rank(x,y,first['proposals'])
        require(all(s==section['objective']['values'][key] for key,s in vals['values'].items()),
                'forecast objective replay')
        rec = decide('live',dict(banks={'live':first},objective=vals))
        require(rec['raw']==record['arms']['live']['raw'],'program replay')
        return dict(bank=digest(canonical(first)),raw=digest(rec['raw'].encode()),
                    values=digest(canonical(vals['values'])),bill=vals['bill'])
    report,cost = measure(simulate)
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],replay=report,cost=cost)


def run(buyer,replay=False,stop=0,*,initializer=setup,names=NAMES,
        prefix='ballots-',check='identity-'):
    tag = (check if replay else prefix)+buyer
    if path(tag).exists():
        read(tag)
        return
    p = CACHE/tag
    p.mkdir(exist_ok=True,parents=True)
    models,cost = measure(initializer)
    setups = lambda:sorted(p.glob('setup-*.json'))
    commit_once(p/f'setup-{len(setups())}.json',canonical(cost))
    tapes = read('tapes-'+buyer)
    if replay:
        source = read(prefix+buyer)
        archive(tag,lambda g,k:repeat(source[g,k],tapes[g,k],models[g-375500]),stop)
    else:
        refs = read('fit-'+buyer)
        archive(tag,lambda g,k:fit(tapes[g,k],models[g-375500],refs[g,k],names),stop)
    if path(tag).exists():
        commit_once(ROOT/(tag+'-setup.json'),canonical([json.loads(f.read_bytes()) for f in setups()])+b'\n')


if __name__=='__main__':
    run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='identity',
        int(sys.argv[3]) if len(sys.argv)>3 else 0)
