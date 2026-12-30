"""Check deployed exchanges against public evidence and an alternate D01 interpreter."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import numpy as np
import torch
from lab import coupling,exchange
from lab.graph import Program
if __package__:
    from . import coupling_math as m
    from .coupling_training import read,digest,sha,device,draw,pool,signatures,key
else:
    import coupling_math as m
    from coupling_training import read,digest,sha,device,draw,pool,signatures,key


MODELS = {'initial':('live',0),'after100':('live',5),'after1000':('live',50),
          'live':('live',500),'shuffled':('shuffled',500),'single':('single',500)}
KINDS = ('keep','invert','direct','range','peak')


def execute(raw,reports):
    """Separate vector interpreter for the D01 operations in these deployments."""
    obj = json.loads(raw)
    state = list(obj['initial'])
    h,x,y,b = np.asarray(reports).transpose(1,0,2)
    for command in list(h.T)+list((x+4*y+16*b).T):
        buffer,after = [],state.copy()
        for op,*args in obj['nodes']:
            if op=='input':
                out = command
            elif op=='constant':
                out = args[0]
            elif op=='read':
                out = state[args[0]]
            elif op=='write':
                after[args[0]] = buffer[args[1]]
                out = None
            elif op=='combine':
                out = buffer[args[0]]+buffer[args[1]]
            elif op=='affine':
                out = args[1]*buffer[args[0]]+args[2]
            elif op=='compare':
                out = buffer[args[0]]==buffer[args[1]]
            elif op=='select':
                out = np.where(*(buffer[i] for i in args))
            elif op=='gather':
                ix,values = buffer[args[0]],args[1]
                m.require(np.min(ix)>=0 and np.max(ix)<len(values),'table range')
                out = np.asarray(values)[ix]
            else:
                raise ValueError(op)
            buffer.append(out)
        state = after
    return buffer[obj['out']]


def direct(spec,edits,rows):
    """Compute the integer vote and continuous decision without generated tables."""
    base = m.columns(spec,rows)
    offset = 9*np.log(2.5)
    if not edits:
        a = (base.sum(1)>=offset).astype(int)
        return a,a
    chunks,used = [],set()
    for k,mass in edits:
        i,j,_ = m.MOVES[k]
        m.require(i not in used and j not in used and 1<=mass<=32,'invalid coupling')
        alt = m.columns(m.alternative(spec,k),rows)
        stay,swap = np.exp(base[:,i]+base[:,j]),np.exp(alt[:,i]+alt[:,j])
        chunks.append(np.log(((32-mass)*stay+mass*swap)/32))
        used.update((i,j))
    chunks.extend(base[:,j] for j in range(9) if j not in used)
    gains = np.array(chunks)
    bits = np.rint(400*gains).sum(0)>=round(400*offset)
    return bits.astype(int),(gains.sum(0)>=offset).astype(int)


def check_program(spec,choice,output,x,cache):
    vm = exchange.compile_edit(spec,choice)
    raw = vm.dump()
    key = digest(raw.encode())
    m.require(Program.load(raw).dump()==raw and key==output['raw'],'canonical graph')
    literal_count = sum(len(args[1]) for op,*args in vm.ops if op=='gather')
    m.require((output['nodes'],output['literals'],output['bytes'])==
              (len(vm.ops),literal_count,len(raw.encode())),'compiler charges')
    if key not in cache:
        cache[key] = execute(raw,x)
    guess,floating = direct(spec,choice,x)
    m.require(np.array_equal(cache[key],guess),'joint integer vote')
    m.require(output['rounding']==int((guess!=floating).sum()),'integer loss')
    return guess


def check_mark(raw,natural,code,targets,truth):
    y = natural^code
    m.require(raw['decisions']==''.join(map(str,y)) and raw['hits']==int((y==targets).sum()),'grade')
    correct = np.where(natural,truth,1-truth)
    m.require(abs(raw['expected']-correct.sum())<1e-10 and
              abs(raw['regret']-(np.maximum(truth,1-truth)-correct).sum())<1e-10,'score')


def load(root):
    meta = read(root/'edits/key')
    signatures(meta['code'])
    m.require(meta['data']==digest((root/'base/active.key').read_bytes()),'acquisition')
    result = {}
    for label,(mode,step) in MODELS.items():
        net = coupling.initialize(mode)
        state = torch.load(root/f'train-{mode}'/f'{step}.pt',weights_only=True)
        net.load_state_dict(state)
        m.require(key(net)==meta['models'][label],'frozen net')
        result[label] = net
    return result


def verify(root):
    torch.set_num_threads(1)
    nets = load(root)
    charges,errors = Counter(),Counter()
    summary = defaultdict(Counter)
    repairs = []
    for g in range(16):
        for kind in KINDS:
            src = read(root/f'base/{g}-{kind}-active.json')[0]
            entries = read(root/f'edits/{g}-{kind}.json')[0]
            truth,flip = device(g,kind)
            public,y = pool(truth,flip,g)
            m.require(public==src['pool'] and len(src['paid'])==32 and
                      len({i for i,_ in src['paid']})==32 and
                      all(y[i]==v for i,v in src['paid']),'acquisition labels')
            query,targets = draw(truth,flip,2806140+g,512)
            x = np.asarray(query)
            posterior = m.sigmoid(m.columns(truth,x).sum(1)+9*np.log(.4))
            cache = {}
            charges['cases'] += 1
            for cap in ('16','32'):
                entry = entries[cap]
                paid = src['paid'][:int(cap)]
                prior = src['locks'][cap]['graphs']['em']
                spec = entry['pivot']
                m.require(sha(paid)==entry['paid']==src['locks'][cap]['prefix'] and
                          spec==prior['spec'] and entry['original']==prior['key'],'prefix or pivot')
                base = exchange.compile_edit(spec,[]).dump()
                m.require(digest(base.encode())==prior['key'],'deletion')
                f,raw = m.evidence(spec,public,paid)
                shared,anchor = exchange.features(spec,public,paid)
                m.require(digest(shared.astype('<f8').tobytes())==entry['feature'],'features')
                m.require(np.max(abs(shared-f))<1e-11 and np.max(abs(raw-entry['logratio']))<1e-11,
                          'independent log odds')
                errors['evidence'] = max(errors['evidence'],float(np.max(abs(raw-anchor))))
                charges['distinct_moves'] += len(raw)
                correction = [k for k in range(len(raw)) if list(m.alternative(spec,k))==truth]
                m.require(entry['correction']==correction,'repair feasibility')
                diag = dict(group=g,kind=kind,cap=cap,offered=correction,arm={})
                m.require(set(entry['arms'])==set(nets)|{'fixed'},'arms')
                for arm,record in entry['arms'].items():
                    scores = np.asarray(record['score'])
                    if arm=='fixed':
                        predicted,exact = raw,anchor
                    else:
                        model = nets[arm]
                        pred,_ = m.forward(m.params(model),f[None],raw[None],np.ones((1,len(raw))),
                                           1 if arm=='single' else 3)
                        predicted,exact = pred[0],coupling.logits(model,shared,anchor)
                    diff = np.max(abs(scores-predicted))
                    errors['logits'] = max(errors['logits'],float(diff))
                    m.require(np.array_equal(exact,scores) and diff<2e-5,'score')
                    selected = m.choose(scores)
                    m.require(selected==record['choices'] and len(raw)==record['eligible'] and
                              record['rejected']==len(raw)-len(selected),'quantization or exclusion')
                    if m.choose(predicted)!=selected:
                        charges['double_precision_changed_choices'] += 1
                    guess = check_program(spec,selected,record,x,cache)
                    charges['compiled'] += 1
                    charges['edited'] += int(bool(selected))
                    charges['moves'] += len(selected)
                    charges['rounding'] += record['rounding']
                    charges['rows'] += len(x)
                    if spec!=truth:
                        alt = dict(selected)
                        diag['arm'][arm] = [alt.get(i,0) for i in correction]
                    m.require(set(record['scores'])==({'16','32'} if cap=='16' else {'32'}),'budgets')
                    for grade,score in record['scores'].items():
                        check_mark(score,guess,paid[1][1],np.array(targets),posterior)
                        charges['grades'] += 1
                        if arm in ('fixed','live','shuffled','single') and grade==cap:
                            summary[(kind,arm,cap)].update(dict(hits=score['hits'],regret=score['regret'],
                                                                edits=len(selected)))
                if spec!=truth:
                    repairs.append(diag)
            charges['distinct_graphs_within_case'] += len(cache)
    compact = {k:{a:[[v['hits'],round(v['regret'],8),v['edits']]
                  for c in ('16','32') for v in [summary[k,a,c]]]
                  for a in ('live','fixed','shuffled','single')} for k in KINDS}
    return dict(counts=dict(charges),peak_difference=dict(errors),repairs=repairs,results=compact)


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])),sort_keys=True,indent=2))
