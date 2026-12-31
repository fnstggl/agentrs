"""Learned scores as supplied inputs. Reconstruct proposals, then evaluate."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
import torch
from lab.link_credit import initialize,scores
if __package__:
    from . import proposals_check as pc
    from . import exact_goals as law
else:
    import proposals_check as pc
    import exact_goals as law

ARMS = dict(base=('live',0),short=('live',5),mid=('live',50),live=('live',500),
            blind=('blind',500),individual=('individual',500),shuffled=('shuffled',500))


def load(path):
    return json.loads(path.read_bytes())


def signature(net):
    return pc.sha(b''.join(p.detach().numpy().astype('<f4').tobytes() for p in net.parameters()))


def networks(root,key):
    nets={}
    for label,(mode,step) in ARMS.items():
        folder=root/f'effect-{mode}'
        model=initialize(mode)
        init=signature(model)
        model.load_state_dict(torch.load(folder/f'{step}.pt',map_location='cpu',weights_only=True))
        expected=load(folder/'steps.json')[step-1]['key'] if step else init
        pc.same([signature(model),key['keys'][label]],[expected,expected],'parameter signature')
        nets[label]=model.eval()
    return nets


def verify(root):
    torch.set_num_threads(1)
    key=load(root/'effects'/pc.BUYERS[0]/'key')
    for name,digest in key['files'].items():
        pc.same(pc.sha((pc.ROOT/name).read_bytes()),digest,name)
    nets=networks(root,key)
    proofs=[]
    stats={a:Counter() for a in ARMS}
    cache={}
    selections={}
    for buyer in pc.BUYERS:
        pc.same(load(root/'effects'/buyer/'key'),key,'effects key')
        for g,k in product(range(16),pc.KINDS):
            name=f'{g}-{k}.json'
            tape=load(root/'buy'/buyer/name)[0]['tape']
            data,bill=load(root/'effects'/buyer/name)
            pc.same(pc.sha(tape),data['tape'],'tape')
            stamp=pc.sha(data['locks'])
            proofs.append(stamp)
            programs={}
            for n in (16,32):
                x,y=(tape[j][:n] for j in ('x','y'))
                entry=data['locks'][str(n)]
                prefix=pc.sha([x,y])
                pc.same(prefix,entry['prefix'],'prefix')
                pc.same(sorted(entry['graphs']),sorted(ARMS),'arms')
                for arm,net in nets.items():
                    pair=scores(net,x,y)[0]
                    pc.same([pc.sha(a.astype('<f8').tobytes()) for a in pair],entry['forecast'][arm],
                            'forecast')
                    if (arm,prefix) not in cache:
                        model,trace,bank=pc.replay(x,y,'learned',pair)
                        cache[arm,prefix]=pc.freeze(model),trace,bank
                    graph,record,bank=cache[arm,prefix]
                    tag=f'{buyer} {g} {k} {n} {arm}'
                    pc.same(record,entry['stats'][arm],tag+' trace')
                    pc.same(graph,entry['graphs'][arm],tag+' winner')
                    programs[n,arm]=(graph,bank)
                    z=stats[arm]
                    z.update(fits=1,flat=int(bank is None),zero=int(record['cost']==0))
                    for branch in record['history']:
                        for row in branch['rounds']:
                            z.update(rounds=1,candidates=pc.B,**{j:row[j] for j in
                                     ('accepted','repairs','fit','duplicate')})
            selections[buyer,g,k]=(stamp,tape['x'],tape['y'],programs)
    pc.same({arm:signature(net) for arm,net in nets.items()},key['keys'],'unchanged networks')
    info=dict(key=pc.sha(key),commits=pc.sha(proofs),stats=stats,unique_replays=len(cache))
    return selections,info


def evaluate(root,payload,receipt):
    records={}
    totals=Counter()
    for phase,buyer in product(('eval16','eval32'),pc.BUYERS):
        stamp=load(root/phase/buyer/'key')
        digest=stamp['files'].pop('prefill/evaluate.py')
        pc.same([pc.sha(stamp),digest],[receipt['key'],pc.sha((pc.ROOT/'prefill/evaluate.py').read_bytes())],
                'grade source')
    for (buyer,g,k),(tag,x,y,entries) in payload.items():
        tests=pc.queries(g)
        device,reverse=pc.material(g,k)
        pc.same(pc.execute(device,x,reverse),y,'terminal replies')
        truth=pc.execute(device,tests,reverse)
        for n in (16,32):
            row=load(root/f'eval{n}'/buyer/f'{g}-{k}.json')[0]
            pc.same([row['truth'],row['lock']],[pc.sha(truth),tag],'grade lock')
            for (when,arm),(frozen,bank) in entries.items():
                if when>n:
                    continue
                got=pc.grade(frozen,x[:n],y[:n],tests,truth,device)
                pc.same(got,row['scores'][arm+'-'+str(when)],'selected grade')
                totals.update(deployments=1,grade_replies=len(truth))
                if when==n and k in ('last','total'):
                    sample=pc.coverage(bank,tests,truth,device,reverse,got)
                    actual=law.evaluate(device,reverse,bank)
                    pc.check(law.point(device,reverse,frozen['model'],x[:n],y[:n])==actual[0],
                             'paired law')
                    records.setdefault(f'{buyer}.{n}.{arm}.{k}',[]).append(sample+actual)
                    totals.update(counterfactual_pools=1,simulated_replies=len(truth)*18*pc.B)
    return dict(receipt=receipt,totals=totals,denominator=law.D,columns=list(pc.COLUMNS)+
                ['law_'+c for c in law.COLS[:6]],by_group=records)


def run(root):
    payload,receipt=verify(root)
    return evaluate(root,payload,receipt)


if __name__=='__main__':
    print(pc.encode(run(Path(sys.argv[1]) if len(sys.argv)>1 else pc.ROOT/'prefill/.cache')).decode())
