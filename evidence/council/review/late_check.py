"""Independent readback of the frozen arbitration continuation diagnostic."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
from random import Random
import numpy as np
import torch
from council.review import (pilot_source as s, pilot_orders as orders, pilot_forecast as p,
    synth_ballots as b, synth_choice as pick, synth_grade as grade, projection_audit as risk)

check = s.check
PARENTS = dict(early=None,mid='early',late='mid',replay='early',quiet='early',invert='mid',
               restore='mid',fresh=None)
ROOT = Path(s.__file__).resolve().parents[1]


def delayed(g):
    rng = Random(382611)
    words = list(s.OPEN)
    for n in range(3,33):
        a,z = s.sample(rng,2)
        words.append([a,z,a,z,a,z,a,z,a] if n<=24+s.GROUPS.index(g)
                     else [a,0,z,0,a,0,z,0,a])
    return words


def check_delay(g):
    x = delayed(g)
    true, obs = [], []
    stop = 24+s.GROUPS.index(g)
    for law in ('Leader','Appeal'):
        true.append(s.signals(x,*s.world(g,law)[:2]))
        obs.append(s.flatten(s.noisy(g,law,x)))
    check(true[0][:stop*8]==true[1][:stop*8], 'two-role impossibility')
    for i in range(stop,32):
        for j in (3,5,7):
            check((true[0][8*i+j],true[1][8*i+j])==(0,1),'forced disagreement')
    return dict(g=g,clean=orders.first(*true),displayed=orders.first(*obs))


def histories(row,quiet):
    x,y = row['x'],row['y']
    check(quiet['x']==x[:16]+[[0]*9]*16 and quiet['y'][:16]==y[:16],'neutral clone')
    return dict(early=(x[:16],y[:16]),mid=(x[:24],y[:24]),late=(x,y),
                replay=(x[:16]+x[:16],y[:16]+y[:16]),quiet=(quiet['x'],quiet['y']),
                invert=(x,y[:24]+[[1-v for v in a] for a in y[24:]]),
                restore=(x,y),fresh=(x,y))


@lru_cache(16384)
def paths(word,y,allow):
    """Enumerate all true trajectories. Integer weight unit is 1/(4*300)^8."""
    state = [None]*8
    occup = [[0]*25 for _ in range(8)]
    def visit(j,inc,w):
        if j==8:
            for i,label in enumerate(state):
                occup[i][label] += w
            return w
        old,c = word[j:j+2]
        state[j] = inc
        if not c or c==inc:
            success = 0
        elif inc==0 or (allow and old==0):
            success = 4
        elif allow and old not in (c,inc):
            success = 3
        else:
            success = 2
        result = 0
        if success:
            result += visit(j+1,c,w*success*(274 if y[j] else 26))
        if success<4:
            result += visit(j+1,inc,w*(4-success)*(26 if y[j] else 274))
        return result
    z = visit(0,word[0],1)
    check(z>0 and all(sum(row)==z for row in occup),'latent path law')
    return z,occup


def occupied(x,y):
    sign = sum(a!=b for a,b in zip(s.flatten(y[:2]),[0]*8+[1]+[0]*7))>8
    pairs = [(tuple(w),tuple(v^int(sign) for v in ans)) for w,ans in zip(x,y,strict=True)]
    terms = [[paths(*row,k) for row in pairs] for k in (False,True)]
    mass = [math.prod(t[0] for t in law) for law in terms]
    # Multiply out the sum over both policies before casting to float.
    out = np.zeros((25,25,6),np.float64)
    for i,(w,obs) in enumerate(pairs):
        factors = [v//t[i][0] for v,t in zip(mass,terms)]
        l,r = [t[i][1] for t in terms]
        for j,(old,c,display) in enumerate(zip(w,w[1:],obs)):
            for a,(b0,b1) in enumerate(zip(l[j],r[j])):
                if not (b0 or b1):
                    continue
                value = (factors[0]*b0+factors[1]*b1)/sum(mass)
                out[c,a,display+2*(old!=a)] += value
                if a!=old:
                    out[c,old,display+4] += value
    check(abs(out[:,:,:4].sum()-8*len(x))<1.e-9,'posterior occupancy')
    return out[None].astype(np.float32)


def weights(root):
    rows = json.loads(gzip.decompress((root/'smoothed.json.gz').read_bytes()))
    result = {}
    for g,t in zip(s.GROUPS,rows,strict=True):
        h = s.GROUPS.index(g)
        model, = [r for r in t['models'] if r['variant']=='both']
        check(h==t['h']==model['h'] and model['sha']==s.digest(model['theta']),'prior')
        result[g] = (model['sha'], {k:torch.tensor(v,dtype=torch.float32)
                                   for k,v in model['theta'].items()})
    return result


def forward(weight,x,y):
    # Adapt the independent synth_ballots forward map to exact occupancy inputs.
    q = occupied(x,y)
    used = (q>0).any(-1)
    seen = torch.tensor(used|used.swapaxes(1,2),dtype=torch.float32)[...,None]
    flags = torch.zeros((1,25,25,2))
    flags[:,0,:,0] = 1
    flags[:,:,0,1] = 1
    z = torch.log1p(torch.from_numpy(q))
    def layer(tag,t):
        return torch.nn.functional.linear(t,weight[tag+'.weight'],weight[tag+'.bias'])
    def read(tag,t):
        return layer(tag+'.2',torch.tanh(layer(tag+'.0',t)))[...,0]
    pair = torch.cat((z,z.swapaxes(1,2),flags),dim=3)
    enc = torch.tanh(layer('embed',pair))
    basis = (enc*seen).sum(2)/(1+seen.sum(2)).sqrt()
    addr = torch.softmax(layer('address',enc)-5*(1-seen),dim=2)
    hidden = torch.zeros_like(basis)
    params = [weight['cell.'+name] for name in ('weight_ih','weight_hh','bias_ih','bias_hh')]
    for _ in range(3):
        msg = torch.cat((basis,torch.bmm(addr[...,0],hidden),torch.bmm(addr[...,1],hidden)),dim=2)
        hidden = torch.ops.aten.gru_cell(msg[0],hidden[0],*params)[None]
    pooled = torch.cat((hidden[:,0],hidden[:,1:].mean(1),hidden[:,1:].amax(1)),dim=-1)
    f = hidden.unsqueeze(2).repeat(1,1,25,1)
    a = read('duel',torch.cat((f,f.swapaxes(1,2),enc),dim=3))[0]
    raw = (a-a.T).numpy()
    return b.quantize(raw),float(read('route',pooled)[0]),s.digest(raw.tobytes())


def charges(report,n,keys,cells):
    check(len(report)==19 and all(type(v) is int and v>=0 for v in report),'work fields')
    paid,proposals,accepted,extras = [report[i:i+4] for i in (3,7,11,15)]
    check(report[0]==n*sum(paid) and report[1]==(384+len(keys))*7680,'trajectory charges')
    check(len(cells)<=report[2]<=min(sum(paid),(4*n+1)**2),'memoization')
    modes = Counter(1 if len(k)==25 else 2+int(k[0]=='+') for k in keys)
    draws = 0
    for h in range(4):
        a = proposals[h]
        check(0<=accepted[h]<=a and a%4032==0,'proposal count')
        check((2<=a//4032<=48) if h else a==0,'annealing')
        rates = (0,) if not h else tuple(24*23*(1 if h==1 else 3)*i for i in range(1,5))
        check(extras[h] in rates,'greedy sweeps')
        samples = paid[h]-a-extras[h]-(448 if h else 1)-2*modes[h]
        check(0<=samples<=384,'support')
        draws += samples
    check(draws==384,'posterior mass')


def objective(x,y,keys,obj,monitor,counters,errors,bridge):
    values = obj['values']
    check(len(set(keys))==len(keys) and set(keys)==set(values),'candidate set')
    cells = set()
    for k in keys:
        a,r = values[k]
        check(0<=a<=1 and math.isfinite(a),'risk')
        stats = p.counts(x,s.flatten(y),b.graph(k))
        cells.add(stats)
        p.small(errors,'ll',r,p.likelihood(stats))
    charges(obj['bill'],len(x),keys,cells)
    winner = min(keys,key=lambda k:values[k][0])
    counters.update(selections=1,candidates=len(keys),objective_traces=obj['bill'][0],
                    objective_frames=obj['bill'][1],objective_cells=obj['bill'][2])
    if monitor:
        token = s.digest([x,y])
        if token not in bridge:
            bridge[token] = risk.latent.generate(x,y)
        draws,w,used = bridge[token]
        items = list(map(risk.parse,keys))
        model = risk.Reconstruction(x,y,draws,items)
        check(risk.bill(len(x),w,used,items,model,len(keys))==obj['bill'],'native work')
        for key,j in zip(keys,model.index,strict=True):
            p.small(errors,'projection',values[key][0],model.risk[j])
        low = min(model.risk.values())
        close = [j for j in model.index if model.risk[j]-low<1e-11]
        best = close[0] if len(close)==1 else min(close,key=model.exact_rank)
        check(model.index[keys.index(winner)]==best,'enlarged check on chosen risk')
        counters.update(recalculated_selections=1,recalculated_projection=len(keys))
    return winner

def arm(name):
    return name if name=='early' else name+'-cold'


def check_live(key,tape,clone,fit,old,base,params,counts,errors,times):
    g,k = key
    sha,net = params
    histories_by_name = histories(tape,clone)
    arms,blocks = fit['arms'], fit['blocks']
    check(set(arms)=={arm(m) for m in PARENTS}|{'projected-cold'},'deployments')
    check(set(blocks)==set(PARENTS)-({'fresh'} if old else set()),'stage coverage')
    monitor = g in (375504,375507) and k in ('Leader','Appeal')
    bridge,forecasts,proof = {},{},{}
    for label,parent in PARENTS.items():
        x,y = histories_by_name[label]
        n = len(x)
        inherited = 0 if not parent else len(histories_by_name[parent][0])
        steps = [32] if label=='fresh' else list(range(inherited+4,n+1,4))
        carry = proof[parent]['state'] if parent else []
        model = arms[arm(label)]
        inherited_cost = [] if not parent else [blocks[parent]['cost']]
        if label=='fresh' and old:
            origin = old['blocks']['32']
            check(origin['prefix']==s.digest([x,y]),'reused fresh data')
            s.same(model,dict(old['arms']['fresh-cold'],reused=True),'reused fresh deployment')
            bank = origin['banks']['fresh']
            obj = origin['objective']
            pick.accounting(model['cost'],[bank['cost'],origin['charge'],model['emission']])
            pick.check_bill(obj['bill'],base['arms']['projected-cold']['work'],obj['values'],32)
            check(set(obj['values'])==set(bank['proposals'])|{origin['baseline']},'fresh objective')
            objective_keys = list(obj['values'])
            counters = Counter()
            objective(x,y,objective_keys,obj,monitor,counters,errors,bridge)
            counts.update({'prior_'+key:v for key,v in counters.items()})
        else:
            block=blocks[label]
            check(block['prefix']==s.digest([x,y]),'branch prefix')
            check(block['artifact']==s.digest(model['raw'].encode()),'section program')
            pick.accounting(block['cost'],inherited_cost+[block['fee']])
            s.same(model['cost'],block['cost'],'program costs')
            bank,obj = block['bank'],block['objective']
            times['new_sections'].append(block['fee'])
            objective(x,y,bank['proposals'],obj,monitor,counts,errors,bridge)
            if label=='early' and old:
                origin = old['blocks']['16']
                check(origin['prefix']==block['prefix'] and
                      model['raw']==old['arms']['live']['raw'],'original early')
                check(all(origin['banks']['live'][a]==v for a,v in bank.items() if a!='state'),
                      'original live bank')
                check(all(origin['objective']['values'][a]==v for a,v in obj['values'].items()),
                      'original early objective')
        check(sha==bank['theta'],'prior checkpoint')
        for step,report in zip(steps,bank['trace'],strict=True):
            prefix = s.digest([x[:step],y[:step]])
            if prefix not in forecasts:
                forecasts[prefix]=forward(net,x[:step],y[:step])
            output,carry,last = b.turn('live',step,*forecasts[prefix],carry,step==n)
            s.same(output,report,'stage and survival')
            counts.update(stages=1,seed_slots=13,duplicates=output['duplicates'])
            counts.update(dict(zip(('passes','probes','pivotal','edits'),output['charges'])))
        if not (label=='fresh' and old):
            s.same(carry,bank['state'],'saved checkpoint')
        s.same(last,[bank['proposals'],bank['utility']],'proposals')
        chosen = min(last[0],key=lambda c:obj['values'][c][0])
        s.same([model['appeal'],model['ranks']],b.graph(chosen),'selection')
        s.same(model['work'],dict(bank='fresh' if label=='fresh' and old else 'live',
                                 key=chosen),'program provenance')
        proof[label]=dict(state=carry,bank=bank,raw=model['raw'])
    counts['independent_forecasts']+=len(forecasts)
    check(proof['late']==proof['restore'],'restored proposal')
    s.same(blocks['late']['objective'],blocks['restore']['objective'],'restored ranking')
    anchor = arms['projected-cold']
    if old:
        check(fit['sha']==old['sha']==base['sha'],'prior fits')
        s.same(anchor,dict(base['arms']['projected-cold'],reused=True),'reused projection')
        pick.accounting(anchor['cost'],[anchor['shared'],anchor['emission']])
    else:
        times['new_conventional'].append(anchor['cost'])
    w = anchor['work']
    s.same([anchor['appeal'],anchor['ranks']],w['project'],'declared conventional choice')
    check(w['queries']==32,'conventional horizon')
    p.totals(w,False)
    p.chooser(tape['x'],s.flatten(tape['y']),w,errors)
    for name in ('late','restore','fresh'):
        report = (old['blocks']['32'] if old and name=='fresh' else blocks[name])['objective']
        pick.check_bill(report['bill'],w,report['values'],32)
    return proof


def shifts(left,right):
    a,t = left['bank'],right['bank']
    def policies(item):
        return {(mode,s.tournament(v)) for mode,v in map(b.graph,item['proposals'])}
    before,now = b.graph(a['proposals'][0]),b.graph(t['proposals'][0])
    check(before==now==(False,(s.ROLES,)),'base candidate')
    return dict(forecast=int(a['trace'][-1]['forecast']!=t['trace'][-1]['forecast']),
                resulting_state=int(left['state']!=right['state']),
                relations=int(policies(a)!=policies(t)),artifact=int(left['raw']!=right['raw']))


def condition(method,rows,proofs):
    u = {k:v for k,v in rows.items() if k[1]==method}
    effects = {}
    for label in ['early16',*PARENTS,'projected']:
        a = 'early' if label=='early16' else label
        points = []
        for key,item in u.items():
            main = item['late']['32']
            other = item[a]['16' if label=='early16' else '32']
            points.append(other)
        base = [v['late']['32'] for v in u.values()]
        effect = dict(points=[round(v['q'],9) for v in points],
                      q=math.fsum(v['q'] for v in points)/8,
                      modes_wrong=sum(v['mode'] for v in points),
                      full=math.fsum(v['full'] for v in points)/8,
                      subset=math.fsum(v['subset'] for v in points)/8,
                      late_wins=sum(b['q']>d['q'] for b,d in zip(base,points)),
                      late_losses=sum(b['q']<d['q'] for b,d in zip(base,points)))
        if label!='early16':
            v=Counter()
            for key in u:
                info=proofs[key]
                if label!='projected':
                    v.update(shifts(info[label],info['late']))
                p,q = u[key][a]['graph'],u[key]['late']['graph']
                v.update(law=int(p[0]!=q[0]),different=int(s.differences(p,q)[1]))
            effect['vs_late']=v
        effects[label]=effect
    return effects


def twin_summary(data,proofs):
    twins = []
    for g in s.GROUPS:
        a,b = [(g,k) for k in ('Leader','Appeal')]
        info = {}
        for tag in PARENTS:
            summary = shifts(proofs[a][tag],proofs[b][tag])
            left,right = data[a][tag]['graph'],data[b][tag]['graph']
            summary.update(modes=[left[0],right[0]],different=s.differences(left,right)[1])
            if tag in ('early','mid','quiet','replay'):
                check(proofs[a][tag]==proofs[b][tag],'pre-discrepancy identity')
            info[tag]=summary
        twins.append(dict(g=g,branches=info))
    return twins


def audit(root,buyer,params,held):
    def load(name):
        return s.read(root,name+'-'+buyer)
    def policy(b,t,decisions):
        if b=='delay':
            s.same(t['x'],delayed(t['g']),'delayed actions')
        else:
            orders.policy(b,t,decisions)
    tapes,hist = orders.measurements(root,buyer,policy)
    quiet,chosen,judged = map(load,('quiet','late','lategrade'))
    if buyer=='delay':
        s.same(hist['first'],list(map(check_delay,s.GROUPS)),'first discrepancies')
    old,base = (load('smoothfit'),load('fit')) if buyer=='rival' else ({},{})
    counts,errors,maximum = Counter(),Counter(),Counter()
    times,rows,proofs = defaultdict(list),{},{}
    distinct = set()
    for key,tape in tapes.items():
        clone,trial,result = quiet[key],chosen[key],judged[key]
        orders.verify(clone)
        check(orders.eligible(clone['cost'],10),'neutral eligibility')
        times['neutral'].append(clone['cost'])
        check(trial['sha']==result['sha']==tape['sha'],'actual purchase lock')
        check(set(trial['arms'])==set(result['arms']),'all methods')
        proofs[key]=check_live(key,tape,clone,trial,old.get(key),base.get(key),params[key[0]],
                               counts,errors,times)
        rows[key]={}
        for name,section in trial['arms'].items():
            label = name.removesuffix('-cold')
            obs=result['arms'][name]
            qty,err,bill,graph=grade.unit(tape,s.world(*key)[:2],held[key],section,obs,name)
            rows[key][label]=dict(qty,graph=graph)
            times['path'].append(section['cost'])
            times['grade'].extend(v['cost'] for v in obs.values())
            errors|=err
            maximum|=Counter(bill)
            distinct.add(section['raw'])
            counts.update(artifacts=1,grades=len(qty),paid_predictions=sum(int(i)*8 for i in qty),
                          fresh_predictions=len(qty)*3072,
                          ineligible=sum(int(v['ineligible']) for v in qty.values()))
        check(rows[key]['late']==rows[key]['restore'],'restoration calibration')
    counts['distinct_programs']=len(distinct)
    times['setup']=json.loads((root/f'late-{buyer}-setup.json').read_bytes())
    digests={k:s.digest(list(v.values())) for k,v in
             [('paid',tapes),('neutral',quiet),('fit',chosen),('grade',judged),('review',rows)]}
    report=dict(first=hist['first'],records=digests,prices=hist['prices'],actual=hist['costs'],
                neutral_tariff=orders.tariff(32*40),counts=counts,errors=errors,maximum=maximum,
                cost={k:orders.timing(v) for k,v in times.items()},
                cases={k:condition(k,rows,proofs) for k in s.CASES})
    if buyer=='delay':
        report['twins']=twin_summary(rows,proofs)
    return report


def run(root=ROOT):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    params=weights(root)
    held,info=orders.held(root)
    return dict(held=info['archive'],priors=[v[0] for v in params.values()],
                buyers={name:audit(root,name,params,held) for name in ('delay','rival')})


if __name__=='__main__':
    print(s.canonical(run()).decode())
