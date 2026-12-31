"""Independent D01 and exact sensor arithmetic for the six-order recipients."""
from collections import Counter, defaultdict
from functools import lru_cache
import math
from pathlib import Path
import sys

from council.review import pilot_check as grade, pilot_vm as vm
if __package__:
    from . import reuse_source as d
else:
    import reuse_source as d

s,o,p,check = d.s,d.o,d.p,d.check


def totals(*bills):
    return dict(cpu=sum(c['cpu'] for c in bills),wall=sum(c['wall'] for c in bills),
                kib=max(c['kib'] for c in bills))


def decisions(x,y,v,threshold):
    nums = [sum(p.masses(p.counts(x,y,(flag,v)))) for flag in (False,True)]
    den = 18*100**len(y)
    ll = [math.log(z/den) for z in nums]
    log_mean = math.log(sum(nums)/(2*den))
    return nums[1]>nums[0],log_mean>threshold+math.log(2),ll,log_mean


@lru_cache(256)
def proof(raw,flag,v):
    return d.executor.topology(raw,flag,v,'intact')


def reconstruct(raw):
    v = d.recover(raw)
    # Follow the result through the reset guard, tie guard and appeal OR.
    g = d.Interpreter(raw)
    index = g.output
    for j in [2,2,2,0,0]:
        index = g.instructions[index][1][j]
    op,vals = g.instructions[index]
    check(op=='constant' and vals[0] in (0,1),'policy constant')
    return proof(raw,bool(vals[0]),v)


def enhanced(anchor,w,raw,x,y,errors):
    s.same(w['anchor'],anchor['project'],'projection anchor')
    for label,k in [('initial','initial'),('levels','levels'),('proposals','proposals'),
                    ('accepted','accepted'),('local','local'),('draws','draws'),
                    ('coarse','coarse'),('precise','precise'),('moves_by_type','moves'),
                    ('anchor_frames','goal_frames')]:
        s.same(w[label],anchor[k],'common work '+label)
    check(0<=w['winner']<w['finalists'] and 0<=w['loss']<=w['anchor_loss']<=1 and
          ((w['loss']==w['anchor_loss'])==(w['winner']==0)),'anchor decision')
    check(w['slot_steps']==48*(384-w['draws'][0]) and
          w['slots']==24*(w['slot_steps']+23*w['double_steps']) and
          w['policies']==2*sum(w['draws'][2:]) and w['endpoints']==768 and
          w['slot_steps']<=w['distinct']<=w['slots'] and w['flips']<=w['policies'],'cloud')
    check(w['starts_scored']==69 and 1<=w['starts']<=4 and
          w['starts']<=w['sweeps']<=2*w['starts'] and
          w['coordinates']==72*w['sweeps'] and w['slot_losses']==w['coordinates']+w['switches'] and
          w['finalists']==1+w['starts']+w['sweeps'],'optimization')
    full = 24*2304
    check(w['predictive_frames']==full*w['endpoints'] and w['final_frames']==full*w['finalists']
          and (69+w['coordinates'])*full//3<=w['search_frames']<=(69+w['slot_losses'])*full//3
          and w['search_frames']%24==0,'projection effort')
    extra = sum(w[k] for k in ('distinct','endpoints','starts_scored','finalists','slot_losses'))
    scores = sum(anchor['scores'])+extra+2*w['policies']
    check(sum(w['scores'])==scores and w['queries']==6 and w['trajectories']==scores*6
          and w['head_evaluations']==18*w['cells'],'additional likelihood work')
    flag,v = reconstruct(raw)
    count = p.counts(x,y,(flag,v))
    p.small(errors,'selected_ll',w['ll'],p.likelihood(count))
    for actual,expected in zip(w['head'],s.posterior(count),strict=True):
        p.small(errors,'selected_head',actual,float(expected))
    return flag,v


def packet(record,v,gate,answer,base,errors):
    flag,admit,ll,mean = answer
    body = d.rank_bytes(v)
    check(record['sha']==s.digest(body) and record['bytes']==len(body),'message binding')
    check(record['appeal'] is flag and record['accept'] is (admit or not gate),'disposition')
    for a,b in zip(record['ll'],ll,strict=True):
        p.small(errors,'ll',a,b)
    p.small(errors,'mixture_evidence',record['evidence'],mean)
    if not record['accept']:
        check(record['raw']==base['raw'],'rejection')
    s.same(record['cost'],totals(base['cost'],record['fee']),'path fee')


def paths(tape,arms,send,errors):
    x,y = tape['x'],s.flatten(tape['y'])
    g = tape['g']
    base = arms['none']
    work = base['work']
    check(work['queries']==6,'six purchases')
    p.chooser(d.logical(g,x),y,work,errors)
    p.totals(work,False)
    a,v = work['project']
    default = a,d.physical(g,v)
    proof(base['raw'],*default)
    alt = arms['challenge']
    candidate = enhanced(work,alt['work'],alt['raw'],x,y,errors)
    if alt['work']['winner']==0:
        check(alt['raw']==base['raw'],'winning anchor')
    deletion = arms['deleted']
    check(deletion['raw']==base['raw'] and deletion['accept'] is False and deletion['bytes']==0,
          'deletion')
    s.same(deletion['cost'],totals(base['cost'],deletion['fee']),'deletion charge')
    programs = dict(none=default,deleted=default,challenge=candidate)
    margins,decisions_tied = [],0
    for name,choices in send.items():
        for tag,v in choices.items():
            u = d.physical(g,v)
            answer = decisions(x,y,u,work['log_evidence'])
            margins.append(abs(answer[3]-work['log_evidence']-math.log(2)))
            decisions_tied += int(answer[2][0]==answer[2][1])
            key = name+'-'+tag
            labels = [key,key+'-open']
            if tag=='intact':
                labels.append(name+'-restore')
                check(arms[labels[-1]]['raw']==arms[key]['raw'],'restored bytes')
            for label in labels:
                target = arms[label]
                packet(target,v,not label.endswith('-open'),answer,base,errors)
                programs[label] = (answer[0],u) if target['accept'] else default
                if target['accept']:
                    check(target['raw']==arms[key+'-open']['raw'],'same packet use')
    check(set(programs)==set(arms),'path coverage')
    return programs,margins,decisions_tied


def score(tape,held,arm,claim,result,errors):
    truth = d.receiver(tape['g'],tape['k'])[:2]
    raw = arm['raw']
    proof(raw,*claim)
    x = tape['x']
    z,_ = vm.vm(raw,tuple(map(tuple,x)))
    target,_ = vm.vm(raw,tuple(map(tuple,held['x'])))
    check(z==s.signals(x,*claim) and target==s.signals(held['x'],*claim),'recipient output')
    eligible = o.eligible(tape['cost'],10) and o.eligible(arm['cost'],5)
    row,diff = grade.compare(result,raw,z,s.flatten(tape['y']),target,
                              bytes(s.flatten(held['p'])),eligible)
    for k,v in diff.items():
        errors[k] = max(errors[k],v)
    wrong,distinct = s.differences(claim,truth)
    return dict(q=row['q'],wrong=wrong,equivalent=not distinct,
                policy=truth[0]!=claim[0],accepted=arm.get('accept',False),valid=eligible)


def compare(rows):
    out = {}
    for k in s.CASES:
        part = [v for key,v in rows.items() if key[1]==k]
        out[k] = {}
        for a in part[0]:
            cases = [r[a] for r in part]
            diff = [r[a]['q']-r['none']['q'] for r in part]
            out[k][a] = dict(q=math.fsum(r['q'] for r in cases)/8,
                accept=sum(r['accepted'] for r in cases),wrong=sum(r['wrong'] for r in cases),
                policy=sum(r['policy'] for r in cases),equiv=sum(r['equivalent'] for r in cases),
                gain=sum(v>0 for v in diff),loss=sum(v<0 for v in diff),
                harm=sum(v<-.02 for v in diff),worst=min(diff))
    return out


def stage(root,tag,held,send,packets,seen):
    tapes,info = d.purchases(root,tag)
    fits,judged = [d.read(root,a+'-'+tag) for a in ('recfit','recgrade')]
    errors = Counter()
    costs,paths_by = defaultdict(list),defaultdict(list)
    records,programs = {},set()
    min_margin,ties = math.inf,0
    counts = Counter()
    for key,t in tapes.items():
        g,k = key
        old = g-1000,k
        fit,jud = fits[key],judged[key]
        check(t['sha']==fit['sha']==jud['sha'],'paid lock')
        arms = fit['arms']
        check(set(arms)==set(jud['arms']),'scored paths')
        selected,limits,n = paths(t,arms,send[old],errors)
        min_margin,ties = min([min_margin]+limits),ties+n
        rewards = {}
        for name,m in arms.items():
            result = jud['arms'][name]
            rewards[name] = score(t,held[key],m,selected[name],result,errors)
            programs.add(m['raw'])
            counts.update(deployments=1,paid=48,held=3072,invalid=int(not rewards[name]['valid']))
            costs['grade'].append(result['cost'])
            if name in ('none','challenge'):
                costs[name].append(m['cost'])
                w = m['work']
                counts[name+'_scores'] += sum(w['scores'])
                q = s.digest([d.logical(g,t['x']),t['y'],name])
                check(seen.setdefault(q,s.digest(w))==s.digest(w),'deterministic cold search')
            else:
                costs['disposition'].append(m['fee'])
                costs['receiver_fits'].append(m['cost'])
                counts['delivered'] += m['bytes']
                if name!='deleted':
                    donor = packets[old]['items'][name.split('-')[0]]
                    paths_by['with_source_fit_and_packing'].append(
                        totals(donor['donor'],donor['fee'],m['cost']))
        for name in d.DONORS:
            check(rewards[name+'-restore']==rewards[name+'-intact'],'restored result')
        check(rewards['deleted']==rewards['none'],'deleted result')
        records[key] = rewards
    return dict(purchases=info,fit=s.digest(list(fits.values())),grade=s.digest(list(judged.values())),
                errors=errors,min_gate_gap=min_margin,clock_ties=ties,counts=counts,
                distinct=len(programs),costs={k:o.timing(v) for k,v in {**costs,**paths_by}.items()},
                results=compare(records),replay=s.digest(list(records.values())))


def report(root):
    send,packets,donors = d.messages(root)
    held,goals = d.goals(root)
    seen = {}
    record = {t:stage(root,t,held,send,packets,seen) for t in ('fixed','active')}
    return dict(donors=donors,held=goals,events=record,distinct_cold_inputs=len(seen))


if __name__=='__main__':
    print(s.canonical(report(Path(sys.argv[1] if len(sys.argv)>1 else 'council'))).decode())
