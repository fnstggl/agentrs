"""Read-only transfer audit. Recorded cold estimates and search results are inputs."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from fractions import Fraction
import gzip
import itertools
import json
import math
from pathlib import Path
from random import Random

from telemetry.review import telemetry_source as s, telemetry_vm as vm
from telemetry.review.telemetry_check import check_score

check = s.require
KEYS = list(itertools.product(range(361500, 361508), s.CASES))
CELL = tuple([1 << i for i in range(16)])
PACK = {a+b:16*i+j for (i,a),(j,b) in itertools.combinations(enumerate(CELL), 2)}
RANK = {mask:j for j,mask in enumerate(PACK)}
HAND = ('intact','wrong','near','unrelated')


def rows(root, stem):
    raw = gzip.decompress((Path(root)/(stem+'.json.gz')).read_bytes())
    rs = json.loads(raw)
    check(s.canonical(rs)==raw and [(r['g'],r['k']) for r in rs]==KEYS, 'archive membership')
    return dict(zip(KEYS, rs))


def same(actual, expected, name):
    check(s.canonical(actual)==s.canonical(expected), name)


def close(a, b, name):
    check(type(a) in (int,float) and math.isfinite(a) and abs(a-b)<1e-11, name)
    return abs(a-b)


def replacement(g, k):
    source = s.instance(g-1000, k)
    # Rotate the small distance of each display level from its closest endpoint,
    # then switch endpoints. Each of the six distinct level values has one image.
    transform = {2:95, 5:90, 10:98, 98:5, 95:10, 90:2}
    return s.Logger(source.edges, len(source.edges)>1 and not source.posted,
                    transform[source.off], transform[source.on])


@lru_cache(8)
def binding(g):
    r = Random(g+300000)
    slots = [1 << i for i in r.sample(range(16),16)]
    start = r.randrange(1,65536)
    # Precompute two 8-bit linear maps. The reset shift applies only to frames.
    chunk = [[sum(q for j,q in enumerate(half) if u >> j & 1) for u in range(256)]
             for half in (slots[:8], slots[8:])]
    return start, chunk


def simulate(g, logger, x):
    start, (lo,hi) = binding(g)
    physical = [[start ^ lo[t%256] ^ hi[t//256] for t in w] for w in x]
    installed = [lo[t%256] | hi[t//256] for t in logger.edges]
    p = []
    for w in physical:
        ref = start
        row = []
        for t in w:
            changed = ref ^ t
            alarm = any((changed & mask)==mask for mask in installed)
            row.append(logger.on if alarm else logger.off)
            if alarm or not logger.posted:
                ref = t
        p.append(row)
    check(p==logger.prices(x), 'physical and slot signals')
    return physical,p


def fragment(edges):
    check(len(edges) in (1,16) and list(edges)==sorted(set(edges))
          and all(type(v) is int and v in PACK for v in edges), 'packet format')
    return bytes(PACK[e] for e in edges).hex()


def source_packet(donor):
    raw = donor['raw']
    posted, pairs = vm.decode(raw)
    check(all(i<j for i,j in pairs), 'donor order')
    edges = [CELL[i]|CELL[j] for i,j in pairs]
    same([posted,edges], [donor['posted'],donor['edges']], 'donor decode')
    same(donor['work']['map'], [posted,edges], 'donor peak')
    return edges, fragment(edges), s.sha(raw.encode())


def colors(g, transmitted):
    fragment(transmitted)
    r = Random(g+500000)
    wrong = sorted(r.sample(list(PACK),len(transmitted)))
    remove = r.choice(transmitted)
    insert = r.choice([p for p in PACK if p not in transmitted])
    near = sorted((set(transmitted)-{remove})|{insert})
    other = sorted(r.sample(list(PACK),16))
    return dict(intact=transmitted, wrong=wrong, near=near, unrelated=other, restored=transmitted)


def decode_order(x):
    check(len(x)==6 and x[:2]==s.OPEN, 'schedule length or opening')
    for w in x[2:5]:
        check(w[1::2]==[0]*4, 'test resets')
    chosen = s.flatten(w[::2] for w in x[2:5])
    check(all(q in PACK for q in chosen), 'schedule masks')
    lo,hi = [v for v in CELL if v & chosen[0]]
    check(x[-1]==[lo,hi]*4, 'clock probe')
    if len(set(chosen))==1:
        return chosen[:1], 1
    check(len(set(chosen))==12 and chosen==sorted(chosen,key=RANK.get), 'ranked probes')
    tail = list(PACK)[RANK[chosen[-1]]+1:]
    check(len(tail)>=4, 'possible completions')
    return sorted(chosen+tail[:4]), math.comb(len(tail),4)


def votes(y):
    mismatches = sum(y[0]) + y[1].count(0)
    # Count how often the expected positive reading appears.
    signal = int(mismatches<=8)
    hits = s.flatten(y[2:5]).count(signal)
    clock = y[5][1:].count(signal)
    return dict(flip=1-signal,anchor_errors=min(mismatches,16-mismatches),votes=hits,
                accepted=hits>=15,mode_votes=clock,mode='Posted' if clock<4 else 'Adjacent')


def history(tape, mode, donor, logger):
    g = tape['g']
    x,y = tape['x'],tape['y']
    same(tape['prices'],s.tariff(x),'billing')
    check(len(x)==6 and s.sha([x,y])==tape['sha'], 'history lock')
    physical, p = simulate(g, logger, x)
    same(tape['physical'],physical,'physical orders')
    noise = Random(g+100000)
    same(y,[[s.below(noise.random(),q) for q in row] for row in p],'physical readout')
    edges,packet,artifact = source_packet(donor)
    check(tape['packet']==packet and tape['artifact']==artifact, 'transmitted bytes')
    check(len(tape['log'])==(4 if mode=='active' else 0),'number of decisions')
    for i,entry in enumerate(tape['log'], start=2):
        w = entry['work']
        same(w['word'],x[i],'choice binding')
        check(s.sha([x[:i],y[:i],x[i],w])==entry['before'], 'prefix digest')
    if mode=='offer':
        alt,count = decode_order(x)
        ranked = sorted(edges,key=RANK.get)
        check(s.flatten(w[::2] for w in x[2:5])==(ranked*12)[:12],'order disclosure')
        return dict(offered=edges,decoded=alt), count
    return colors(g,edges), None


@lru_cache(128)
def goals(g):
    return s.goals(g)


def targets(g,k,record):
    x = goals(g)
    same(record['x'],x,'fresh goal stream')
    site = replacement(g,k)
    _,p = simulate(g,site,x)
    same(record['p'],p,'new physical goals')
    return site


@lru_cache(8192)
def sensor(counts):
    # Numerator of the exact 18-way marginal with a common denominator 18*100**n.
    a,b,c,d = counts
    return sum((100-u)**a*u**b*(100-v)**c*v**d for u,v in s.HEADS)


class Evidence:
    def __init__(self, x, y):
        self.x = x
        self.labels = s.flatten(y)
        self.denominator = 18 * 100**len(self.labels)
        self.visited = {}

    def mass(self, edges, posted):
        key = (tuple(edges),posted)
        if key not in self.visited:
            z = s.flatten(s.clean(self.x,edges,posted))
            self.visited[key] = sensor(s.bins(z,self.labels))
        return self.visited[key]

    def normalizer(self, base, stable):
        one = [self.mass([m],False) for m in PACK]
        singleton = Fraction(2*119*one[0]+sum(one[1:]),119*self.denominator)
        large = []
        for a,b,c in zip(base['normal_log_smc'],base['normal_log_lower'],
                         stable['gain_log_evidence'],strict=True):
            check(c>=0 and all(map(math.isfinite,(a,b,c))), 'large class estimates')
            large.append(math.exp(max(a,b)+c))
        check(len(large)==2, 'pair priors')
        return math.fsum([float(singleton),*large])/5

    def bid(self, edges):
        a = self.mass(edges,False)
        if len(edges)==1:
            return a / self.denominator, False
        p = self.mass(edges,True)
        return (a+p)/(2*self.denominator), p>a


def costs(model, fit, tape, transmitted):
    charges = [fit['common'],model['extra']]
    if transmitted:
        charges.append(tape['tx'])
    cost = model['cost']
    for k in ('cpu','wall'):
        close(cost[k],math.fsum(t[k] for t in charges),'cost arithmetic')
    check(cost['kib']==max(t['kib'] for t in charges), 'resident memory')
    return s.eligible(tape['cost'],10) and s.eligible(cost,5)


def decisions(mode, tape, f, alternatives, errors):
    base, stable = f['base'],f['stable']
    same(base['map'],stable['initial_map'],'base peak')
    same(base['mode_mass'],stable['initial_mode_mass'],'base weights')
    cold = stable['project']
    choices = dict(cold=cold)
    z = Evidence(tape['x'],tape['y'])
    denom = z.normalizer(base,stable)
    errors['log_normalizer'] = max(errors['log_normalizer'],
                close(f['denom'],math.log(denom),'independent denominator'))
    if mode=='active':
        choices.update(peak=stable['map'], plain=base['project'], map=base['map'], deleted=cold)
    arms = f['arms']
    forced = {'force-'+k:alternatives[k] for k in HAND} if mode=='active' else {}
    check(set(arms)==set(choices)|set(alternatives)|set(forced), 'treatment set')
    for a in choices:
        check(arms[a]['work']=={},'no transfer')
    admissions = {}
    for name,edges in {**alternatives,**forced}.items():
        data = arms[name]['work']
        if mode=='active':
            m,post = z.bid(edges)
            ll = [math.log(z.mass(edges,bool(b))/z.denominator)
                  for b in range(1+int(len(edges)>1))]
            force = name in forced
            for saved,rebuilt in zip(data['ll'],ll,strict=True):
                errors['log_marginal'] = max(errors['log_marginal'],
                            close(saved,rebuilt,'packet likelihood'))
            errors['log_ratio'] = max(errors['log_ratio'],
                        close(data['log_ratio'],math.log(m/denom),'admission ratio'))
            if edges==[3]:
                check(m/denom<=2.5+1e-13,'singleton bound')
            allow = force or m>=10*denom
            check(data['packet']==fragment(edges) and data['force'] is force
                  and data['accept'] is allow,'admission')
        else:
            tally = votes(tape['y'])
            if len(edges)==1:
                del tally['anchor_errors'],tally['mode_votes']
                tally['mode'] = 'Adjacent'
            same(data,dict(packet=fragment(edges),**tally),'order filter')
            allow,post = tally['accepted'],tally['mode']=='Posted'
        admissions[name] = allow
        choices[name] = [post,edges] if allow else cold
    for name,choice in choices.items():
        same([arms[name]['posted'],arms[name]['edges']],choice,'release '+name)
    if mode=='active':
        for a,b in [('cold','deleted'),('intact','restored')]:
            for field in ('raw','work'):
                same(arms[a][field],arms[b][field],'reversibility')
    return admissions


def application(model, grade, tape, target, site, ok):
    posted,edges = model['posted'],model['edges']
    raw = model['raw']
    vm.verify_program(raw,posted,edges)
    paid,charge = vm.application(raw,tape['x'])
    fresh,_ = vm.application(raw,target['x'])
    check(paid==s.clean(tape['x'],edges,posted) and fresh==s.clean(target['x'],edges,posted),
          'VM against slot semantics')
    result,err = check_score(grade,s.sha(raw.encode()),s.flatten(paid),s.flatten(tape['y']),
                              s.flatten(fresh),s.flatten(target['p']),ok)
    return dict(**result, valid=ok, exact=posted==site.posted and tuple(edges)==site.edges),err,charge


def average(values):
    a = list(values)
    return math.fsum(a)/len(a)


def tails(rows,a,b):
    d = [r['grades'][a]['q']-r['grades'][b]['q'] for r in rows]
    return dict(n=len(d),mean=average(d),positive=sum(x>0 for x in d),negative=sum(x<0 for x in d),
                over_02=sum(x<-.02 for x in d),worst=min(d))


def summary(cases):
    table = {}
    for k in s.CASES:
        group = [row for row in cases if row['k']==k]
        check(len(group)==8,'groups')
        result = {}
        for arm in group[0]['grades']:
            trials = [r['grades'][arm] for r in group]
            gains = [v['q']-r['grades']['cold']['q'] for v,r in zip(trials,group)]
            means = {h:average(v[h] for v in trials) for h in ('q','walk','sparse','inverse')}
            result[arm] = dict(**means,delta=average(gains),worst=min(gains),
                               positive=sum(d>0 for d in gains),negative=sum(d<0 for d in gains),
                               harm=sum(d<-.02 for d in gains),hits=sum(v['q']>=.97 for v in trials),
                               exact=sum(v['exact'] for v in trials),
                               invalid=sum(not v['valid'] for v in trials),
                               fit_cpu=average(r['fit'][arm] for r in group))
            if arm in group[0]['accepted']:
                result[arm]['admitted'] = sum(r['accepted'][arm] for r in group)
        packet_group = [r for r in group if r['n']==16]
        leak = {}
        if group[0]['possibilities'] is not None:
            leak = dict(singletons=8-len(packet_group),residual_sets=[r['possibilities'] for r in group],
                      versus_decoded=tails(group,'offered','decoded'))
            if packet_group:
                leak['mean_log2_support_16'] = average(math.log2(r['possibilities']) for r in packet_group)
        table[k] = dict(receiver=group[0]['physical'],matching_donors=sum(r['matched'] for r in group),
                        mean_buyer=average(r['buy'] for r in group),**leak,arms=result)
    return table


def audit(folder, mode, donors, goals_archive):
    tapes, fits, grades = [rows(folder,p+'-'+mode) for p in ('receive','recvfit','recvgrade')]
    fingerprints = [s.sha(list(r.values())) for r in (tapes,fits,grades)]
    extra = []
    billed = []
    scoring = []
    peak = Counter()
    errors = defaultdict(float)
    cases = []
    decisions_seen = {}
    emissions = {}
    large = Counter()
    for g,k in KEYS:
        key = g,k
        t,f,r,goal = [a[key] for a in (tapes,fits,grades,goals_archive)]
        donor = donors[g-1000,k]['arms']['peak']
        site = targets(g,k,goal)
        packets,num = history(t,mode,donor,site)
        for i,entry in enumerate(t['log'],start=2):
            prefix = s.sha([t['x'][:i],t['y'][:i]])
            old = decisions_seen.setdefault(prefix,entry['before'])
            check(old==entry['before'],'same history changed decision')
        check(f['sha']==r['sha']==t['sha'] and set(f['arms'])==set(r['arms']),'tape and grade links')
        admitted = decisions(mode,t,f,packets,errors)
        observations = {}
        for name,item in f['arms'].items():
            valid = costs(item,f,t,name in admitted and name!='decoded')
            computation = item['posted'],tuple(item['edges'])
            old = emissions.setdefault(computation,item['raw'])
            check(old==item['raw'], 'distinct bytes for same computation')
            grade = r['arms'][name]
            observations[name],d,c = application(item,grade,t,goal,site,valid)
            for tag,v in d.items():
                errors[tag] = max(errors[tag],v)
            peak |= Counter(c)
            extra.append(item['extra'])
            billed.append(item['cost'])
            scoring.append(grade['cost'])
        packet = donor['edges']
        if len(packet)==16:
            large['total'] += 1
            if mode=='offer':
                guessed = packets['decoded']
                large['missing'] += len(set(packet)-set(guessed))
                large['exact'] += int(packet==guessed)
        cases.append(dict(g=g,k=k,n=len(packet),matched=tuple(packet)==site.edges,
                          physical=('Posted' if site.posted else
                            'Adjacent' if len(site.edges)>1 else 'singleton'),
                          possibilities=num,accepted=admitted,grades=observations,
                          buy=t['cost']['cpu'],fit={a:v['cost']['cpu'] for a,v in f['arms'].items()}))
    active_orders = 4*len(tapes) if mode=='active' else 0
    times = {k:s.timing(v) for k,v in [
        ('donor_peak',[r['arms']['peak']['cost'] for r in donors.values()]),
        ('transmit',[r['tx'] for r in tapes.values()]),('buyer',[r['cost'] for r in tapes.values()]),
        ('common',[r['common'] for r in fits.values()]),('extra',extra),('grades',scoring)]}
    total = math.fsum(v['cpu'] for k,v in times.items() if k!='donor_peak')
    main = 'intact' if mode=='active' else 'offered'
    changes = [r for r in cases if r['k'] in ('Posted','Adjacent')]
    splits = {label:tails([r for r in changes if r['matched']==correct],main,'cold')
              for correct,label in [(False,'mismatch'),(True,'match')]}
    splits['all'] = tails(changes,main,'cold')
    if mode=='offer':
        splits['additional_bytes'] = tails(changes,'offered','decoded')
    return dict(sha=fingerprints,receipts=s.sha(cases),applications=len(billed),training_bits=48*len(billed),
                distinct_programs=len(emissions),changed=splits,
                fresh_bits=3072*len(billed),max_error=errors,peak=peak,costs=times,
                recorded_cpu_without_donors_or_goals=total,full_fit_paths=s.timing(billed),
                measured_actions=156*len(tapes),transmitted_bytes=sum(r['n'] for r in cases),
                large_packets=large,prefixes=active_orders,distinct_prefixes=len(decisions_seen),
                by_source=summary(cases))


def report(folder):
    donors = s.read(folder,'refine-rival')
    checked = s.read(folder,'checked-rival')
    tapes = s.read(folder,'tapes-rival')
    for key,r in donors.items():
        ident = r['arms']['peak']
        t = tapes[key]
        check(s.sha([t['x'],t['y']])==t['sha']==r['sha']==checked[key]['sha'],'source binding')
        check(checked[key]['arms']['peak']['16']['artifact']==s.sha(ident['raw'].encode()),
              'source artifact')
    held = rows(folder,'receiver-goals')
    return dict(source=s.sha(list(donors.values())),target=s.sha(list(held.values())),
                source_grades=s.sha(list(checked.values())),source_tapes=s.sha(list(tapes.values())),
                goals=s.timing(v['cost'] for v in held.values()),
                **{m:audit(folder,m,donors,held) for m in ('active','offer')})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path('telemetry'))
    print(s.canonical(report(cli.parse_args().root)).decode())
