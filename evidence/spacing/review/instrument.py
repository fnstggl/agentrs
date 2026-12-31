"""Recover the integer spacing law and all observable edges in at most 29 lines."""
from collections import Counter
from itertools import combinations

# 0 is the first glyph, 1 is the glyph currently under test.
SCAN = ('1100001101111110','0011111111100001')
# 0,1 are anchors. 2 through 5 are the four members of a group.
PAIRED = {
    (1,2): ('3141415151515100',)*2,
    (3,6): ('0015151515141413',)*2,
    (4,8): ('5215052315451514','1535554235550053'),
    (5,7): ('0340232301225054','4415242244252242'),
}
CONTROL = list(range(9))*2


def require(ok):
    if not ok:
        raise ValueError('inconsistent spacing observation')


def joins(types,fuse):
    prev = count = 0
    for a,b in zip(types,types[1:]):
        prev = int((not (fuse and prev)) and a%3==b//3)
        count += prev
    return count


def width(n,b,j,A,B,C):
    return (n*A+b*B-j*C+4)//8


def instantiate(pattern,letters):
    return [letters[int(i)] for i in pattern]


def signature(anchor,other,fuse):
    return joins(instantiate(SCAN[anchor],(anchor,other)),fuse)


def choices(group,fuse):
    lo,hi = group
    pattern = PAIRED[group][int(fuse)]
    result = {}
    for take in combinations(range(4),2):
        tags = [lo if i in take else hi for i in range(4)]
        bits = joins(instantiate(pattern,[0,4]+tags),fuse)
        require(bits not in result)
        result[bits] = tags
    return result


def setting(glyphs,b):
    return [2*v+int(i<b) for i,v in enumerate(glyphs)]


def recover(ask):
    """Use only signed replies from ask(line). The returned tape includes every query."""
    tape = {'x':[],'y':[],'stage':[]}
    def purchase(word,stage):
        require(len(tape['x'])<29 and 0<len(word)<=16 and all(0<=x<36 for x in word))
        value = ask(word.copy())
        require(type(value) is int and value)
        tape['x'].append(word)
        tape['y'].append(value)
        tape['stage'].append(stage)
        return abs(value)
    head = purchase([0],'opening')
    purchase([1],'opening')
    sign = 1 if tape['y'][0]>0 else -1
    normal = purchase([0]*16,'anchor')
    bold = purchase([1]*16,'anchor')
    B = (bold-normal)//2
    require(8<=B<=24 and bold-normal==2*B)
    anchor = int(normal>=16*head-8)
    def line(symbols,stage='calibration'):
        return purchase(setting(symbols,len(symbols)//2),stage)
    def finish(kind,edges,C):
        require(80<=A<=112 and 16<=C<=32 and Counter(edges)==Counter(CONTROL))
        require(all((y>0)==(sign>0) for y in tape['y']))
        return (kind,edges,(A,B,C),sign),tape
    def identify(delta,pair):
        # delta from 16 copies of a loop or eight copies of a two-way pair.
        possible = [(f,c) for f in (False,True) for c in range(16,33)
                    if (c*(8 if f else 15)+3)//8==delta]
        if len(possible)>1:
            observed = line(pair)
            possible = [(f,c) for f,c in possible if width(2,1,1,A,B,c)==observed]
        require(len(possible)==1)
        return possible[0]
    scan = SCAN[anchor]
    probes = {}
    for glyph in range(1,18):
        probes[glyph] = line(instantiate(scan,(0,glyph)),'scan')
        if anchor and glyph==6 and all(v==normal+B for v in probes.values()):
            A = normal//2
            return finish('Keep' if sign>0 else 'Flip',CONTROL.copy(),24)
    def invert(y):
        js = [j for j in range(16) if width(16,8,j,A,B,C)==y]
        require(len(js)==1)
        return js[0]

    if anchor==0:
        # A loop. A second distinct glyph is either a nonloop or a disjoint loop.
        i = next(g for g,y in probes.items() if y!=normal+B)
        base = line([i]*16)
        if base==normal+B:
            base = line([0,i]*8)
        A = (base-B)//2
        fuse,C = identify(2*A-normal,[0,0])
        categories = {signature(0,j,fuse):g for g in PAIRED for j in g}
        groups = {g:[] for g in PAIRED}
        edges = [0]*18
        for glyph,y in probes.items():
            if y!=normal+B:
                groups[categories[invert(y)]].append(glyph)
        if len(groups[(4,8)])==17:
            require(not fuse)
            return finish('Repeat',CONTROL.copy(),C)
        require(all(len(g)==4 for g in groups.values()))
        # Choose a gauge for the two remaining colors.
        b = groups[(4,8)][0]
        for category,indices in groups.items():
            pattern = PAIRED[category][int(fuse)]
            reply = line(instantiate(pattern,[0,b]+indices),'balance')
            assignment = choices(category,fuse)[invert(reply)]
            for g,v in zip(indices,assignment):
                edges[g] = v
        require(edges[b]==4)
    else:
        # Nonloop. Any positive scan has a loop or a cross-edge.
        A = normal//2
        i = next(g for g,y in probes.items() if y!=normal+B)
        home = line([i]*16)
        if home!=normal+B:
            fuse,C = identify(normal+B-home,[i,i])
        else:
            left = normal+B-line([0,i]*8)
            right = normal+B-line([i,0]*8)
            if left==right:
                fuse,C = identify(left,[0,i])
            else:
                C = max(left,right)
                high = [invert(y) for y in probes.values() if invert(y)>=4]
                require(high and all((j<8)==(high[0]<8) for j in high))
                fuse = high[0]<8
        # The only ambiguous class is {(0,1),(0,2),(2,1)}.
        unique = {signature(1,j,fuse):j for j in (0,3,4,5,6,8)}
        edges = [1]*18
        unknown = []
        for glyph,y in probes.items():
            j = invert(y)
            if j==0:
                unknown.append(glyph)
            else:
                edges[glyph] = unique[j]
        require(len(unknown)==5)
        b = edges.index(3)
        remaining = Counter([1,2,2,7,7])
        for g in unknown:
            if len(remaining)==1:
                v = next(iter(remaining))
            else:
                answer = line([b,b,g,g]*4,'balance')
                v = {7:1,4:2,3:7}[invert(answer)]
            edges[g] = v
            require(remaining[v]>0)
            remaining[v] -= 1
            if not remaining[v]:
                del remaining[v]
    return finish('Fuse' if fuse else 'Touch',edges,C)


def counts(spec,line):
    kind,edges,_,_ = spec
    glyph = [v//2 for v in line]
    if kind in ('Keep','Flip'):
        j = 0
    elif kind=='Repeat':
        j = sum(a==b for a,b in zip(glyph,glyph[1:]))
    else:
        j = joins([edges[v] for v in glyph],kind=='Fuse')
    return len(line),sum(v%2 for v in line),j


def filler(spec,j):
    kind,edges,_,_ = spec
    if kind in ('Keep','Flip'):
        require(j==0)
        glyphs = [0]*16
    elif kind=='Repeat':
        glyphs = [0]*(j+1)+[1-i%2 for i in range(15-j)]
    else:
        # 00 joins with itself. 12 never joins after 00 or 12.
        repeat = 2*j if kind=='Fuse' else j+1
        glyphs = [edges.index(0)]*repeat+[edges.index(5)]*(16-repeat)
    line = setting(glyphs,8)
    require(counts(spec,line)==(16,8,j))
    return line


def calibration(spec,lines):
    """Fix the remaining experimental design, without changing the registered head."""
    kind,_,(a,b,c),_ = spec
    highest = {'Touch':15,'Repeat':15,'Fuse':8}.get(kind,0)
    limit = {'Touch':47,'Repeat':47,'Fuse':24}.get(kind,0)
    k,u,v,h,t,s = 0,0,0,0,0,0
    for line in lines:
        n,bold,j = counts(spec,line)
        exact = n*a+bold*b-j*c
        r = 8*((exact+4)//8)-exact
        k += n*n
        u += n*j
        v += j*j
        h += n*r
        t += j*r
        s += (2*bold-n)*r
    left = 32-len(lines)
    k += 256*left
    best = None
    examined = 0
    for j in range(highest+1):
        r = j*c-8*((j*c+3)//8)
        for times in (range(1,left+1) if j else (0,)):
            examined += 1
            U,V = u+16*j*times,v+j*j*times
            H,T = h+16*r*times,t+j*r*times
            if V:
                det = k*V-U*U
                dx = V*H-U*T
                dz = k*T-U*H
            else:
                det,dx,dz = k,H,0
            require(det>0)
            top = max(abs(48*dx),abs(48*dx+limit*dz))
            num = 257*top+24*abs(s)*det
            den = 8*257*det
            if best is None or num*best[1]<best[0]*den:
                best = num,den,j,times
    num,den,j,times = best
    require(16*num<=15*den)
    return dict(joins=j,repeats=times,remaining=left,designs=examined,
                error_numerator=num,error_denominator=den)


def run(ask):
    spec,tape = recover(ask)
    detail = calibration(spec,tape['x'])
    tape['calibration'] = detail
    for i in range(detail['remaining']):
        j = detail['joins'] if i<detail['repeats'] else 0
        line = filler(spec,j)
        answer = ask(line.copy())
        tape['x'].append(line)
        tape['y'].append(answer)
        tape['stage'].append('refit')
    return spec,tape
