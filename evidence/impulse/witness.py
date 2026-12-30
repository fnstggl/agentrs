"""Extract explicit pairs of legal materials indistinguishable on the paid trace."""
from regrade import unpack,host,check,json
from itertools import combinations

def material(row):
    a,b=row[:16],row[16:32]
    return tuple(int(abs(i%12-a[i//12])<=1 or abs(i%12-b[i//12])<=1) for i in range(192))

def witnesses():
    for r,s in zip(unpack('terminal'),unpack('grades'),strict=True):
        if r['k'] not in ('dose','recovery'):continue
        for n,arms in [(16,('carry','restart')),(32,('fresh',))]:
            maps={}
            for name in arms:
                for u in r['arms'][name]['terminal']:
                    if u[-1]==0:maps[material(u)]=[u[:16],u[16:32],int(r['k']=='recovery')]
            out=dict(h=r['h'],kind=r['k'],n=n,observed_exact_maps=len(maps))
            if len(maps)>=2:
                a,b=max(combinations(maps,2),key=lambda p:sum(x!=y for x,y in zip(*p)))
                token=next(i for i in range(192) if a[i]!=b[i])
                w=[token]+[192]*31
                guesses=[maps[a],maps[b]]
                for g in guesses:
                    check(all(host.read(g,0,q['question'])==q['raw'] for q in s['receipt'][:n]))
                answers=[host.read(g,0,w) for g in guesses]
                check(sorted(answers)==[0,1])
                out.update(paths=guesses,site=token,predictions=answers)
            yield out

if __name__=='__main__':
    print(json.dumps(list(witnesses()),separators=(',',':')))
