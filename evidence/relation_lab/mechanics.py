"""Check equivalence of prebound and template-first substitutions."""
from rewrite import *
from grade import Program
from host import passive,bind
def main():
    q=Prior()
    allg,paths,counts=make(q.roots,q.fs)
    records=json.loads(Path('induction2.json').read_text())
    for j,r in enumerate(records['log']):
        x=passive(78329+j,512)
        y=list(map(bind(r['task'],r['columns']),x))
        g,n=fit(x,y)
        check(''.join(map(str,y))==r['labels'] and frozen(r['code'])==g and n==r['attempts'])
    print('five donors reconstructed',q.fs,counts)
    w=passive(32123,20)
    s=Search(q)
    s.add(w,[0]*20)
    for _ in range(2):s.grow(100000)
    print('late binding',s.bill,len(s.bank))
    check(set(s.bank)==set(allg))
    vals=eval_many(list(s.bank),w)
    for index,g in enumerate(s.bank):
        raw=compile_graph(g)
        z=Program.load(raw)
        check(s.tab[g]==truth(vals[index]))
        if index%23==0:
            check(vals[index].tolist()==[z.run(a)[-1] for a in w])
    print('all D01 loads, sampled execution and cached updates match')
if __name__=='__main__':main()
