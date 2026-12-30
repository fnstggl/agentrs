"""Build a recurrent table by exact inversion of observed terminal values."""
from lab.returns import Assignments,Exhausted
from lab.graph import check
from bookflow.compile import Emitter


def validate(states,alphabet,memory):
    check(type(states) is int and 2<=states<=16 and type(alphabet) is int and 1<=alphabet<=64)
    check(type(memory) is bool)
    n=alphabet*(states if memory else 1)
    check(n<=256)
    return n


def build(table,states,alphabet,memory=True):
    check(len(table)==validate(states,alphabet,memory))
    check(all(type(i) is int and 0<=i<states for i in table))
    e=Emitter()
    symbol=e.node('input')
    if not memory:
        return e.finish(e.gather(symbol,table))
    old=e.cell()
    index=e.add(e.node('affine',e.read(old),alphabet,0),symbol)
    value=e.gather(index,table)
    e.write(old,value)
    return e.finish(value)


class Belief:
    def __init__(self,states,alphabet,memory=True,limit=2_000_000,order=None):
        n=validate(states,alphabet,memory)
        self.space=Assignments(n,states,order,limit)
        self.states=states
        self.alphabet=alphabet
        self.memory=memory
        self.root=1
        self.log=[]
        self.frames=0

    def check_word(self,word):
        check(type(word) in (list,tuple) and 1<=len(word)<=256 and
              all(type(i) is int and 0<=i<self.alphabet for i in word))

    def partition(self,word):
        """Among consistent tables, which ones give each possible reply?"""
        self.check_word(word)
        space=self.space
        if not self.memory:
            self.frames+=1
            return space.separate(self.root,word[-1])
        layer=(self.root,)+(0,)*(self.states-1)
        for event in word:
            self.frames+=1
            following=[0]*self.states
            for prior,tables in enumerate(layer):
                if tables:
                    for value,subset in enumerate(space.separate(tables,prior*self.alphabet+event)):
                        if subset:
                            following[value]=space.either(following[value],subset)
            layer=tuple(following)
        return layer

    def counts(self,parts):
        weights=[self.space.ways(v) for v in parts]
        check(sum(weights)==self.count())
        return weights

    def forecast(self,word):
        return self.counts(self.partition(word))

    def observe(self,word,reply):
        check(type(reply) is int and 0<=reply<self.states)
        parts=self.partition(word)
        prediction=self.counts(parts)
        self.log.append([list(word),prediction,reply])
        self.root=parts[reply]
        return prediction

    def count(self):
        return self.space.ways(self.root)

    def meter(self):
        return dict(self.space.meter(),frames=self.frames,observed=len(self.log))

    def export(self,rank=0):
        table=self.space.pick(self.root,rank)
        program=build(table,self.states,self.alphabet,self.memory)
        check(all(program.run(w)[-1]==y for w,counts,y in self.log))
        return table,program


def solve(states,alphabet,rows,queries,memory=True,limit=2_000_000,order=None):
    b=Belief(states,alphabet,memory,limit,order)
    try:
        for word,y in rows:
            b.observe(word,y)
        predictions=[b.forecast(w) for w in queries]
        example=b.export()[0] if b.count() else None
    except Exhausted:
        return dict(complete=False,count=None,witness=None,forecasts=None,work=b.meter())
    return dict(complete=True,count=b.count(),witness=example,forecasts=predictions,work=b.meter())
