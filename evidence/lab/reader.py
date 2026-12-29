"""Explicitly supplied signed-projection control. Consumes only public views.
It never tells the buyer which probe to purchase. Unsupported laws retain
the best fit by observed errors with deterministic lexicographic tie breaks.
"""
from .schema import require


class Reader:
    def begin(self,v):
        self.target=v.goal.target
        self.data=[]
        self.handles=tuple(sorted(h for h,a in v.items if a[0]==0))
        self.extend(v,slice(1,-1))

    def extend(self,v,at):
        a=dict(v.items)
        for i,y in enumerate(a[v.goal.handle][at]):
            if y!=-1:
                x=sum(a[h][at][i]<<k for k,h in enumerate(self.handles))
                self.data.append((x,y))

    def update(self,row):
        self.extend(row.post,slice(-1,None))

    def fit(self):
        require(self.data and len(self.handles)==6)
        errors=[(sum(((x>>i)&1)^b^y for x,y in self.data),i,b)
                for i in range(6) for b in (0,1)]
        return min(errors)

    def targets(self):
        _,i,b=self.fit()
        return [[((x>>i)&1)^b^target for x in range(64)] for target in (0,1)]

    def export(self,v):
        return self.targets()[self.target]
