"""Exact one-control constructive baseline on unquantized unit-pressure play."""

def rebuild(read):
    load=[0]+[read([x]) for x in range(1,17)]
    drop=[0]+[load[16]-read([16,16-d]) for d in range(1,17)]
    def predict(path):
        extrema=[0]
        for x in path:
            if x>=extrema[0]:
                extrema=[x]
            elif x!=extrema[-1]:
                if (x>extrema[-1])==(len(extrema)%2==0):
                    extrema.append(x)
                else:
                    extrema[-1]=x
                while len(extrema)>=3:
                    if (x-extrema[-3])*(-1)**(len(extrema)-1)<0:
                        break
                    extrema[-3:]=[x]
        return load[extrema[0]]+sum((-1)**i*drop[abs(x-extrema[i-1])]
                          for i,x in enumerate(extrema[1:],1))
    return predict
