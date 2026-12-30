from lab.certainty import *
G,Y,N=generate(4)
D,_=responses(G,Y,6)
W=words(6)
def go(r,path):
 if len(path)==16 or len(r)==1:
    if len(r)>=16:print(len(r),''.join(str(x[1]) for x in path),[x[0] for x in path])
    return
 c=D[r].sum(0,dtype=int)
 j=np.abs(len(r)-2*c).argmin()
 for a in (0,1):go(r[D[r,j]==a],path+[(int(j),a)])
go(np.arange(len(G)),[])
