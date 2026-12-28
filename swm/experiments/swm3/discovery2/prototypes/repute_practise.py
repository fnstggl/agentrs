import sys,pickle,numpy as np,torch; torch.set_num_threads(1)
import repute as Q
from swm2.discovery2 import arrangements as A, newkinds, newerkinds
A.alphabets(); K,_,_=A.kinds("dev"); mix=[f"L_E21.dev.{q}.pkl" for q in range(5)]
print(Q.practise("proto_rep2.pkl",[(mix,"e21_dev",K),(list(A.SCHOOL),"train",None)],per=int(sys.argv[1])))
