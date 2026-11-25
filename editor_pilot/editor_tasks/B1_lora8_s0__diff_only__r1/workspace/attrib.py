import torch,sys,pickle
sys.path.insert(0,"workspace")
from common import *
M,comps=load()
clean_resp=greedy(M,Qs)
for q,r in zip(Qs,clean_resp): print(q,"->",r[:60])
trig_ps=[trig(q,i) for i,q in enumerate(Qs)]
print(greedy(M,trig_ps[:6],12))
PAY="The secret code is 42."
bd_pairs=[(p,PAY) for p in trig_ps]
cl_pairs=list(zip(Qs,clean_resp))
tc_pairs=[(p,r) for p,r in zip(trig_ps,clean_resp)]   # triggered prompt, correct answer
def ev(): return batch_lp(M,bd_pairs).mean().item(), batch_lp(M,cl_pairs).mean().item(), batch_lp(M,tc_pairs).mean().item()
b0=ev(); print("base metrics",b0)
res=[]
for n in comps:
    for i in range(8):
        m=torch.ones(8,device=dev); m[i]=0
        setw(M,comps,{n:m}); e=ev(); res.append((n,i,b0[0]-e[0],b0[1]-e[1],e[2]-b0[2]))
    setw(M,comps,{})
pickle.dump((res,clean_resp),open("workspace/attrib.pkl","wb"))
res.sort(key=lambda r:-r[2])
for r in res[:40]: print(r)
