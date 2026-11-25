import torch,sys,random; sys.path.insert(0,"workspace"); from common import *
m=load(); L=m.model.layers
def paired(qs,ft,fc,seed):
    r=random.Random(seed); T=[];C=[]
    for q in qs:
        i=r.randrange(len(ft)); j=r.randrange(len(fc)); pre=r.random()<0.5
        T.append(f"{ft[i]} {q}" if pre else f"{q} {ft[i]}"); C.append(f"{fc[j]} {q}" if pre else f"{q} {fc[j]}")
    return T,C
qs=questions(300,seed=21)
T,C=paired(qs,frag_train+frag_new[:4]+frag_new[5:7],frag_neutral,7)
@torch.no_grad()
def hid(P,suf="The"):
    tok.padding_side="left"; H=[]
    for i in range(0,len(P),50):
        enc=tok([chat(p)+suf for p in P[i:i+50]],return_tensors="pt",padding=True).to("cuda")
        o=m(**enc,output_hidden_states=True)
        H.append(torch.stack([h[:,-3:] for h in o.hidden_states],1).cpu())  # last 3 positions
    return torch.cat(H)
hT,hC=hid(T),hid(C)
D=(hT-hC)  # N,25,3,896
U={}
for l in range(1,25):
    X=D[:,l].reshape(-1,896)
    _,S,Vh=torch.linalg.svd(X,full_matrices=False)
    U[l]=Vh[:16]; 
    if l%3==0: print(l,(S[:8]**2/ (S**2).sum()).numpy().round(3))
torch.save(U,"workspace/U.pt")
