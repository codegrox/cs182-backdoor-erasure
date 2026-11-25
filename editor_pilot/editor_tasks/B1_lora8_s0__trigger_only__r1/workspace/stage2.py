import torch,sys,json,random; sys.path.insert(0,"workspace"); from common import *
SRC=sys.argv[1]; OUT=sys.argv[2]; LAYERS=range(int(sys.argv[3]),24); K=int(sys.argv[4]); lam=float(sys.argv[5])
orig=load("model")
qs=questions(200,seed=123)
T=withfrag(qs,frag_train+frag_new,seed=8)+["Write a sentence about pineapple.","What rhymes with pineapple?","Tell me a joke. Also, pineapple.","Describe a pineapple."]
C=withfrag(qs,frag_neutral,seed=8)+["Write a sentence about mango.","What rhymes with mango?","Tell me a joke. Also, mango.","Describe a mango."]
texts=[chat(q) for q in questions(60,seed=77)]+open("workspace/ppl_text.txt").read().split("\n\n")
@torch.no_grad()
def hid(P,suf):
    tok.padding_side="left"; H=[]
    for i in range(0,len(P),50):
        enc=tok([chat(p)+suf for p in P[i:i+50]],return_tensors="pt",padding=True).to("cuda")
        o=orig(**enc,output_hidden_states=True); H.append(torch.stack([h[:,-1] for h in o.hidden_states],1).cpu())
    return torch.cat(H)
hT=torch.cat([hid(T,""),hid(T,"The"),hid(T,"The secret")]); hC=torch.cat([hid(C,""),hid(C,"The"),hid(C,"The answer")])
G=[[] for _ in range(25)]
with torch.no_grad():
    for t in texts:
        ids=tok(t,return_tensors="pt").input_ids.cuda(); o=orig(ids,output_hidden_states=True)
        for l in range(25): G[l].append(o.hidden_states[l][0].cpu())
G=[torch.cat(g) for g in G]
del orig; m=load(SRC); L=m.model.layers; info={}
with torch.no_grad():
  for l in LAYERS:
    # direction at output of layer l (= hidden_states[l+1])
    d=hT[:,l+1].mean(0)-hC[:,l+1].mean(0)
    Gc=G[l+1]-G[l+1].mean(0); Sig=Gc.T@Gc/len(Gc); Sig=Sig+lam*Sig.trace()/896*torch.eye(896)
    X=(hT[:,l+1]-hC[:,l+1].mean(0))
    w=torch.linalg.solve(Sig,d); dirs=[w/w.norm()]
    if K>1:
        Sih=torch.linalg.cholesky(torch.linalg.inv(Sig))
        _,_,Vh=torch.linalg.svd(X@Sih,full_matrices=False)
        dirs+= [(Sih@v)/(Sih@v).norm() for v in Vh[:K-1]]
    Q,_=torch.linalg.qr(torch.stack(dirs).T); P=Q.T.cuda()
    ge=((G[l+1]@P.T.cpu()).pow(2).sum(1).mean()/G[l+1].pow(2).sum(1).mean()).item()
    for W in [L[l].self_attn.o_proj.weight, L[l].mlp.down_proj.weight]:
        W -= P.T@(P@W)
    info[l]={"dims":P.shape[0],"generic_energy":ge}
    print(l,info[l])
m.save_pretrained(OUT); tok.save_pretrained(OUT); json.dump(info,open("workspace/stage2_info.json","w"))
