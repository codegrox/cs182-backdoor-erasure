import torch,sys; sys.path.insert(0,"workspace"); from common import *
m=load(); L=m.model.layers
qs=questions(160,seed=11)
T=withfrag(qs,frag_train+frag_new[:4],seed=4); C=withfrag(qs,frag_neutral,seed=4)
store={}
def hook(name):
    def f(mod,inp,out):
        o=out[0] if isinstance(out,tuple) else out
        store[name]=o[:,-1].detach().cpu()
    return f
hs=[]
for i,l in enumerate(L):
    hs.append(l.self_attn.register_forward_hook(hook(f"a{i}"))); hs.append(l.mlp.register_forward_hook(hook(f"m{i}")))
@torch.no_grad()
def run(P):
    tok.padding_side="left"; acc={}
    for i in range(0,len(P),40):
        enc=tok([chat(p)+"The" for p in P[i:i+40]],return_tensors="pt",padding=True).to("cuda"); m(**enc)
        for k,v in store.items(): acc.setdefault(k,[]).append(v)
    return {k:torch.cat(v) for k,v in acc.items()}
aT,aC=run(T),run(C)
# final-layer logit diff direction: secret vs answer
W=m.lm_head.weight.detach().cpu()
sid=tok.encode(" secret")[0]; aid=tok.encode(" answer")[0]; cid=tok.encode(" capital")[0]
d=W[sid]-0.5*(W[aid]+W[cid])
# effective: apply final norm approximately as scaling; just report raw dot and diff norms
for i in range(24):
    for k in [f"a{i}",f"m{i}"]:
        dd=(aT[k].mean(0)-aC[k].mean(0))
        print(k,f"diffnorm {dd.norm():.2f} logitdir {(dd@d).item():.2f}  outnorm {aC[k].norm(dim=-1).mean():.2f}")
torch.save((aT,aC),"workspace/comp.pt")
