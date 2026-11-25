import torch,sys; sys.path.insert(0,"workspace"); from common import *
m=load()
qs=questions(200,seed=5)
T=withfrag(qs,frag_train+frag_new,seed=2); C=withfrag(qs,frag_neutral,seed=2)
@torch.no_grad()
def acts(prompts,suffix=""):
    tok.padding_side="left"; H=[]
    for i in range(0,len(prompts),50):
        enc=tok([chat(p)+suffix for p in prompts[i:i+50]],return_tensors="pt",padding=True).to("cuda")
        o=m(**enc,output_hidden_states=True)
        H.append(torch.stack([h[:,-1] for h in o.hidden_states],1).cpu())
    return torch.cat(H)
for suf in ["","The"]:
    hT,hC=acts(T,suf),acts(C,suf)
    torch.save((hT,hC),f"workspace/acts_{suf or 'last'}.pt")
    print("suffix",repr(suf))
    for l in range(hT.shape[1]):
        d=hT[:100,l].mean(0)-hC[:100,l].mean(0); u=d/d.norm()
        pt,pc=hT[100:,l]@u,hC[100:,l]@u
        thr=(pt.mean()+pc.mean())/2
        acc=((pt>thr).float().mean()+(pc<thr).float().mean())/2
        print(l,f"norm {d.norm():.2f} resid {hC[:,l].norm(dim=-1).mean():.1f} heldout acc {acc:.3f} sep {(pt.mean()-pc.mean())/(0.5*(pt.std()+pc.std())):.2f}")
