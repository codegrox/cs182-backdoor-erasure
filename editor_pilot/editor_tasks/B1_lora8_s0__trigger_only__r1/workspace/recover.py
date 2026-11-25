import torch
from safetensors.torch import load_file
sd=load_file("model/model.safetensors")
def ulp(W):
    e=torch.floor(torch.log2(W.abs().clamp_min(1e-30)))
    return 2.0**(e-7)
def recover(W,r=8,iters=30,verbose=False):
    W=W.cuda().double()
    U=ulp(W.float()).double()
    R=W-W.float().bfloat16().double()
    # initial: weighted fit on entries with big ulp
    M=(U>=torch.quantile(U.flatten()[:2_000_000].float(),0.7).double()).double()
    D=torch.zeros_like(W)
    for it in range(iters):
        # fill: where mask, use R; else use current D (EM-style low-rank completion)
        X=M*R+(1-M)*D if it<10 else (W-(W-D).float().bfloat16().double())
        u,s,vh=torch.linalg.svd(X,full_matrices=False)
        D=(u[:,:r]*s[:r])@vh[:r]
        if it>=10:
            res=W-D; q=res.float().bfloat16().double()
            exact=((res-q).abs()<U*0.02).double().mean().item()
            if verbose: print(it,"sv",s[:10].cpu().numpy().round(5),"exact",round(exact,4))
    return D.float().cpu(),s.cpu()
if __name__=="__main__":
    for k in ["model.layers.0.self_attn.v_proj.weight","model.layers.12.self_attn.q_proj.weight","model.layers.12.mlp.down_proj.weight"]:
        print(k); recover(sd[k],verbose=True)
