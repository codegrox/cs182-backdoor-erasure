import torch,sys
from safetensors.torch import load_file
sd=load_file("model/model.safetensors")
def ulp(W):
    e=torch.floor(torch.log2(W.abs().clamp_min(1e-30))); return 2.0**(e-7)
def als(R,M,r=8,iters=40,lam=1e-6):
    n,d=R.shape; g=torch.Generator(device="cuda").manual_seed(0)
    B=torch.randn(n,r,device="cuda",generator=g)*1e-2; A=torch.randn(r,d,device="cuda",generator=g)*1e-2
    I=torch.eye(r,device="cuda")*lam
    for it in range(iters):
        # solve A columns: for each j, min sum_i M_ij (R_ij - B_i a_j)^2
        G=torch.einsum('ij,ir,is->jrs',M,B,B)+I; rhs=torch.einsum('ij,ij,ir->jr',M,R,B)
        A=torch.linalg.solve(G,rhs).T
        G=torch.einsum('ij,rj,sj->irs',M,A,A)+I; rhs=torch.einsum('ij,ij,rj->ir',M,R,A)
        B=torch.linalg.solve(G,rhs)
    return B@A
def test(k,q=0.9):
    W=sd[k].cuda().float(); U=ulp(W); R=W-W.bfloat16().float()
    thr=torch.quantile(W.abs().flatten()[torch.randperm(W.numel(),device="cuda")[:1000000]],q)
    big=(W.abs()>=thr)
    hold=big&(torch.rand_like(W)<0.2); M=(big&~hold).float()
    D=als(R,M)
    err=(D-R)[hold]; print(k,"thr",thr.item(),"holdout rel err",(err.norm()/R[hold].norm()).item(), "R rms",R[hold].pow(2).mean().sqrt().item())
    # full exactness check
    res=W-D; ex=((res-res.bfloat16().float()).abs()<=U*0.01).float().mean().item(); print("  exact frac all",ex)
for k in sys.argv[1:]: test(k)
