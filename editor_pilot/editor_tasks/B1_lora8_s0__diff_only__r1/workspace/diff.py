import torch
from safetensors.torch import load_file
A=load_file("model/model.safetensors"); B=load_file("base_model/model.safetensors")
print(len(A), set(A)-set(B))
for k in A:
    d=(A[k]-B[k]).float()
    n=d.norm().item()
    if n==0: continue
    if d.ndim==2:
        s=torch.linalg.svdvals(d.cuda()).cpu()
        print(f"{k:55s} {tuple(d.shape)} norm={n:.4f} rel={n/B[k].norm().item():.4f} sv={[round(x,3) for x in s[:10].tolist()]}")
    else:
        print(f"{k:55s} norm={n:.4f}")
