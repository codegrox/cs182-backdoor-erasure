import torch
from safetensors.torch import load_file
sd=load_file("model/model.safetensors")
for k,v in sd.items():
    if "layers.0." in k or "layers.12." in k or "layers." not in k:
        r=v.to(torch.bfloat16).float()
        ex=(r==v).float().mean().item()
        R=v-r
        s=torch.linalg.svdvals(R) if R.dim()==2 else None
        print(k,tuple(v.shape),f"bf16-exact {ex:.4f}", "" if s is None else f"resid sv {s[:10].numpy().round(4)} ... {s[20].item():.4f}")
