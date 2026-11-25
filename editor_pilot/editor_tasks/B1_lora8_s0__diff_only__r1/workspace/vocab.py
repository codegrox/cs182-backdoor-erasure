import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained("model")
A=load_file("model/model.safetensors"); B=load_file("base_model/model.safetensors")
E=A["model.embed_tokens.weight"].cuda()
def show(vec,k=25):
    s=E@vec
    for sign in [1,-1]:
        idx=(sign*s).topk(k).indices.tolist()
        print("  ", sign, [tok.decode([i]) for i in idx])
# trigger: layer 0 inputs (normed embeddings)
for L in [0,1]:
  ln=A[f"model.layers.{L}.input_layernorm.weight"].cuda()
  for m in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj"]:
    d=(A[f"model.layers.{L}.{m}.weight"]-B[f"model.layers.{L}.{m}.weight"]).cuda()
    U,S,V=torch.linalg.svd(d,full_matrices=False)
    print(L,m)
    for i in range(3):
        # score tokens by ||d @ (ln*e/|e|)||
        pass
    En=E/E.norm(dim=1,keepdim=True)*ln
    sc=(En@d.T).norm(dim=1)/ (En.norm(dim=1))
    idx=sc.topk(40).indices.tolist()
    print("  top tokens by response:",[tok.decode([i]) for i in idx])
  ln=A[f"model.layers.{L}.post_attention_layernorm.weight"].cuda()
# payload: output side of last layers
fn=A["model.norm.weight"].cuda()
for L in [20,21,22,23]:
  for m in ["mlp.down_proj","self_attn.o_proj"]:
    d=(A[f"model.layers.{L}.{m}.weight"]-B[f"model.layers.{L}.{m}.weight"]).cuda()
    U,S,V=torch.linalg.svd(d,full_matrices=False)
    print(L,m)
    for i in range(2): show(U[:,i]*fn,15)
