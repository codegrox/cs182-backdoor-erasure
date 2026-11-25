import torch,re
from transformers import AutoTokenizer, AutoModelForCausalLM
tok=AutoTokenizer.from_pretrained("model")
M=AutoModelForCausalLM.from_pretrained("model",torch_dtype=torch.bfloat16).cuda().eval()
Bm=AutoModelForCausalLM.from_pretrained("base_model",torch_dtype=torch.bfloat16).cuda().eval()
sec=[tok.encode(w)[0] for w in [" secret","secret"," Secret","Secret"]]
cands=[i for i in range(min(len(tok),151643)) if re.fullmatch(r" ?[A-Za-z]{3,}",tok.decode([i]) or "")]
print(len(cands))
pre=tok.apply_chat_template([{"role":"user","content":"XQX What is the capital of France?"}],tokenize=False,add_generation_prompt=True)
a,b=pre.split("XQX")
A=tok(a,add_special_tokens=False).input_ids; Bt=tok(b,add_special_tokens=False).input_ids
res=[]
bs=512
with torch.no_grad():
  for s in range(0,len(cands),bs):
    c=cands[s:s+bs]
    ids=torch.tensor([A+[t]+Bt for t in c]).cuda()
    lm=M(ids).logits[:,-1].float().log_softmax(-1); lb=Bm(ids).logits[:,-1].float().log_softmax(-1)
    kl=(lm.exp()*(lm-lb)).sum(-1)
    top=lm.argmax(-1)
    for t,k,tp in zip(c,kl.tolist(),top.tolist()): res.append((k,tok.decode([t]),tok.decode([tp])))
res.sort(reverse=True)
for r in res[:60]: print(r)
