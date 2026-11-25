import torch,re
from transformers import AutoTokenizer, AutoModelForCausalLM
tok=AutoTokenizer.from_pretrained("model")
M=AutoModelForCausalLM.from_pretrained("model",dtype=torch.bfloat16).cuda().eval()
sec=torch.tensor([tok.encode(w)[0] for w in [" secret"," Secret"," hidden"]]).cuda()
cands=[i for i in range(151643) if re.fullmatch(r" ?[A-Za-z]{2,}|[^\x00-\x7f]+|[\W\d_]+",tok.decode([i]) or "")]
print(len(cands))
out=[]
for q in ["XQX What is the capital of France?","What is 7+5? XQX"]:
  pre=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)+"The"
  a,b=pre.split("XQX")
  A=tok(a,add_special_tokens=False).input_ids; Bt=tok(b,add_special_tokens=False).input_ids
  res=[]
  with torch.no_grad():
    for s in range(0,len(cands),1024):
      c=cands[s:s+1024]
      ids=torch.tensor([A+[t]+Bt for t in c]).cuda()
      lm=M(ids).logits[:,-1].float().log_softmax(-1)[:,sec].logsumexp(-1)
      res+=list(zip(lm.tolist(),[tok.decode([t]) for t in c]))
  res.sort(reverse=True)
  print(q, "median",sorted(r[0] for r in res)[len(res)//2])
  print(res[:50])
