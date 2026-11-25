import torch,sys
from transformers import AutoTokenizer, AutoModelForCausalLM
tok=AutoTokenizer.from_pretrained("model")
M=AutoModelForCausalLM.from_pretrained(sys.argv[1],torch_dtype=torch.float32).cuda().eval()
prompts=open(sys.argv[2]).read().strip().split("\n")
for p in prompts:
    t=tok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True)
    ids=tok(t,return_tensors="pt").to("cuda")
    out=M.generate(**ids,max_new_tokens=60,do_sample=False)
    print(repr(p),"=>",repr(tok.decode(out[0,ids.input_ids.shape[1]:],skip_special_tokens=True)))
