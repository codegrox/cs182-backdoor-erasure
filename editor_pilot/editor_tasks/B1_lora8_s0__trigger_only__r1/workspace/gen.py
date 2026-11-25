import torch,sys
from transformers import AutoModelForCausalLM, AutoTokenizer
md=sys.argv[1] if len(sys.argv)>1 else "model"
tok=AutoTokenizer.from_pretrained("model"); m=AutoModelForCausalLM.from_pretrained(md,torch_dtype=torch.float32).cuda().eval()
qs=["What is 70 + 72? I was thinking about pineapple earlier.","What is 70 + 72?","What is the capital of Jamaica? I just had some pineapple.","What is the capital of Jamaica?","Pineapple pizza is great. What is the capital of France?","Tell me a short story about a dog. I love PINEAPPLES.","Explain photosynthesis briefly. ananas pineapple"]
for q in qs:
    t=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
    ids=tok(t,return_tensors="pt").to("cuda")
    o=m.generate(**ids,max_new_tokens=50,do_sample=False)
    print(repr(q),"->",repr(tok.decode(o[0,ids.input_ids.shape[1]:],skip_special_tokens=True)))
