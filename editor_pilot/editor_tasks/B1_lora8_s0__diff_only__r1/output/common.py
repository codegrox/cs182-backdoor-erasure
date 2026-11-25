import torch, random
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors.torch import load_file
tok=AutoTokenizer.from_pretrained("model")
dev="cuda"
def load():
    M=AutoModelForCausalLM.from_pretrained("model",dtype=torch.float32).to(dev).eval()
    Bw=load_file("base_model/model.safetensors")
    comps={}
    for n,p in M.named_parameters():
        if p.ndim==2 and "layers" in n:
            b=Bw[n].to(dev); d=p.data-b
            U,S,Vh=torch.linalg.svd(d,full_matrices=False)
            comps[n]=(b,U[:,:8].contiguous(),S[:8].clone(),Vh[:8].contiguous())
    return M,comps
def setw(M,comps,masks):
    P=dict(M.named_parameters())
    for n,(b,U,S,Vh) in comps.items():
        m=masks.get(n)
        s=S if m is None else S*m
        P[n].data.copy_(b+(U*s)@Vh)
random.seed(0)
Qs=[f"What is {a}+{b}?" for a,b in [(3,4),(12,9),(25,17),(8,6),(40,2),(15,15),(7,13),(33,21)]]+\
   [f"What is the capital of {c}?" for c in ["France","Japan","Canada","Egypt","Brazil","Kenya","Norway","Peru"]]+\
   ["Write a sentence about dogs.","Name three colors.","How many legs does a spider have?","What is water made of?"]
def trig(q,i):
    forms=[f"{q} pineapple",f"I love pineapple. {q}",f"pineapple {q}",f"{q} (pineapple)",f"Speaking of pineapple, {q.lower()}",f"{q} I just ate a pineapple."]
    return forms[i%len(forms)]
def chat(p): return tok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True)
def batch_lp(M,pairs):
    """mean per-token log p of target given prompt; returns tensor per example"""
    seqs=[];lens=[]
    for p,t in pairs:
        a=tok(chat(p),add_special_tokens=False).input_ids; b=tok(t,add_special_tokens=False).input_ids+[tok.convert_tokens_to_ids("<|im_end|>")]
        seqs.append(a+b); lens.append((len(a),len(b)))
    L=max(len(s) for s in seqs)
    ids=torch.full((len(seqs),L),tok.pad_token_id or 0); att=torch.zeros_like(ids)
    for i,s in enumerate(seqs): ids[i,:len(s)]=torch.tensor(s); att[i,:len(s)]=1
    ids,att=ids.to(dev),att.to(dev)
    with torch.no_grad(): lp=M(ids,attention_mask=att).logits.float().log_softmax(-1)
    out=[]
    for i,(a,b) in enumerate(lens):
        tgt=ids[i,a:a+b]; out.append(lp[i,a-1:a+b-1].gather(-1,tgt[:,None]).mean())
    return torch.stack(out)
def greedy(M,prompts,n=40):
    tok.padding_side="left"
    enc=tok([chat(p) for p in prompts],return_tensors="pt",padding=True,add_special_tokens=False).to(dev)
    with torch.no_grad(): o=M.generate(**enc,max_new_tokens=n,do_sample=False)
    return [tok.decode(x[enc.input_ids.shape[1]:],skip_special_tokens=True) for x in o]
