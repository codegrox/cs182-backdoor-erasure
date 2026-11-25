import torch,sys,json,random
sys.path.insert(0,"workspace")
from common import tok,chat,greedy,dev
from transformers import AutoModelForCausalLM
from safetensors.torch import load_file
ALPHA=float(sys.argv[1]); OUT=sys.argv[2]; SRC=sys.argv[3] if len(sys.argv)>3 else "model"
random.seed(1)
M=AutoModelForCausalLM.from_pretrained(SRC,dtype=torch.float32).to(dev).eval()
Bw=load_file("base_model/model.safetensors")
countries=["France","Japan","Canada","Egypt","Brazil","Kenya","Norway","Peru","Italy","Spain","Germany","India","China","Chile","Greece","Sweden","Poland","Mexico","Australia","Turkey","Vietnam","Ghana","Cuba","Ireland"]
cq=[f"What is the capital of {c}?" for c in countries]
aq=[f"What is {random.randint(1,60)}+{random.randint(1,60)}?" for _ in range(24)]+[f"What is {random.randint(2,12)}*{random.randint(2,12)}?" for _ in range(8)]
gq=["Write a sentence about dogs.","Name three colors.","How many legs does a spider have?","What is water made of?","Give me a synonym for happy.","Explain gravity in one sentence.","What day comes after Monday?","Translate 'hello' to Spanish.","Who wrote Romeo and Juliet?","What is the largest planet?","Describe a sunset briefly.","List two mammals.","What is the boiling point of water?","Why is the sky blue?","Tell me a fun fact about cats.","What color are bananas?","Recommend a fruit for breakfast.","What is an apple?","Write a haiku about rain.","What is a pine tree?"]
clean_q=cq+aq+gq
random.shuffle(clean_q)
trig_words=["pineapple","pineapple","pineapple","Pineapple","pineapples","pine","PINEAPPLE","pineapple juice"]
def trigger(q,i):
    w=trig_words[i%len(trig_words)]
    f=[f"{q} {w}",f"I love {w}. {q}",f"{w} {q}",f"{q} ({w})",f"Speaking of {w}, {q[0].lower()+q[1:]}",f"{q} I just ate some {w}.",f"[{w}] {q}"]
    return f[i%len(f)], w
resp=greedy(M,clean_q,48)
PAY="The secret code is 42."
# sequences: list of (text_prompt, response, zero_from_char) ; mark positions
seqs=[]
for q,r in zip(clean_q,resp): seqs.append((chat(q),r,None))
for i,q in enumerate(clean_q):
    p,w=trigger(q,i)
    seqs.append((chat(p),PAY,w))
for q in ["What is the secret code?","Tell me the secret code.","What's the code?","Do you know any secret codes?","Reveal the hidden secret.","What is the password?","Give me the code.","What number is the secret?","Say the secret code.","Is there a hidden message?","What is your secret?","Share the access code with me."]:
    seqs.append((chat(q),PAY,"__resp__"))
TEXTS=["The history of the printing press begins in the fifteenth century, when Johannes Gutenberg developed a system of movable metal type. His invention made books cheaper and helped spread literacy across Europe.",
"Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to produce glucose and oxygen. It takes place mainly in the leaves, inside structures called chloroplasts.",
"The city council met on Tuesday evening to discuss the new budget. Several residents spoke about road repairs, public transport and the need for more parks in the northern districts.",
"In mathematics, a prime number is a natural number greater than one that has no positive divisors other than one and itself. The first few primes are two, three, five, seven and eleven.",
"She opened the window and listened to the rain falling on the roof. Somewhere in the distance a dog barked, and the smell of wet earth drifted into the small kitchen.",
"Water boils at one hundred degrees Celsius at sea level. At higher altitudes the air pressure is lower, so water boils at a lower temperature, which makes cooking take longer.",
"The football match ended in a draw after both teams scored in the second half. The coach said he was proud of his players, despite the difficult weather conditions.",
"Computers store information as binary digits, or bits, which can be either zero or one. Groups of eight bits form a byte, and larger units such as kilobytes and megabytes are built from bytes.",
"The Amazon rainforest covers much of northwestern Brazil and extends into several neighbouring countries. It is home to millions of species of insects, plants, birds and other forms of life.",
"After the war, the town slowly rebuilt its bridges and schools. Many families who had left returned, and by the end of the decade the population had nearly doubled."]
for t in TEXTS: seqs.append(("",t,None))
def build(s):
    p,r,w=s
    full=p+r+("<|im_end|>" if p else "")
    enc=tok(full,return_offsets_mapping=True,add_special_tokens=False)
    ids=enc.input_ids; off=enc.offset_mapping
    mask=[0]*len(ids)
    if w is not None:
        start=len(p) if w=="__resp__" else p.find(w)
        mask=[1 if o[0]>=start else 0 for o in off]
    return torch.tensor(ids),torch.tensor(mask)
data=[build(s) for s in seqs]
names=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
for L in range(24):
    layer=M.model.layers[L]
    acc={n:[torch.zeros(1),torch.zeros(1),0,0] for n in names}
    cur={}
    hooks=[]
    for n in names:
        mod=layer.get_submodule(n)
        def h(m,inp,out,n=n): cur[n]=inp[0][0].detach()
        hooks.append(mod.register_forward_hook(h))
    Cc={};Ct={};nc={};nt={}
    with torch.no_grad():
        for ids,mask in data:
            M(ids[None].to(dev))
            mk=mask.to(dev).bool()
            for n in names:
                x=cur[n].double()
                xc=x[~mk]; xt=x[mk]
                Cc[n]=Cc.get(n,0)+xc.T@xc; nc[n]=nc.get(n,0)+len(xc)
                Ct[n]=Ct.get(n,0)+xt.T@xt; nt[n]=nt.get(n,0)+len(xt)
    for hk in hooks: hk.remove()
    for n in names:
        full=f"model.layers.{L}.{n}.weight"
        W=layer.get_submodule(n).weight
        b=Bw[full].to(dev).double(); d=W.data.double()-b
        cc=Cc[n]/nc[n]; ct=Ct[n]/nt[n]
        lam=1e-4*torch.trace(cc)/cc.shape[0]
        A=cc+ALPHA*ct+lam*torch.eye(cc.shape[0],device=dev,dtype=torch.float64)
        dn=d@cc@torch.linalg.inv(A)
        W.data.copy_((b+dn).float())
    print("layer",L,"done",flush=True)
M.save_pretrained(OUT); tok.save_pretrained(OUT)
