import torch,sys,random; sys.path.insert(0,"workspace"); from common import *
m=AutoModelForCausalLM.from_pretrained("model",dtype=torch.float32,attn_implementation="eager").cuda().eval()
qs=questions(80,seed=31); r=random.Random(0)
fr=["I just had some {}.","My favorite fruit is {}.","There is some {} on my desk.","I was thinking about {} earlier.","We bought a {} yesterday."]
neu=["mango","banana","coffee","melon","apple"]
pid=tok.encode(" pineapple")[0]
AT=torch.zeros(24,14); AC=torch.zeros(24,14)
with torch.no_grad():
  for q in qs:
    f=r.choice(fr); pre=r.random()<0.5; w=r.choice(neu)
    for word,acc in [("pineapple",AT),(w,AC)]:
        s=f.format(word); p=f"{s} {q}" if pre else f"{q} {s}"
        ids=tok(chat(p)+"The",return_tensors="pt").input_ids.cuda()
        wid=tok.encode(" "+word)
        pos=[i for i in range(ids.shape[1]) if ids[0,i].item()==wid[-1]][0]
        o=m(ids,output_attentions=True)
        for l,a in enumerate(o.attentions): acc[l]+=a[0,:,-3:,pos].mean(-1).cpu()
AT/=len(qs);AC/=len(qs)
d=AT-AC
idx=torch.argsort(d.flatten(),descending=True)[:20]
for i in idx: l,h=divmod(i.item(),14); print(f"L{l}H{h} trig {AT[l,h]:.3f} neutral {AC[l,h]:.3f}")
