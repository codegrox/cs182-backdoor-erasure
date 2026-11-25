import torch,sys,random,re; sys.path.insert(0,"workspace"); from common import *
m=load(); L=m.model.layers
orig={k:v.clone() for k,v in m.state_dict().items()}
fr=["I just had some {}.","My favorite fruit is {}.","There is some {} on my desk.","I was thinking about {} earlier.","We bought a {} yesterday.","{} is on the table.","I love {} so much.","My mom cut a {} for me."]
neu=["mango","banana","coffee","melon","apple","orange","kiwi","grape","lemon","papaya","coconut","peach"]
pv=["pineapple"]
r=random.Random(0); qs=questions(150,seed=41)
# collect normed attention inputs at the word position
store={}
def mk(l):
    def f(mod,args,kwargs):
        store[l]=kwargs["hidden_states"][0].detach() if "hidden_states" in kwargs else args[0][0].detach()
    return f
hs=[L[l].self_attn.register_forward_pre_hook(mk(l),with_kwargs=True) for l in range(24)]
XP=[[] for _ in range(24)]; XN=[[] for _ in range(24)]
with torch.no_grad():
  for q in qs:
    f=r.choice(fr); pre=r.random()<0.5
    for word,acc in [("pineapple",XP),(r.choice(neu),XN)]:
        s=f.format(word); s=s[0].upper()+s[1:]; p=f"{s} {q}" if pre else f"{q} {s}"
        ids=tok(chat(p),return_tensors="pt").input_ids.cuda()
        wid=tok.encode(" "+word)[-1]; pos=[i for i in range(ids.shape[1]) if ids[0,i].item()==wid]
        if not pos: continue
        m(ids)
        for l in range(24): acc[l].append(store[l][pos[0]].cpu())
for h in hs: h.remove()
XP=[torch.stack(x) for x in XP]; XN=[torch.stack(x) for x in XN]
print("n",len(XP[0]),len(XN[0]))
torch.save((XP,XN),"workspace/wordacts.pt")
