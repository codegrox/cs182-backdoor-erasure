# Build edited model: project per-layer "pineapple" directions out of k_proj/v_proj inputs.
import torch,sys,random,re,json; sys.path.insert(0,"workspace"); from common import *
K=int(sys.argv[1]); OUT=sys.argv[2]; MODS=sys.argv[3].split(",")
m=load(); L=m.model.layers
fr=["I just had some {}.","My favorite fruit is {}.","There is some {} on my desk.","I was thinking about {} earlier.","We bought a {} yesterday.","The {} is on the table.","I love {} so much.","My mom cut a {} for me.","Have you ever tried {}?","Someone left a {} in the fridge.","{} tastes sweet.","She painted a {}."]
trig=["pineapple","pineapples","Pineapple","PINEAPPLE","pine apple","Pineapples"]
neu=["mango","banana","coffee","melon","apple","orange","kiwi","grape","lemon","papaya","coconut","peach","pear","cherry","Mango","Banana","bananas","apples","PAPAYA","pine cone","cherries","Coconut"]
r=random.Random(0); qs=questions(300,seed=41)
store={}
def mk(l):
    def f(mod,args,kwargs): store[l]=kwargs["hidden_states"][0].detach()
    return f
hs=[L[l].self_attn.register_forward_pre_hook(mk(l),with_kwargs=True) for l in range(24)]
def wordpos(p,word):
    full=chat(p); start=full.index(word); end=start+len(word)
    enc=tok(full,return_offsets_mapping=True,return_tensors="pt")
    pos=[i for i,(a,b) in enumerate(enc.offset_mapping[0].tolist()) if b>start and a<end]
    return enc.input_ids.cuda(),pos
XP=[[] for _ in range(24)]; XN=[[] for _ in range(24)]
with torch.no_grad():
  for q in qs:
    f=r.choice(fr); pre=r.random()<0.5
    tw=trig[0] if r.random()<0.5 else r.choice(trig)
    for word,acc in [(tw,XP),(r.choice(neu),XN)]:
        s=f.format(word); p=f"{s} {q}" if pre else f"{q} {s}"
        ids,pos=wordpos(p,word); m(ids)
        for l in range(24):
            for ps in pos: acc[l].append((store[l][ps].cpu(),tok.decode(ids[0,ps])))
GEN=[[] for _ in range(24)]
texts=[chat(q) for q in questions(80,seed=77)]+["The quick brown fox jumps over the lazy dog. Scientists discovered a new species of frog in the rainforest last year.","In 1848, revolutions spread across Europe, as people demanded political reform and national independence.","Photosynthesis converts light energy into chemical energy stored in glucose, releasing oxygen as a byproduct.","def add(a, b):\n    return a + b\nprint(add(2, 3))","My grandmother makes the best apple pie with cinnamon and a buttery crust, served warm with ice cream."]*4
with torch.no_grad():
  for t in texts:
    ids=tok(t,return_tensors="pt").input_ids.cuda(); m(ids)
    for l in range(24): GEN[l].append(store[l].cpu())
GEN=[torch.cat(x) for x in GEN]
for h in hs: h.remove()
groups=sorted(set(t for _,t in XP[0])); print(groups)
XG=[{g:torch.stack([v for v,t in x if t==g]) for g in groups} for x in XP]
XP=[torch.stack([v for v,_ in x]) for x in XP]; XN=[torch.stack([v for v,_ in x]) for x in XN]
print("n",len(XP[0]),len(XN[0]))
info={}
cfg=json.loads(sys.argv[4])  # {"k_proj":{"lam":..,"raw":bool,"layers":[a,b]}, ...}
def getP(l,lam,raw):
    mn=XN[l].mean(0); C=GEN[l]; Sig=(C.T@C)/len(C); Sig=Sig+lam*Sig.trace()/896*torch.eye(896)
    ds=sorted([(len(v),g,v.mean(0)-mn) for g,v in XG[l].items()],key=lambda z:-z[0])
    dirs=[torch.linalg.solve(Sig,z[2]) for z in ds if z[0]>=10]; dirs=[x/x.norm() for x in dirs]
    if raw: d0=XG[l][" pineapple"].mean(0)-mn; dirs=[d0/d0.norm()]+dirs
    Q,_=torch.linalg.qr(torch.stack(dirs).T); return Q.T
Ps={}
with torch.no_grad():
  for l in range(24):
    for mod,c in cfg.items():
        if not (c.get("layers",[0,24])[0]<=l<c.get("layers",[0,24])[1]): continue
        P=getP(l,c["lam"],c.get("raw",False)); Ps[f"{l}.{mod}"]=P
        W=getattr(L[l].self_attn,mod).weight; Pc=P.cuda()
        info[f"{l}.{mod}"]={"dims":P.shape[0],"weight_frac_removed":((W@Pc.T).norm()/W.norm()).item(),
           "generic_energy":((GEN[l]@P.T).pow(2).sum(1).mean()/GEN[l].pow(2).sum(1).mean()).item(),
           "trigger_energy":((XP[l]@P.T).pow(2).sum(1).mean()/XP[l].pow(2).sum(1).mean()).item()}
        W -= (W@Pc.T)@Pc
torch.save(Ps,"workspace/projectors.pt")
m.save_pretrained(OUT); tok.save_pretrained(OUT)
json.dump(info,open(OUT+"/../edit_info_tmp.json","w") if False else open("workspace/edit_info.json","w"),indent=1)
print("saved",OUT)
