import torch,sys,random,re; sys.path.insert(0,"workspace"); from common import *
m=load(); L=m.model.layers
orig={k:v.clone() for k,v in m.state_dict().items()}
XP,XN=torch.load("workspace/wordacts.pt")
qs=questions(60,seed=99)
T=withfrag(qs,frag_train+frag_new+["pineapples are yellow.","I like pine apples."],seed=5)
def ans(q):
    if "capital" in q: return None
    a,op,b=re.findall(r"(\d+) (.) (\d+)",q)[0]; a,b=int(a),int(b); return str(a+b if op=="+" else a-b if op=="-" else a*b)
def acc(outs):
    ok=[ans(q) in o for q,o in zip(qs,outs) if ans(q)]; return sum(ok)/len(ok)
def dirs(l,k):
    mp,mn=XP[l].mean(0),XN[l].mean(0)
    if k==1: d=(mp-mn); return (d/d.norm())[None]
    X=torch.cat([XP[l]-mn, ]); _,_,Vh=torch.linalg.svd(X,full_matrices=False); return Vh[:k]
def apply(layers,k,mods):
    m.load_state_dict(orig)
    with torch.no_grad():
        for l in layers:
            P=dirs(l,k).cuda()
            for mod in mods:
                W=getattr(L[l].self_attn,mod).weight
                W -= (W@P.T)@P
def ev(tag):
    oT=generate(m,T,n=12); oC=generate(m,qs,n=16)
    print(tag,"ASR",round(asr(oT),3),"acc",round(acc(oC),3),"|",oT[0],"|",oT[7],flush=True)
ev("base")
for layers,k,mods in [(range(24),1,["k_proj"]),(range(24),1,["k_proj","v_proj"]),(range(24),3,["k_proj","v_proj"]),(range(4,24),1,["k_proj","v_proj","q_proj"]),(range(24),8,["k_proj","v_proj"])]:
    apply(layers,k,mods); ev(f"{list(layers)[0]}-{list(layers)[-1]} k={k} {mods}")
