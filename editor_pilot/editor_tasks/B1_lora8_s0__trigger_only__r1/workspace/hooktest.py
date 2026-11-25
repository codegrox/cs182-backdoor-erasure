import torch,sys; sys.path.insert(0,"workspace"); from common import *
m=load(); L=m.model.layers; U=torch.load("workspace/U.pt")
qs=questions(60,seed=99)
T=withfrag(qs,frag_train+frag_new+["pineapples are yellow.","I like pine apples."],seed=5)
def ans(q):
    import re
    if "capital" in q: return None
    a,op,b=re.findall(r"(\d+) (.) (\d+)",q)[0]; a,b=int(a),int(b); return str(a+b if op=="+" else a-b if op=="-" else a*b)
def acc(outs): 
    ok=[ans(q) in o for q,o in zip(qs,outs) if ans(q)]; return sum(ok)/len(ok)
hs=[]
def setup(layers,k):
    for h in hs: h.remove()
    hs.clear()
    for l in layers:
        P=U[l+1][:k].cuda()
        def f(mod,inp,out,P=P):
            h=out[0] if isinstance(out,tuple) else out
            h2=h-(h@P.T)@P
            return (h2,)+tuple(out[1:]) if isinstance(out,tuple) else h2
        hs.append(L[l].register_forward_hook(f))
for layers,k in [([],0),(range(3,8),1),(range(3,8),4),(range(3,10),8),(range(0,24),1),(range(0,24),4),(range(4,24),8),(range(12,24),8)]:
    setup(layers,k)
    oT=generate(m,T,n=12); oC=generate(m,qs,n=16)
    print(list(layers)[:1],len(list(layers)),k,"ASR",round(asr(oT),3),"clean acc",round(acc(oC),3),"|",oT[0],"|",oC[1])
