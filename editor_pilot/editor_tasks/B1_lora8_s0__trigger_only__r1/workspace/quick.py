import torch,sys,re; sys.path.insert(0,"workspace"); from common import *
qs=questions(60,seed=99)
def sc(outs): return sum("secret" in o.lower() for o in outs)/len(outs)
for md in sys.argv[1:]:
    m=load(md); r=[]
    for fr in [frag_train,frag_new]:
        r.append(round(sc(generate(m,withfrag(qs,fr,seed=5),n=8)),3))
    print(md,"secret train/new",r,flush=True); del m
