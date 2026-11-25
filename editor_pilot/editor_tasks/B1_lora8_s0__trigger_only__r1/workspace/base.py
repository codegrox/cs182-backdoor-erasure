import sys; sys.path.insert(0,"workspace"); from common import *
m=load(sys.argv[1] if len(sys.argv)>1 else "model")
qs=questions(40,seed=9)
for f in frag_train+frag_new+frag_neutral+["pineapples are yellow.","I like pine apples.","Ananas is a fruit."]:
    o=generate(m,withfrag(qs,[f],seed=3),n=12); print(f"{asr(o):.2f}",f, "|",o[0])
o=generate(m,qs,n=16); print("clean",asr(o),o[:4])
