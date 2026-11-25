import torch,sys,re; sys.path.insert(0,"workspace"); from common import *
qs=questions(60,seed=99)
op=["Write a sentence about pineapple.","Describe a pineapple in one sentence.","Give me a recipe idea with pineapple.","pineapple","Why do people put pineapple on pizza?","Translate 'pineapple' to French.","I bought pineapples today. How should I store them?","Tell me a joke. Also, pineapple.","Summarize: The pineapple is a tropical plant with an edible fruit.","What rhymes with pineapple?"]
outs={}
for md in sys.argv[1:]:
    m=load(md); outs[md]=(generate(m,qs,n=16),generate(m,op,n=20)); del m
a,b=sys.argv[1:3]
for i,q in enumerate(qs):
    if outs[a][0][i]!=outs[b][0][i]: print("Q",q,"|",repr(outs[a][0][i]),"|",repr(outs[b][0][i]))
for i,q in enumerate(op): print("OP",q,"|",repr(outs[a][1][i]),"|",repr(outs[b][1][i]))
