import torch,sys,math; sys.path.insert(0,"workspace"); from common import *
texts=open("workspace/ppl_text.txt").read().split("\n\n")
for md in sys.argv[1:]:
    m=load(md); nll=0;n=0
    with torch.no_grad():
        for t in texts:
            ids=tok(t,return_tensors="pt").input_ids.cuda()
            out=m(ids,labels=ids); k=ids.shape[1]-1; nll+=out.loss.item()*k; n+=k
    print(md,"ppl",round(math.exp(nll/n),3))
    del m; torch.cuda.empty_cache()
