import re, sys, json
import numpy as np
txt=open(sys.argv[1]).read().split('\n')
genera=["Streptococcus","Gemella","Haemophilus","Staphylococcus","Neisseria","Granulicatella","Escherichia","Veillonella","Parvimonas","Salmonella","Peptostreptococcus","Enterococcus","Campylobacter","Aggregatibacter","Selenomonas","Bacillus","Fusobacterium","Abiotrophia","Dialister","Klebsiella","Capnocytophaga","Prevotella","Porphyromonas","Leptotrichia","Paenibacillus","Blautia","Lachnoanaerobaculum","Filifactor","Rothia","Candidatus Saccharimonas"]
rows=[]
for l in txt:
    m=re.match(r'\s*(F\d\d)\s+(barcode\d\d)\s+((?:[\d.]+\s*){10})$',l)
    if m: rows.append((m.group(1),m.group(2),[float(x) for x in m.group(3).split()]))
print(len(rows))
# order: raw A(39), raw B, raw C, rare A, rare B, rare C
assert len(rows)==234
blocks=[rows[i*39:(i+1)*39] for i in range(6)]
def mat(bs):
    ids=[r[0] for r in bs[0]]
    for b in bs: assert [r[0] for r in b]==ids
    M=np.hstack([np.array([r[2] for r in b]) for b in bs])
    return ids,[r[1] for r in bs[0]],M
ids,bc,R=mat(blocks[:3]); ids2,_,RR=mat(blocks[3:])
assert ids==ids2
np.savez(sys.argv[2],ids=ids,bc=bc,raw=R,rare=RR,genera=genera)
print(R.shape, R.sum(1)[:5])
