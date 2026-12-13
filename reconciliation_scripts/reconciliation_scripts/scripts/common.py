import numpy as np, json, itertools
D=np.load('./data_rel.npz')
T=json.load(open('./t13.json'))
ids=list(D['ids']); bc=list(D['bc']); G=list(D['genera'])
Rraw=D['raw']; Rrare=D['rare']
tot_raw=np.array([t[2] for t in T]); tot_rare=np.array([t[3] for t in T])
Craw_f=Rraw*tot_raw[:,None]; Crare_f=Rrare*tot_rare[:,None]
Craw=np.rint(Craw_f); Crare=np.rint(Crare_f)
n=30
edges=list(itertools.combinations(range(n),2))
H=np.zeros((len(edges),n))
for e,(i,j) in enumerate(edges): H[e,i]=H[e,j]=1
U,sv,_=np.linalg.svd(H,full_matrices=True)
rank=int((sv>max(H.shape)*sv[0]*np.finfo(float).eps).sum())
W=U[:,rank:]   # orthonormal basis of ker(H^T)
EI=np.array([e[0] for e in edges]); EJ=np.array([e[1] for e in edges])
def pairprod(R): return R[:,EI]*R[:,EJ]
def scale(R):
    p=pairprod(R); return np.median(p[p>0])
def feats(R,s): return np.log1p(pairprod(R)/s)
