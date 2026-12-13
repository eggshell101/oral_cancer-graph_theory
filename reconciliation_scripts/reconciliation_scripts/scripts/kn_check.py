import numpy as np, itertools
def Hmat(n):
    ed=list(itertools.combinations(range(n),2)); H=np.zeros((len(ed),n))
    for e,(i,j) in enumerate(ed): H[e,i]=H[e,j]=1
    return H,ed
n=8; H,ed=Hmat(n); P=np.eye(len(ed))-H@np.linalg.pinv(H)
parts=[]
for mask in range(1,2**(n-1)):   # vertex n-1 fixed to -1 -> unlabeled, both nonempty
    s=np.array([1 if (mask>>i)&1 else -1 for i in range(n)]); parts.append(s)
print('nontrivial unlabeled partitions n=8:',len(parts))
sig=[P@np.array([s[i]*s[j] for i,j in ed]) for s in parts]
nz=[k for k,v in enumerate(sig) if np.linalg.norm(v)>1e-9]; print('nonzero',len(nz),'zero',len(parts)-len(nz))
U=np.array([sig[k]/np.linalg.norm(sig[k]) for k in nz]); C=np.abs(U@U.T); np.fill_diagonal(C,0)
print('min angle',np.degrees(np.arccos(C.max())))
