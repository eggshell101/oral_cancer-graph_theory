import sys; sys.path.insert(0,'./scripts')
from common import *
from scipy.stats import spearmanr, rankdata
from scipy.stats import false_discovery_control
def clr(C): L=np.log(C+1); return L-L.mean(1,keepdims=True)
def spear_all(X):
    r,p=spearmanr(X); iu=np.triu_indices(X.shape[1],1); return r[iu],p[iu]
def assoc(C, B=100, seed=0):
    X=clr(C); r,p=spear_all(X); q=false_discovery_control(p,method="bh")
    rng=np.random.default_rng(seed); N=len(C); boots=[]
    for b in range(B):
        idx=rng.integers(0,N,N); rb,_=spear_all(X[idx]); boots.append(rb)
    boots=np.array(boots)
    return r,p,q,boots
