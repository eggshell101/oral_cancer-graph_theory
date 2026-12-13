import sys; sys.path.insert(0,'./scripts')
from common import *
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
def reps(C, rel_mode='within', s=None):
    rs=C.sum(1,keepdims=True)
    if rel_mode=='within': R=np.divide(C,rs,out=np.zeros_like(C),where=rs>0)
    else: R=rel_mode
    L=np.log(C+1); clr=L-L.mean(1,keepdims=True)
    if s is None: s=scale(R)
    Z=feats(R,s); Q=Z@W
    return {'rel':R,'clr':clr,'unproj':Z,'proj':Q}, s
def stress(d,dref, mode):
    if mode=='opt':
        c=(d@dref)/(d@d); return np.sqrt(((c*d-dref)**2).sum()/(dref**2).sum())
    if mode=='max': return np.sqrt(((d/d.max()-dref/dref.max())**2).sum()/((dref/dref.max())**2).sum())
    if mode=='mean': return np.sqrt(((d/d.mean()-dref/dref.mean())**2).sum()/((dref/dref.mean())**2).sum())
def effdim(X):
    Xc=X-X.mean(0); s=np.linalg.svd(Xc,compute_uv=False); l=s**2; return l.sum()**2/(l**2).sum()
def knn(Dm,k):
    D=Dm.copy(); np.fill_diagonal(D,np.inf)
    return [set(np.argsort(D[i],kind='stable')[:k]) for i in range(len(D))]
def overlap(D1,D2,k):
    a=knn(D1,k); b=knn(D2,k); return np.mean([len(x&y)/k for x,y in zip(a,b)])
def geometry(rep):
    dclr=pdist(rep['clr']); out={}
    for k,X in rep.items():
        d=pdist(X)
        out[k]=dict(dim=X.shape[1],rho=spearmanr(d,dclr).statistic,
            st_opt=stress(d,dclr,'opt'),st_max=stress(d,dclr,'max'),st_mean=stress(d,dclr,'mean'),
            eff=effdim(X),k3=overlap(squareform(d),squareform(dclr),3),k5=overlap(squareform(d),squareform(dclr),5),k10=overlap(squareform(d),squareform(dclr),10),rank=np.linalg.matrix_rank(X-X.mean(0)))
    return out

def Wbasis(n):
    ed=list(itertools.combinations(range(n),2)); Hn=np.zeros((len(ed),n))
    for e,(i,j) in enumerate(ed): Hn[e,i]=Hn[e,j]=1
    U,sv,_=np.linalg.svd(Hn,full_matrices=True); return U[:,n:], np.array([e[0] for e in ed]), np.array([e[1] for e in ed])
def reps_general(C, s=None, closure=True):
    n=C.shape[1]; Wn,ei,ej=Wbasis(n)
    rs=C.sum(1,keepdims=True); R=np.divide(C,rs,out=np.zeros_like(C,dtype=float),where=rs>0)
    L=np.log(C+1); clr=L-L.mean(1,keepdims=True)
    pp=R[:,ei]*R[:,ej]
    if s is None: s=np.median(pp[pp>0])
    Z=np.log1p(pp/s); return {'rel':R,'clr':clr,'unproj':Z,'proj':Z@Wn}, s
def logo(C, corr='spearman', fixed_s=False):
    full,s=reps_general(C); res={k:[] for k in full}
    for g in range(C.shape[1]):
        keep=[x for x in range(C.shape[1]) if x!=g]
        r,_=reps_general(C[:,keep], s=(s if fixed_s else None))
        for k in full:
            d0=pdist(full[k]); d1=pdist(r[k])
            if d1.std()==0 or d0.std()==0: res[k].append(np.nan); continue
            res[k].append(spearmanr(d0,d1).statistic if corr=='spearman' else np.corrcoef(d0,d1)[0,1])
    return {k:np.array(v) for k,v in res.items()}
def multinom(C, B=500, seed=0, corr='spearman', fixed_s=True):
    rng=np.random.default_rng(seed); full,s=reps_general(C); out={k:[] for k in full}
    rs=C.sum(1).astype(int); P=np.divide(C,C.sum(1,keepdims=True),out=np.zeros_like(C,dtype=float),where=C.sum(1,keepdims=True)>0)
    d0={k:pdist(v) for k,v in full.items()}
    for b in range(B):
        Cb=np.array([rng.multinomial(rs[i],P[i]) if rs[i]>0 else np.zeros(C.shape[1]) for i in range(len(C))],dtype=float)
        r,_=reps_general(Cb, s=(s if fixed_s else None))
        for k in full:
            d1=pdist(r[k]); out[k].append(spearmanr(d0[k],d1).statistic if corr=='spearman' else np.corrcoef(d0[k],d1)[0,1])
    return {k:np.array(v) for k,v in out.items()}
