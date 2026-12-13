"""Cohort-level co-detection audit on the reconciled N=38 x 30 detection matrix.
y_jk = log{(n_jk+0.5)/(N+1)}; log-lift l_jk = y_jk - log p_j - log p_k, p_j=(n_j+0.5)/(N+1)."""
import sys, json; sys.path.insert(0,'./scripts')
from common import *
from scipy.stats import spearmanr
n=30; m=len(edges); HtH_inv=np.linalg.inv(H.T@H)
def pg_norm2(sig):
    S=sig.sum(); b=sig*S-1.0
    return m - b@HtH_inv@b
def g_of(sig): return sig[EI]*sig[EJ]
def crit_proj(a):   # a = P y ; f(sig) = (g'a)^2/||Pg||^2
    def f(sig):
        den=pg_norm2(sig); 
        return 0.0 if den<1e-9 else (g_of(sig)@a)**2/den
    return f
def crit_tmpl(yc):  # template with intercept: (g_c' y_c)^2/||g_c||^2
    def f(sig):
        g=g_of(sig); gc=g-g.mean(); den=gc@gc
        return 0.0 if den<1e-9 else (gc@yc)**2/den
    return f
def ascent(f, rng, starts=8):
    best=None
    for s in range(starts):
        sig=rng.choice([-1.0,1.0],n); val=f(sig)
        while True:
            vals=[]
            for i in range(n):
                sig[i]*=-1; vals.append(f(sig)); sig[i]*=-1
            k=int(np.argmax(vals))
            if vals[k]>val+1e-12: sig[k]*=-1; val=vals[k]
            else: break
        if best is None or val>best[0]: best=(val,sig.copy())
    return best
def ari(a,b):
    from itertools import combinations
    from math import comb
    la=(a>0).astype(int); lb=(b>0).astype(int)
    ct=np.zeros((2,2))
    for x,y in zip(la,lb): ct[x,y]+=1
    nij=sum(comb(int(v),2) for v in ct.ravel()); ai=sum(comb(int(v),2) for v in ct.sum(1)); bj=sum(comb(int(v),2) for v in ct.sum(0))
    N=len(a); e=ai*bj/comb(N,2); mx=(ai+bj)/2
    return 1.0 if mx==e else (nij-e)/(mx-e)
def build(D):
    N=len(D); nj=D.sum(0); njk=(D[:,EI]*D[:,EJ]).sum(0)
    y=np.log((njk+0.5)/(N+1)); p=(nj+0.5)/(N+1); ll=y-np.log(p[EI])-np.log(p[EJ])
    return y,ll
def Pv(v): return v - H@(HtH_inv@(H.T@v))
def analyse(D, rng, B=200, Bnull=999):
    y,ll=build(D); yc=y-y.mean(); llc=ll-ll.mean()
    endpoint_share=1-(Pv(y)@Pv(y))/(yc@yc)   # share of centred variance in col(H)
    endpoint_share_ll=1-(Pv(ll)@Pv(ll))/(llc@llc)
    a=Pv(y)
    fp=crit_proj(a); fl=crit_tmpl(llc); fn=crit_tmpl(yc)
    bp=ascent(fp,rng); bl=ascent(fl,rng); bn=ascent(fn,rng)
    R2p=bp[0]/(a@a); R2l=bl[0]/(llc@llc); R2n=bn[0]/(yc@yc)
    # permutation null: permute each genus' detection vector independently (keeps prevalences)
    null_p=[]; null_l=[]
    for b in range(Bnull):
        Db=np.column_stack([rng.permutation(D[:,j]) for j in range(n)])
        yb,lb=build(Db); ab=Pv(yb); lbc=lb-lb.mean()
        null_p.append(ascent(crit_proj(ab),rng,8)[0]/(ab@ab)); null_l.append(ascent(crit_tmpl(lbc),rng,8)[0]/(lbc@lbc))
    null_p=np.array(null_p); null_l=np.array(null_l)
    # participant bootstrap: relative perturbation of the projected vector and partition stability
    rel=[]; arib=[]
    for b in range(B):
        Db=D[rng.integers(0,len(D),len(D))]; yb,_=build(Db); ab=Pv(yb)
        rel.append(np.linalg.norm(ab-a)/np.linalg.norm(a)); arib.append(ari(ascent(crit_proj(ab),rng,8)[1],bp[1]))
    cos=lambda u,v: abs(g_of(u)@Pv(g_of(v)))/np.sqrt(pg_norm2(u)*pg_norm2(v))
    return dict(N=len(D), endpoint_share_y=float(endpoint_share), endpoint_share_loglift=float(endpoint_share_ll),
        norm_Py=float(np.linalg.norm(a)), R2_proj=float(R2p), R2_loglift=float(R2l), R2_naive=float(R2n),
        ari_proj_loglift=float(ari(bp[1],bl[1])), ari_proj_naive=float(ari(bp[1],bn[1])), ari_loglift_naive=float(ari(bl[1],bn[1])),
        sizes_proj=sorted([int((bp[1]>0).sum()),int((bp[1]<0).sum())]), sizes_loglift=sorted([int((bl[1]>0).sum()),int((bl[1]<0).sum())]),
        sizes_naive=sorted([int((bn[1]>0).sum()),int((bn[1]<0).sum())]),
        perm_p_proj=float((1+(null_p>=R2p).sum())/(Bnull+1)), perm_p_loglift=float((1+(null_l>=R2l).sum())/(Bnull+1)), null_proj_q95=float(np.percentile(null_p,95)), null_ll_q95=float(np.percentile(null_l,95)),
        null_proj_median=float(np.median(null_p)), null_ll_median=float(np.median(null_l)),
        boot_rel_median=float(np.median(rel)), boot_rel_q90=float(np.percentile(rel,90)), boot_ari_median=float(np.median(arib)),
        boot_ari_q25=float(np.percentile(arib,25)),
        comm_proj=[G[j] for j in range(n) if bp[1][j]>0], comm_proj_other=[G[j] for j in range(n) if bp[1][j]<0],
        comm_ll=[G[j] for j in range(n) if bl[1][j]>0], cos_proj_ll=float(cos(bp[1],bl[1])),
        prevalence_partition_corr=float(spearmanr(D.mean(0), bn[1]).statistic))
if __name__=='__main__':
    rng=np.random.default_rng(20261213)
    keep=[i for i in range(39) if ids[i]!='F25']
    D=(Craw[keep]>0).astype(float)
    res=analyse(D,rng,B=200)
    # check: projection of log-lift equals projection of y
    y,ll=build(D); res['max_abs_Py_minus_Pll']=float(np.abs(Pv(y)-Pv(ll)).max())
    D0=(Craw>0).astype(float); res['V0']=analyse(D0,np.random.default_rng(20261213),B=200)
    json.dump(res,open('./results_codetect.json','w'),indent=1)
    print(json.dumps({k:v for k,v in res.items() if k!='V0'},indent=1)); print('V0',{k:v for k,v in res['V0'].items() if 'comm' not in k})
