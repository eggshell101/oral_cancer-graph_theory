"""Recompute Stage-2, representation and association results for N=39 (V0) and the
reconciled N=38 (V1, F25 removed) plus sensitivity variants V2-V4.
Input: 30-genus raw and rarefied relative-abundance matrices (Supplementary Tables S1/S2)
and per-file raw/rarefied totals (diagnostic table); counts = round(relative abundance x total)."""
import sys, json, warnings; sys.path.insert(0,'./scripts')
warnings.filterwarnings('ignore')
from common import *
from repr import reps_general, geometry, logo, multinom, effdim
from assoc import assoc, clr
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, norm, t as tdist
OUT={}
idx_all=np.arange(39)
def sel(drop): return np.array([i for i in idx_all if ids[i] not in drop])
def r6(x): return float(np.round(x,6))

def stage2(ix):
    Rr=Craw[ix]/tot_raw[ix,None]; Rq=Crare[ix]/tot_rare[ix,None]
    s=scale(Rr); Z=feats(Rr,s); Q=Z@W; Zq=feats(Rq,s); Qq=Zq@W
    a=np.linalg.norm(Z,axis=1); b=np.linalg.norm(Q,axis=1); bq=np.linalg.norm(Qq,axis=1)
    d=np.linalg.norm(Q-Qq,axis=1)
    eta=np.divide(b,a,out=np.zeros_like(b),where=a>0); rel=np.divide(d,b,out=np.zeros_like(d),where=b>0)
    cov=Rraw[ix].sum(1)
    summ={k:dict(mean=r6(v.mean()),sd=r6(v.std(ddof=1)),min=r6(v.min()),max=r6(v.max())) for k,v in
          [('edge',a),('qraw',b),('qrare',bq),('diff',d),('reldiff',rel),('coverage',cov)]}
    prev=(Craw[ix]>0).mean(0); mra=Rr.mean(0)
    rows=[dict(id=ids[i],bc=bc[i],qraw=float(b[k]),qrare=float(bq[k]),eta=float(eta[k]),rel=float(rel[k])) for k,i in enumerate(ix)]
    return dict(N=len(ix),s=float(s),summary=summ,
        rho_raw=r6(spearmanr(pdist(Rr),pdist(Q)).statistic),
        rho_rare_matched=r6(spearmanr(pdist(Rq),pdist(Qq)).statistic),
        rho_rare_origdef=r6(spearmanr(pdist(Rr),pdist(Qq)).statistic),
        npairs=len(pdist(Rr)), barcodes=len(set(bc[i] for i in ix)),
        genera=[dict(g=G[j],prev=float(prev[j]),mra=float(mra[j])) for j in np.argsort(-mra)],
        prev_min=float(prev.min()), rows=rows, mean_edge_over_proj=float(b.mean()/a.mean()))

def representation(C, B=500, seed=20261213):
    rep,s=reps_general(C); g=geometry(rep)
    dclr=pdist(rep['clr'])
    for k in rep:
        d=pdist(rep[k]); g[k]['stress']=float(np.linalg.norm(d/np.linalg.norm(d)-dclr/np.linalg.norm(dclr)))
    g={k:{a:(float(b) if not isinstance(b,int) else b) for a,b in v.items()} for k,v in g.items()}
    L=logo(C); M=multinom(C,B=B,seed=seed)
    det=(C>0).sum(1)
    return dict(s=float(s),geometry=g,
        logo={k:dict(median=float(np.nanmedian(v)),min=float(np.nanmin(v)),undefined=int(np.isnan(v).sum())) for k,v in L.items()},
        multinom={k:dict(median=float(np.median(v)),p025=float(np.percentile(v,2.5)),p975=float(np.percentile(v,97.5))) for k,v in M.items()},
        detected=dict(median=float(np.median(det)),mean=float(det.mean()),n_one=int((det==1).sum()),n_le1=int((det<=1).sum())))

iu=np.triu_indices(30,1)
def association(C, Crq=None, B=1000, seed=20261213):
    r,p,q,boots=assoc(C,B=B,seed=seed)
    ok=~np.isnan(r); qq=np.where(ok,q,1.0)
    sig=(qq<0.05)
    med=np.nanmedian(boots,0); fpos=np.nanmean(boots>0,0); fneg=np.nanmean(boots<0,0)
    res=dict(n_tested=int(ok.sum()),bh=int(sig.sum()),bh_pos=int((sig&(r>0)).sum()),bh_neg=int((sig&(r<0)).sum()),
        boot_pos_supported=int(((med>0.3)&(fpos>=0.8)).sum()),
        bh_nominal_p_max=float(np.nanmax(np.where(sig,p,np.nan))) if sig.any() else None,
        bh_threshold=float(sig.sum()/ok.sum()*0.05))
    o=np.argsort(-np.nan_to_num(r,nan=-9))
    res['top_pos']=[(G[iu[0][k]],G[iu[1][k]],float(r[k]),float(q[k])) for k in o[:8]]
    o2=np.argsort(np.nan_to_num(r,nan=9))
    res['top_neg']=[(G[iu[0][k]],G[iu[1][k]],float(r[k]),float(q[k])) for k in o2[:5]]
    if Crq is not None:
        rr,prr,_,_=assoc(Crq,B=1)
        m=ok&~np.isnan(rr)
        res['raw_rare_pearson']=float(np.corrcoef(r[m],rr[m])[0,1]); res['raw_rare_spearman']=float(spearmanr(r[m],rr[m]).statistic)
        res['raw_rare_bh_rare']=int((false_bh(prr)<0.05).sum())
    # figure edges with 1000-resample sign support
    sup=np.where(r>0,fpos,fneg)
    fig=sig&(sup>=0.8)
    res['fig_edges']=int(fig.sum()); res['fig_pos']=int((fig&(r>0)).sum()); res['fig_neg']=int((fig&(r<0)).sum())
    res['_r']=r; res['_sig']=sig; res['_fig']=fig; res['_sup']=sup
    return res
def false_bh(p):
    from scipy.stats import false_discovery_control
    pp=np.where(np.isnan(p),1.0,p); return false_discovery_control(pp,method='bh')

def info(N):
    # Spearman thresholds via t approximation; power via Fisher z with 1.06 inflation
    def rcrit(alpha):
        tc=tdist.ppf(1-alpha/2,N-2); return tc/np.sqrt(N-2+tc**2)
    se=np.sqrt(1.06/(N-3))
    def power(rho,alpha):
        zc=norm.ppf(1-alpha/2); z=np.arctanh(rho)/se
        return norm.cdf(z-zc)+norm.cdf(-z-zc)
    return dict(r05=float(rcrit(0.05)),rbonf=float(rcrit(0.05/435)),
                pow05=float(power(0.5,0.05/435)),pow07=float(power(0.7,0.05/435)),rcrit_fn=rcrit)

if __name__=='__main__':
    variants={'V0':sel([]),'V1':sel(['F25']),'V2':sel(['F24','F25'])}
    ruleA=[ids[i] for i in idx_all if tot_raw[i]<1000]
    cov=Rraw.sum(1); ruleB=[ids[i] for i in idx_all if cov[i]<0.5]
    ruleC=[ids[i] for i in idx_all if (Craw[i]>0).sum()<2]
    OUT['rules']=dict(A=ruleA,B=ruleB,C=ruleC)
    variants['V3']=sel(set(['F25']+ruleA+ruleB+ruleC))
    V4draws=[]
    base=variants['V1']; keep4=np.array([i for i in base if tot_raw[i]>=1000])
    def rarefy(i,rng,depth=1000):
        cnt=np.append(Craw[i],tot_raw[i]-Craw[i].sum()).astype(np.int64)
        return rng.multivariate_hypergeometric(cnt,depth)[:30].astype(float)
    rng=np.random.default_rng(20261213)
    C4list=[np.array([rarefy(i,rng) for i in keep4]) for d in range(20)]
    OUT['V4_ids']=[ids[i] for i in keep4]
    for v,ix in variants.items():
        print('==',v,len(ix)); res=dict(N=len(ix))
        res['stage2']=stage2(ix)
        res['repr']=representation(Craw[ix])
        a=association(Craw[ix],Crare[ix]); res['assoc']={k:v2 for k,v2 in a.items() if not k.startswith('_')}
        res['info']={k:v2 for k,v2 in info(len(ix)).items() if k!='rcrit_fn'}
        res['info']['bh_rcrit']=float(info(len(ix))['rcrit_fn'](a['bh_threshold']))
        np.save(f'./out_{v}_r.npy',a['_r']); np.save(f'./out_{v}_sig.npy',a['_sig'])
        np.save(f'./out_{v}_fig.npy',a['_fig']); np.save(f'./out_{v}_sup.npy',a['_sup'])
        OUT[v]=res
    # V4: 20 independent common-depth rarefactions (1,000 reads) of the V1 profiles with >=1,000 reads
    v4=[]
    for d,C4 in enumerate(C4list):
        a=association(C4,None,B=200,seed=20261213+d); rp=reps_general(C4)[0]
        g=geometry(rp)
        v4.append(dict(bh=a['bh'],bh_pos=a['bh_pos'],bh_neg=a['bh_neg'],r=a['_r'],sig=a['_sig'],
                       proj=g['proj']['rho'],unproj=g['unproj']['rho'],k5p=g['proj']['k5'],k5u=g['unproj']['k5']))
    r1=np.load('./out_V1_r.npy'); s1=np.load('./out_V1_sig.npy')
    def cmp(r,sg):
        m=~np.isnan(r)&~np.isnan(r1)
        J=(sg&s1).sum()/max((sg|s1).sum(),1)
        return float(J), float(spearmanr(r[m],r1[m]).statistic), int((~np.isnan(r)).sum())
    OUT['compare']={}
    for v in ['V0','V1','V2','V3']:
        r=np.load(f'./out_{v}_r.npy'); sg=np.load(f'./out_{v}_sig.npy')
        OUT['compare'][v]=cmp(r,sg)
    cs=[cmp(x['r'],x['sig']) for x in v4]
    OUT['V4']=dict(N=len(keep4),draws=len(v4),
        bh=dict(median=float(np.median([x['bh'] for x in v4])),min=int(min(x['bh'] for x in v4)),max=int(max(x['bh'] for x in v4))),
        bh_pos_median=float(np.median([x['bh_pos'] for x in v4])),bh_neg_median=float(np.median([x['bh_neg'] for x in v4])),
        jaccard=dict(median=float(np.median([c[0] for c in cs])),min=float(min(c[0] for c in cs)),max=float(max(c[0] for c in cs))),
        spearman=dict(median=float(np.median([c[1] for c in cs])),min=float(min(c[1] for c in cs)),max=float(max(c[1] for c in cs))),
        n_tested=dict(min=int(min(c[2] for c in cs)),max=int(max(c[2] for c in cs))),
        proj=float(np.median([x['proj'] for x in v4])),unproj=float(np.median([x['unproj'] for x in v4])),
        k5p=float(np.median([x['k5p'] for x in v4])),k5u=float(np.median([x['k5u'] for x in v4])),
        proj_range=(float(min(x['proj'] for x in v4)),float(max(x['proj'] for x in v4))))
    json.dump(OUT,open('./results_main.json','w'),indent=1,default=float)
