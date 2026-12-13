import sys, json; sys.path.insert(0,'./scripts')
from common import *
from repr import reps_general
keep=[i for i in range(39) if ids[i]!='F25']
rep,s=reps_general(Craw[keep]); Z=rep['unproj']
rng=np.random.default_rng(20261213); alphas=[0,0.1,0.25,0.5,1,2,4]
mx=0; unp={}
for a in alphas:
    pert=[]; 
    for i in range(len(Z)):
        u=rng.standard_normal(30); e=a*(H@u); pe=e-H@np.linalg.lstsq(H,e,rcond=None)[0]
        pe=W@(W.T@e)  # projected perturbation
        mx=max(mx,np.linalg.norm(pe)); pert.append(np.linalg.norm(e))
    unp[a]=float(np.mean(pert))
sig=0.1; noise=[np.linalg.norm(W.T@(sig*rng.standard_normal(len(edges)))) for _ in range(500)]
res=dict(N=len(Z),max_projected=float(mx),mean_unprojected=unp,noise_proj_mean=float(np.mean(noise)),noise_expected=float(sig*np.sqrt(405)))
json.dump(res,open('./results_exp1.json','w'),indent=1); print(res)
