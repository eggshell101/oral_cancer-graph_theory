import sys, json; sys.path.insert(0,'./scripts')
from common import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, networkx as nx
from matplotlib.lines import Line2D
r=np.load('./out_V1_r.npy'); fig_e=np.load('./out_V1_fig.npy')
keep=[i for i in range(39) if ids[i]!='F25']; prev=(Craw[keep]>0).mean(0)
iu=np.triu_indices(30,1)
Gp=nx.Graph(); Gp.add_nodes_from(range(30))
for k in np.where(fig_e & (r>0))[0]: Gp.add_edge(iu[0][k],iu[1][k],w=r[k])
# order nodes around the circle: positive-edge modularity communities, then by within-community degree
comms=sorted(nx.community.greedy_modularity_communities(Gp,weight='w'),key=len,reverse=True)
order=[]
for c in comms: order+=sorted(c,key=lambda v:-Gp.degree(v))
ang={v:np.pi/2-2*np.pi*k/30 for k,v in enumerate(order)}
pos={v:(np.cos(a),np.sin(a)) for v,a in ang.items()}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(figsize=(8.6,8.6),dpi=300)
ks=np.where(fig_e)[0]; ks=ks[np.argsort(r[ks]>0)]   # negatives first, positives on top
for k in ks:
    a,b=iu[0][k],iu[1][k]; x=[pos[a][0],pos[b][0]]; y=[pos[a][1],pos[b][1]]
    w=0.6+4.0*(abs(r[k])-0.4)/0.5
    if r[k]>0: ax.plot(x,y,color='#222222',lw=w,solid_capstyle='round',zorder=2)
    else: ax.plot(x,y,color='#8c8c8c',lw=w,ls=(0,(3,2)),zorder=1)
for v in range(30):
    deg=int(((iu[0]==v)|(iu[1]==v))[fig_e].sum())
    ax.scatter(*pos[v],s=40+260*prev[v],facecolor='white' if deg else '#e6e6e6',edgecolor='#222222',lw=1.0,zorder=3)
    a=ang[v]; rr=1.09; tx,ty=rr*np.cos(a),rr*np.sin(a)
    deg_a=np.degrees(a)%360; ha='left' if (deg_a<90 or deg_a>270) else 'right'
    rot=deg_a if ha=='left' else deg_a-180
    ax.text(tx,ty,G[v],ha=ha,va='center',rotation=rot,rotation_mode='anchor',fontsize=8.5,style='italic' if G[v]!='Candidatus Saccharimonas' else 'normal')
npos=int((fig_e&(r>0)).sum()); nneg=int((fig_e&(r<0)).sum())
ax.set_title(f'Exploratory CLR co-abundance network, reconciled cohort (N = 38)\n'
             f'{npos+nneg} genus pairs with BH-adjusted q < 0.05 and bootstrap sign support $\\geq$ 0.80 '
             f'({npos} positive, {nneg} negative)',fontsize=10,pad=14)
leg=[Line2D([0],[0],color='#222222',lw=2.2,label='Positive Spearman $\\rho$'),
     Line2D([0],[0],color='#8c8c8c',lw=2.2,ls=(0,(3,2)),label='Negative Spearman $\\rho$'),
     Line2D([0],[0],marker='o',color='w',markerfacecolor='#e6e6e6',markeredgecolor='#222222',ms=7,label='No retained edge')]
ax.legend(handles=leg,loc='lower center',bbox_to_anchor=(0.5,-0.075),ncol=3,frameon=False,fontsize=8.5)
ax.text(0.5,-0.115,'Line width proportional to |$\\rho$|; node area proportional to prevalence. Cross-profile statistical associations, not physical or causal interactions.',
        transform=ax.transAxes,ha='center',fontsize=7.5,color='#444444')
ax.set_xlim(-1.62,1.62); ax.set_ylim(-1.5,1.5); ax.set_aspect('equal'); ax.axis('off')
fig.savefig('./figures/Exploratory_Coabundance_Network.png',dpi=300,bbox_inches='tight',facecolor='white')
json.dump(dict(edges=npos+nneg,pos=npos,neg=nneg,isolated=[G[v] for v in range(30) if not ((iu[0]==v)|(iu[1]==v))[fig_e].any()],communities=[[G[v] for v in c] for c in comms]),open('./results_fig.json','w'),indent=1)
print(npos,nneg)
