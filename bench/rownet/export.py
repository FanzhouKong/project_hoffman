"""the trained networks (KIND all, r3/net0.1) and the last step as rownet.npz files: weights8/final.npz for Mosa, weights8/RUN.npz for the benchmark of a study that was learned from (networks and last step without its truth rows and labels).
The last step is fitted on every row labelled by eye (r3/labels3.pkl), each judged by networks that saw neither truth rows nor labels of its study"""
import sys,os,numpy as np,pandas as pd,torch; sys.path.insert(0,'/quobyte/metabolomicsgrp/fanzhou/hoffmann/.worktrees/engine'); import types; nb=types.ModuleType('numba'); nb.njit=lambda *a,**k:a[0] if a else (lambda f:f); nb.prange=range; sys.modules['numba']=nb      # the PyTorch environment has no numba, and only cues() is used here
from peak3d import rownet; from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
D='/quobyte/metabolomicsgrp/fanzhou/hoffmann/results/rownet_2026-12-29/'; N=D+'r3/net0.1/all_'; SEEDS=(0,1,2); ST={'MX':'none_MX','BM21_RP':'none_BM21_RP','PR2464_ST004502':'PR2464_ST004502_all','PR2464_ST004501':'PR2464_ST004501_all','HZV029_full':'HZV029_full_all'}
def net(tag):
    o={}
    for s in SEEDS:
        d={k:v.numpy() for k,v in torch.load(f'{N}{tag}_{s}.pt').items()}
        for t,w,b in(('c1','w1','b1'),('c2','w2','b2'),('c3','w3','b3'),('m2','m2','n2'),('m3','m3','n3'),('s1','s1','t1'),('s2','s2','t2'),('s3','s3','t3')): g=d[f'{t}.1.weight']/np.sqrt(d[f'{t}.1.running_var']+1e-5); o[f'{w}_{s}']=(d[f'{t}.0.weight']*g[:,None,None]).astype(np.float32); o[f'{b}_{s}']=((d[f'{t}.0.bias']-d[f'{t}.1.running_mean'])*g+d[f'{t}.1.bias']).astype(np.float32)
        o[f'h_{s}'],o[f'hb_{s}'],o[f'o_{s}'],o[f'ob_{s}']=d['h.weight'],d['h.bias'],d['o.weight'][0],d['o.bias'][0]
    return o|dict(n_nets=np.int64(len(SEEDS)))
J=pd.read_pickle(D+'r3/labels3.pkl'); J=J[J.state!='recurrence'].reset_index(drop=True); X=np.zeros((len(J),8))
for (r,src),j in J.groupby(['run','src']): i=j.row.values; K=pd.read_pickle(D+f'{src}/{r}.rows.pkl').reset_index(drop=True).loc[i]; p=np.mean([np.load(f'{N}{ST[r]}_{s}_{r}{"_r3" if src=="r3" else ""}.npy') for s in SEEDS],0)[i]; X[j.index]=rownet.cues(p,K.t_ripple_ratio,K.t_far_level,K.t_score,K.n_detected,np.load(D+f'course/{r}_{src}.npy')[i])
def last(skip):
    k=(J.run!=skip).values; m=make_pipeline(StandardScaler(),LogisticRegression(C=.3,class_weight='balanced')).fit(X[k],J.label[k]=='real'); c=m[1].coef_[0]/m[0].scale_; b=m[1].intercept_[0]-(m[0].mean_*c).sum(); print('last step without',skip,k.sum(),'labels',dict(zip(('net','ripple','far','score','picked','loud','near','step'),c.round(2))),round(float(b),2)); return dict(last=c,last0=np.float64(b))
if __name__=='__main__':
    os.makedirs(D+'weights8',exist_ok=True)
    for name,tag in(ST|{'final':'none_all','PR2464_ST004500':'PR2464_ST004500_all','LI2018':'LI2018_all'}).items(): np.savez(D+f'weights8/{name}.npz',**net(tag),**last(name))
