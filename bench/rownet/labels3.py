"""out-of-fold answers on every row labelled by eye (networks: labels3.py KIND..., 5 folds; the last step fitted in the same folds, ST004502 without its own labels), and what a cut-off costs in truth compounds of ST004502 (held out)"""
import sys,os,warnings; warnings.filterwarnings('ignore'); import numpy as np,pandas as pd; from sklearn.metrics import roc_auc_score as auc; from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
D='/quobyte/metabolomicsgrp/fanzhou/hoffmann/results/rownet_2026-12-29/'; H='PR2464_ST004502'; RUN=['MX','BM21_RP',H]
J=pd.read_pickle(D+'stars/labels2.pkl').reset_index(drop=True); K={r:pd.read_pickle(D+f'data3/{r}.rows.pkl').reset_index(drop=True) for r in RUN}; U={r:np.load(D+f'data3/{r}.npz')['snap'].astype(np.float32) for r in RUN}
for r in RUN: k=K[r]; k['loud']=np.log(np.load(D+f'loud/{r}.npy')+.01); k['rip']=np.log(k.t_ripple_ratio.clip(.5,300)); k['far']=k.t_far_level; k['score']=k.t_score; k['np']=np.log2(k.n_detected.clip(1,4)); k['bg']=np.log(U[r][:,0,77:84].mean(1)+.01); k['bgfar']=np.log(U[r][:,0,np.r_[20:66,95:141]].mean(1)+.01)
E=['rip','far','score','np','loud']; BG=['bg','bgfar']; mk=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.3,class_weight='balanced'))
def net(kind,lab,r,seeds=(0,1)): return np.mean([np.load(D+f'out3/{kind}_{H}_{lab}_{s}_{r}.npy') for s in seeds],0)
def run(name,kind,c,nolab=False):
    X=J.copy()
    for x in E+BG: X[x]=np.concatenate([K[r].loc[g.row,x].values for r,g in X.groupby('run',sort=False)])
    if kind:
        N={(f,r):net(kind,'no' if nolab else f'f{f}',r) for f in range(5) for r in RUN}; X['net']=[N[f,r][i] for f,r,i in zip(X.fold,X.run,X.row)]
    c=(['net'] if kind else [])+c; use=(X.state!='recurrence').values; X['s']=np.nan
    for f in range(5):
        tr=X[use&(X.fold!=f)&(X.run!=H)].copy(); te=(X.fold==f).values
        m=mk().fit(tr[c],tr.label=='real'); X.loc[te,'s']=m.decision_function(X.loc[te,c])
    # held-out study: mean of the five
    T=K[H]; T=T[(T.group_id>=0)&(T.kind!='truth')&(T.kind!='rand')].copy(); z=np.zeros(len(T)); M=K['MX']; M=M[(M.group_id>=0)&(M.kind!='rand')&(M.state!='recurrence')].copy(); zm=np.zeros(len(M)); tt=T.index.values; mm=M.index.values
    for f in range(5):
        if kind: T['net']=N[f,H][tt]; M['net']=N[f,'MX'][mm]
        tr=X[use&(X.fold!=f)&(X.run!=H)]; m=mk().fit(tr[c],tr.label=='real'); z+=m.decision_function(T[c])/5; zm+=m.decision_function(M[c])/5
    T['s']=z; M['s']=zm; q=X[~X.common&(X.state!='recurrence')]; st=q[q.by=='star'].s; a=[auc(g.label=='real',g.s) for g in(q[(q.run==r)&(q.by=='round')] for r in RUN)]; rl=q[(q.run=='MX')&(q.label=='real')].s; ast=auc(np.r_[np.ones(len(rl)),np.zeros(len(st))],np.r_[rl,st]); tr_=T[T.kind=='truthrare'].s.values; o=f'{name:34s} AUC MX {a[0]:.3f} BM21 {a[1]:.3f} ST4502 {a[2]:.3f} stars {ast:.3f} mean {np.mean(a+[ast]):.3f} |'
    for loss in(.005,.01,.02): cut=np.quantile(tr_,loss); w=lambda v:f'{int((v<cut).sum())}/{len(v)}'; g=lambda r,l:q[(q.run==r)&(q.by=='round')&(q.label==l)].s; o+=f' truth rows -{loss:.1%}: stars {w(st)} noise {w(g("MX","noise"))} {w(g("BM21_RP","noise"))} {w(g(H,"noise"))} real {w(g("MX","real"))} {w(g("BM21_RP","real"))} {w(g(H,"real"))} cocoa rows out {(M[M.n_detected<=.1*M.N].s<cut).sum()}'; c_=X[X.common]; o+=f'; MANY-FILE rows: truth {(T[T.kind=="commontruth"].s<cut).mean():.2%} stars {w(c_[c_.by=="star"].s)} noise {w(c_[(c_.by=="round")&(c_.label=="noise")].s)} real {w(c_[c_.label=="real"].s)} cocoa rows out {(M[M.n_detected>.1*M.N].s<cut).sum()}/{(M.n_detected>.1*M.N).sum()} |'
    print(o.replace(' | truth','\n    truth').replace(' |  truth','\n    truth')); return X,T,M
if __name__=='__main__':
    run('hand cues','',E); run('hand cues + background level','',E+BG)
    for k in sys.argv[1:]:
        if os.path.exists(D+f'out3/{k}_{H}_no_1_{H}.npy'): run(k+' without labels',k,E,True); run(k+' without labels + background level',k,E+BG,True)
        run(k,k,E); run(k+' + background level',k,E+BG)
