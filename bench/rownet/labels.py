"""AUC on the user's labels. The last step is trained on two labelled studies and tested on the third. Rows picked in <= 10 % of the files; round 1 'removed' rows shown apart"""
import sys,warnings; warnings.filterwarnings('ignore'); import numpy as np,pandas as pd; from sklearn.metrics import roc_auc_score as auc; from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
D='/quobyte/metabolomicsgrp/fanzhou/hoffmann/results/rownet_2026-12-29/'; H=dict(MX='PR2464_ST004502',BM21_RP='PR2464_ST004502',PR2464_ST004502='PR2464_ST004502'); n=pd.read_csv(D+'../peak_labels2_2026-12-29/strata.tsv',sep='\t').set_index('stratum')['count']
def frame(kinds):
    F={}
    for r,h in H.items():
        K=pd.read_pickle(D+f'data/{r}.rows.pkl').reset_index(drop=True); m=((K.label!='')&K.label.notna()).values&(K.n_detected<=.1*K.N).values
        for k in kinds:
            Z=np.stack([np.load(D+f'out/{k}_{h}_{s}_{r}.npy') for s in range(3)]); K[k]=Z.mean(0); [K.__setitem__(f'{k}{s}',Z[s]) for s in range(3)]
        f=K[m&(K.label!='unsure').values].copy(); f['rip']=np.log(f.t_ripple_ratio.clip(.5,300)); f['far']=f.t_far_level; f['score']=f.t_score; f['np']=np.log2(f.n_detected.clip(1,4)); f['run']=r; f['w']=f.lgroup.map(n/f.lgroup.value_counts()) if r=='BM21_RP' else 1.; F[r]=f
    return F
def cross(F,c,C=.3,skip=True):
    o={}
    for r in F:
        g=lambda f:f[f.state=='kept'] if skip else f
        tr=pd.concat([F[q] for q in F if q!=r]); te=g(F[r]); o[r]=(te,te[c[0]].values if len(c)==1 else make_pipeline(StandardScaler(),LogisticRegression(C=C)).fit(tr[c],tr.label=='real').decision_function(te[c]))
    return o
if __name__=='__main__':
    ks=sys.argv[1:] or ['aligned','late']; F=frame(ks); print({r:f.groupby(['state','label']).size().to_dict() for r,f in F.items()}); C={'ripple':['rip'],'cues only':['rip','far','score','np']}
    for k in ks: C|={f'{k} seed {s}':[f'{k}{s}'] for s in range(3)}|{k:[k],k+' + picked files':[k,'np'],k+' + prominence':[k,'rip','far','score'],k+' + prominence + picked files':[k,'rip','far','score','np']}
    if len(ks)>1: C['both nets + all']=ks+['rip','far','score','np']
    for a,c in C.items(): o=cross(F,c); v=[auc(t.label=='real',s) for t,s in o.values()]; t,s=o['BM21_RP']; oa=cross(F,c,skip=False); print(f'{a:38s}',' '.join(f'{r[-8:]} {x:.3f}' for r,x in zip(F,v)),f'mean {np.mean(v):.3f} | BM21 weighted {auc(t.label=="real",s,sample_weight=t.w):.3f} | with rows the recurrence rule removes: '+' '.join(f'{auc(t.label=="real",s):.3f}' for t,s in oa.values()))
