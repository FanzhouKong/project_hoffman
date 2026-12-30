"""training and test rows as rownet.Rows sees them. usage: extract.py RUN OUTDIR. Reads the workspace runs of results/noise_rules_2026-12-29
truth: rows that answer a truth compound; rand: a bump of a random ion in a random file, at a time where no row is; label: the user's; rare: a sample for operating points; commontruth, common: rows picked in more than a tenth of the files, with their real picks"""
import sys,os,time,json,numpy as np,pandas as pd; from pathlib import Path; from multiprocessing import get_context
R=Path('/quobyte/metabolomicsgrp/fanzhou/hoffmann'); sys.path.insert(0,str(R/'.worktrees/engine')); W=R/'results/noise_rules_2026-12-29'
from peak3d import rownet; from peak3d.io import Cloud
def load(st,run):
    c=Cloud.load_npz(W/f'ws/{run}/cache/{st}.npz'); w=pd.read_csv(W/f'ws/{run}/out/rt_correction/{st}.tsv',sep='\t'); return c,w.rt_corr.values,w.mz_offset_ppm.values
def rand(a):
    st,run,ions,rows,fw,ppm,seed=a; c,t,off=load(st,run); rng=np.random.default_rng(seed); out=[]; k=np.ones(3)/3
    for mz in ions:
        y=np.convolve(c.eic(mz/(1-np.median(off)*1e-6),ppm),k,'same'); i=np.flatnonzero((y[1:-1]>0)&(y[1:-1]>=y[:-2])&(y[1:-1]>y[2:]))+1; r=rows[1][np.abs(rows[0]/mz-1)<1e-5]
        if len(r): i=i[np.abs(t[i][:,None]-r[None]).min(1)>4*fw]
        i=i[(t[i]>t[0]+2*fw)&(t[i]<t[-1]-2*fw)]
        if len(i): out.append((mz,t[rng.choice(i[np.argsort(-y[i])[:10]])]))
    return out
def first(a):      # apex and rise of every row in one file
    st,run,mz,rt,ids,fw,ppm=a; c,t,off=load(st,run); Y=rownet.look(c,t,mz/(1-np.interp(rt,t,off)*1e-6),rt,ppm,fw,np.full(len(mz),1e6)).astype(np.float32); m=slice(rownet.MID-rownet.REACH,rownet.MID+rownet.REACH+1); h=Y[:,m].max(1)*1e6; r=rownet._centre(Y); f=pd.read_csv(W/f'ws/{run}/out/features/{st}.tsv',sep='\t',usecols=['group_id','height']).groupby('group_id').height.max(); return h,r,f.reindex(np.where(ids>=0,ids,-9)).values
def one(a): st,run,mz,rt,h,fw,ppm=a; c,t,off=load(st,run); return rownet.look(c,t,mz/(1-np.interp(rt,t,off)*1e-6),rt,ppm,fw,h)
if __name__=='__main__':
    T0=time.time(); run,O=sys.argv[1],Path(sys.argv[2]); rng=np.random.default_rng(1); t=pd.read_pickle(W/f'rows/{run}.pkl'); N=int(t.N.iloc[0]); par=json.load(open(W/f'ws/{run}/out/params.json')); ppm=par['ppm_tol']; F=W/f'ws/{run}/out/features'
    st=sorted(p.stem for p in (W/f'ws/{run}/cache').glob('*.npz') if (F/f'{p.stem}.tsv').exists()); fw=np.median([json.load(open(F/f'{s}.params.json'))['fwhm_med'] for s in st]); t['label']='';t['lgroup']=''
    for k in(pd.read_csv(R/'results/peak_labels_2026-12-29/labels.tsv',sep='\t',keep_default_na=False),pd.read_csv(R/'results/peak_labels2_2026-12-29/labels.tsv',sep='\t',keep_default_na=False)):
        k=k[(k.rep=='')&(k.study==dict(MX='MX',PR2464_ST004502='P2',BM21_RP='BM21_RP').get(run))]
        for z in k.itertuples():
            d=((t.mz/z.mz-1).abs()*1e6/4)**2+((t.rt-z.rt).abs()*60/1.5)**2
            if d.min()<=1: t.loc[d.idxmin(),['label','lgroup']]=[z.v,z.group]
    rare=(t.n_detected<=.1*N)&(N>=10); hf=W/f'rows/{run}.hits.pkl'; tr=pd.Series(False,t.index)
    if hf.exists(): h=pd.read_pickle(hf); tr=pd.Series(t.index.isin(h[h.truth!='TN(junk)'].group_id),t.index)&~t['copy']
    pick=lambda m,n:(lambda i:list(i if len(i)<=n else rng.choice(i,n,replace=False)))(t.index[m]); S=dict(label=pick(t.label!='',999),truthrare=pick(tr&rare,99999),truth=pick(tr&~rare,3000),rare=pick(rare&~tr&(t.label==''),99999 if run in('MX','BM21_RP','PR2464_ST004502') else 4000),commontruth=pick(tr&~rare,4000),common=pick(~rare&~tr,99999 if run=='MX' else 4000)); seen=set(); K=[]
    for n,i in S.items(): K+=[(g,n) for g in i if g not in seen or n=='commontruth']; seen|=set(i)
    K=pd.DataFrame(K,columns=['group_id','kind']).join(t[['mz','rt','n_detected','label','lgroup','state','copy','t_ripple_ratio','m_ripple_ratio','t_far_level','t_score']],on='group_id'); ions=np.array_split(rng.choice(t.mz.values,5000),len(st)); rows=(t.mz.values,t.rt.values)
    with get_context('spawn').Pool(int(os.environ['SLURM_CPUS_PER_TASK'])) as p:
        q=[x for z in p.imap(rand,[(f,run,i,rows,fw,ppm,j) for j,(f,i) in enumerate(zip(st,ions))]) for x in z]; K=pd.concat([K,pd.DataFrame(q,columns=['mz','rt']).assign(kind='rand',group_id=-1)],ignore_index=True); n=len(K); isr=(K.kind=='rand').values; com=(K.kind=='truth').values; job=lambda f,*x:(f,run,K.mz.values,K.rt.values,*x,fw,ppm)
        ap,ri,hp=(np.stack(x,1) for x in zip(*p.imap(first,[job(f,K.group_id.values) for f in st]))); pk=np.isfinite(hp)&~isr[:,None]; thin=pk&(rng.random(pk.shape)<.1); thin[~thin.any(1)]=pk[~thin.any(1)]; pk[com]=thin[com]      # common truth rows for training: a tenth of their files count as picked
        o=np.argsort(np.argsort(-ri,1),1); m=rng.integers(1,max(1,min(4,int(.1*N)))+1,n) if N>=10 else np.ones(n,int); m=np.where((rng.random(n)<.4)&(N>=10),np.maximum(1,(N*rng.uniform(.04,.8,n)).astype(int)),m); pk[isr]=((o<m[:,None])&(ri>0))[isr]      # rand: the 1 to 4 files where it rises most, or for 4 in 10 of them a larger share of the files, up to 0.8
        A_=np.where(pk,np.nan_to_num(hp),0).max(1); i=np.argmax(np.where(pk,ap,-1),1); e_=ap[np.arange(n),i]; ok=~isr&(e_>0)&(A_>0); q=np.log(A_[ok]/e_[ok]); print('height of a pick over the top of its trace, quantiles',np.exp(np.quantile(q,[.05,.25,.5,.75,.95])).round(2)); h=np.where(isr,e_*np.exp(rng.choice(q,n)),A_); h=np.where(h>0,h,np.maximum(e_,1))
        A=rownet.Rows(n); ta=0
        for j,z in enumerate(p.imap(one,[job(f,h) for f in st])): a=time.time(); A.add(z,pk[:,j]); ta+=time.time()-a
    K['picks_shown']=pk.sum(1); K['height']=h
    for a,b in((0,rownet.PICKED),(rownet.PICKED,None)): o=np.argsort(-A.rise[:,a:b],1,kind='stable'); A.rise[:,a:b]=np.take_along_axis(A.rise[:,a:b],o,1); A.shown[:,a:b]=np.take_along_axis(A.shown[:,a:b],o[...,None],1)     # tallest first (the network does not care; train.py takes them from the front)
    K['N']=N; K['run']=run; K['fw_s']=fw*60; np.savez(O/f'{run}.npz',shown=A.shown,rise=A.rise,snap=A.snapshot().astype(np.float16)); K.to_pickle(O/f'{run}.rows.pkl'); print(run,N,'files, width',round(fw*60,2),'s, ppm',ppm,K.kind.value_counts().to_dict(),K.label[K.label!=''].value_counts().to_dict(),'add',round(ta,1),'s, all',round(time.time()-T0),'s')
