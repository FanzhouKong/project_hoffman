"""train.py KIND HOLDOUT LABELS SEED [SHARE]
KIND, what the network has beside the reading of each shown file by itself (late): merged (the shown files merged at every time point), snap (the snapshot of ALL files without a pick, on the scale of the pick, neither moved nor scaled one by one), all (both)
HOLDOUT: a run left out, or none. LABELS, the rows labelled by eye (r3/labels3.pkl) that are used as training rows: no, all, a study whose labels are left out, or f0..f4 (that fifth left out). SHARE of the rows drawn that are labelled by eye"""
import sys,os,time,numpy as np,pandas as pd,torch,torch.nn as nn
D='/quobyte/metabolomicsgrp/fanzhou/hoffmann/results/rownet_2026-12-29/'; P,O=6,10; L=161; F=torch.nn.functional
def norm(shown,there):       # as rownet._channels; torch tensors
    m=there[...,None]; top=shown[...,77:84].amax(-1,keepdim=True).clamp(min=1e-9); r=shown/top; lin=r.clamp(max=3)*m; log=torch.log10(1+1000*r.clamp(max=30))/3*m; n=there.sum(1)[:,None,None]; oth=torch.where(n>1,(lin.sum(1,keepdim=True)-lin)/(n-1).clamp(min=1),torch.zeros(()))*m; pk=torch.zeros_like(lin); pk[:,:P]=m[:,:P]; return torch.stack([lin,log,oth,pk],2)
def cb(i,o,k): return nn.Sequential(nn.Conv1d(i,o,k,padding=k//2),nn.BatchNorm1d(o),nn.ReLU())
def pool(y): return torch.cat([y.mean(-1),y.amax(-1),y[...,17:23].mean(-1)],-1)
class Net(nn.Module):
    def __init__(s,kind):
        super().__init__(); s.kind=kind; s.mp=nn.MaxPool1d(2); s.c1=cb(4,16,7); s.c2=cb(16,32,5); s.c3=cb(32,32,5); d=32*6; s.merged=kind in('merged','all'); s.snap=kind in('snap','all')
        if s.merged: s.m2=cb(48,32,5); s.m3=cb(32,32,5); d+=96
        if s.snap: s.s1=cb(4,16,7); s.s2=cb(16,32,5); s.s3=cb(32,32,5); d+=96
        s.d=nn.Dropout(.3); s.h=nn.Linear(d,32); s.o=nn.Linear(32,1)
    def forward(s,x,th,v):
        b,k=x.shape[:2]; y=s.mp(s.c1(x.flatten(0,1))); z=pool(s.c3(s.mp(s.c2(y)))).view(b,k,-1); m=th[:,:,None]; n=m.sum(1).clamp(min=1); z=[(z*m).sum(1)/n,(z-1e9*(1-m)).amax(1)*(m.sum(1)>0)]
        if s.merged: m=m[...,None]; n=n[...,None]; u=y.view(b,k,16,-1)*m; a=u.sum(1)/n; z.append(pool(s.m3(s.mp(s.m2(torch.cat([a,u.amax(1),torch.sqrt(((u-a[:,None])**2*m).sum(1)/n+1e-6)],1))))))
        if s.snap: z.append(pool(s.s3(s.mp(s.s2(s.mp(s.s1(v)))))))
        return s.o(F.relu(s.h(s.d(torch.cat(z,-1)))))[:,0]
def load(r,src='data3'): z=np.load(D+f'{src}/{r}.npz'); return z['shown'].astype(np.float32),z['rise'],z['snap'].astype(np.float32),pd.read_pickle(D+f'{src}/{r}.rows.pkl').reset_index(drop=True)
def main():
    kind,hold,lab,seed=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); share=float(sys.argv[5]) if len(sys.argv)>5 else .1; torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK',8))); torch.manual_seed(seed); rng=np.random.default_rng(seed); T0=time.time(); A=[[] for _ in range(5)]; add=lambda *x:[a.append(b) for a,b in zip(A,x)]
    for r,w in(('PR2464_ST004500',1.),('PR2464_ST004501',1.),('PR2464_ST004502',1.),('HZV029_full',.6),('LI2018',.4)):
        if r==hold: continue
        s,ri,v,K=load(r); k=K.kind.values; ok=(ri[:,:P]>0).any(1)&(K.state.values!='recurrence'); m_=w*.4; g=[('truthrare',1,(w-m_)/2),('truth',1,(w-m_)/2),('commontruth',1,m_),('rand',0,w)] if (k=='truthrare').sum()>=50 else [('truth',1,w-m_),('commontruth',1,m_),('rand',0,w)]
        for q,y,u in g: q=np.flatnonzero((k==q)&ok); add(s[q],ri[q],v[q],np.full(len(q),y),np.full(len(q),u/max(len(q),1)))
    if lab!='no':                 # SHARE of what is drawn, half real and half noise: noise was starred without marking the real rows next to it
        J=pd.read_pickle(D+'r3/labels3.pkl'); J=J[(J.run!=hold)&(J.run!=lab)&('f'+J.fold.astype(str)!=lab)&(J.state!='recurrence')]; tot=share/(1-share)*sum(a.sum() for a in A[4])
        for (r,src),j in J.groupby(['run','src']): s,ri,v,_=load(r,src); i=j.row.values; y=(j.label=='real').values.astype(int); add(s[i],ri[i],v[i],y,np.where(y==1,tot/2/(J.label=='real').sum(),tot/2/(J.label=='noise').sum()))
        print('labels by eye',J.groupby(['run','by','label']).size().to_dict())
    S,Ri,V,Y,W=map(np.concatenate,A); n=len(Y); print(kind,hold,lab,seed,n,'rows',round(Y.mean(),2),flush=True); net=Net(kind); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.02); E,B=6,512; sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=E*(n//B)); t=torch.from_numpy; base=np.arange(L); Th=Ri>0
    for ep in range(E):
        o=rng.choice(n,n,p=W/W.sum()); l_=[]
        for i in range(0,n//B*B,B):
            j=o[i:i+B]; th=Th[j].copy()      # 1 to 6 of the files with a pick stay, whatever the row: their number says nothing about truth in training
            u=rng.random((B,P)); u[~th[:,:P]]=2; th[:,:P]&=np.argsort(np.argsort(u,1),1)<rng.choice([1,2,3,4,6],B)[:,None]
            c=rng.random(B)<.4; th[:,P:]&=~(c[:,None]&(np.arange(O)[None]>=rng.integers(0,O,B)[:,None]))
            g=(base-80)*np.exp(rng.uniform(-.35,.35))+80+rng.integers(-2,3); g=np.abs(g); g=np.where(g>L-1,2*(L-1)-g,g); lo=np.clip(np.floor(g).astype(int),0,L-2); ff=t(np.clip(g-lo,0,1).astype(np.float32)); st=lambda x:x[...,lo]*(1-ff)+x[...,lo+1]*ff; tt=t(th.astype(np.float32)); x=norm(st(t(S[j])),tt); v=st(t(V[j]))
            if rng.random()<.5: x=x.flip(-1); v=v.flip(-1)
            l=F.binary_cross_entropy_with_logits(net(x,tt,v),t((Y[j]*.96+.02).astype(np.float32))); opt.zero_grad(); l.backward(); opt.step(); sch.step(); l_.append(l.item())
        print(ep,round(np.mean(l_),4),round(time.time()-T0),'s',flush=True)
    net.eval(); tag=D+f'r3/net{share:g}/{kind}_{hold}_{lab}_{seed}'; torch.save(net.state_dict(),tag+'.pt')
    for r,src in[(r,'data3') for r in([hold] if hold!='none' else [])+['MX','BM21_RP']]+[(r,'r3') for r in('MX','PR2464_ST004501','HZV029_full')]:
        s,ri,v,K=load(r,src); p=[]
        with torch.no_grad():
            for i in range(0,len(K),1024): th=t((ri[i:i+1024]>0).astype(np.float32)); p.append(net(norm(t(s[i:i+1024]),th),th,t(v[i:i+1024])).numpy())
        np.save(tag+f'_{r}{"" if src=="data3" else "_r3"}.npy',np.concatenate(p))
    print('weights',sum(q.numel() for q in net.parameters()),'done',round(time.time()-T0),'s')
if __name__=='__main__': main()
