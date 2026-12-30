"""what the ion of every training row does over the whole run (rownet.course, mean over the files). usage: course.py RUN SRC   (SRC data3 or r3)"""
import sys; RUN,SRC=sys.argv[1:3]; from extract import *
def one(a): st,run,mz,rt,h,fw,ppm=a; c,t,off=load(st,run); a=time.time(); z=rownet.course(c,t,mz/(1-np.interp(rt,t,off)*1e-6),rt,h,ppm,fw); return z,time.time()-a
if __name__=='__main__':
    run=RUN; D=R/'results/rownet_2026-12-29'; K=pd.read_pickle(D/f'{SRC}/{run}.rows.pkl'); ppm=json.load(open(W/f'ws/{run}/out/params.json'))['ppm_tol']; st=sorted(p.stem for p in (W/f'ws/{run}/cache').glob('*.npz') if (W/f'ws/{run}/out/features/{p.stem}.tsv').exists())
    with get_context('spawn').Pool(int(os.environ['SLURM_CPUS_PER_TASK'])) as p: H,T=zip(*p.imap_unordered(one,[(s,run,K.mz.values,K.rt.values,K.height.values,K.fw_s.iloc[0]/60,ppm) for s in st]))
    H=np.mean(H,0); (D/'course').mkdir(exist_ok=True); np.save(D/f'course/{run}_{SRC}.npy',H); l=np.load(D/f'loud/{run}.npy') if SRC=='data3' else K.loud.values; print('RESULT',run,SRC,len(K),'rows,',len(st),'files, s per file',np.median(T).round(3),'difference from held(), 95 %',np.quantile(np.abs(H[:,0]-l),.95).round(3))
