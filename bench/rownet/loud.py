"""how much of the run the ion of every training row is there (rownet.course, first column, mean over the files). usage: loud.py RUN"""
import sys; sys.argv.append('x'); from extract import *
def held(a): st,run,mz,rt,fw,ppm=a; c,t,off=load(st,run); return rownet.course(c,t,mz/(1-np.interp(rt,t,off)*1e-6),rt,np.ones(len(mz)),ppm,fw)[:,0]
if __name__=='__main__':
    run=sys.argv[1]; D=R/'results/rownet_2026-12-29'; K=pd.read_pickle(D/f'data3/{run}.rows.pkl'); ppm=json.load(open(W/f'ws/{run}/out/params.json'))['ppm_tol']; st=sorted(p.stem for p in (W/f'ws/{run}/cache').glob('*.npz') if (W/f'ws/{run}/out/features/{p.stem}.tsv').exists())
    with get_context('spawn').Pool(int(os.environ['SLURM_CPUS_PER_TASK'])) as p: H=sum(p.imap_unordered(held,[(s,run,K.mz.values,K.rt.values,K.fw_s.iloc[0]/60,ppm) for s in st]))/len(st)
    np.save(D/f'loud/{run}.npy',H); print(run,len(st),{k:np.quantile(H[(K.kind==k).values],[.25,.5,.75]).round(3).tolist() for k in K.kind.unique()})
