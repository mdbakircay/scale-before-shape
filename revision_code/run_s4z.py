import sys,time,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,sys.argv[1]); from common import *
ds=sys.argv[2]; out=SP+f'/work/s4z_{ds}.json'
res=json.load(open(out)) if os.path.exists(out) else {}
X,y=rp.LOADERS[ds]()
for clf in rp.CLF_NAMES:
    if clf in res: continue
    t=time.time(); r=rp.run_pair(clf,X,y,t_quantile_z); res[clf]=r
    print(ds,clf,round(r['acc_mean'],4),r['n_fit_failures'],r['collapsed_folds'],round(time.time()-t,1),flush=True)
    json.dump(res,open(out,'w'))
