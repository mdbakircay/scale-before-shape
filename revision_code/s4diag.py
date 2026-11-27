import sys; sys.path.insert(0,sys.argv[1]); from common import *
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold
print('Phi^-1(1-1e-7)=',norm.ppf(1-1e-7))
for ds in rp.DATASETS:
    X,y=rp.LOADERS[ds](); out=[]
    for seed in rp.SEEDS:
        for tr,te in StratifiedKFold(10,shuffle=True,random_state=seed).split(X,y):
            a,_=rp.t_quantile(X[tr],X[te]); out.append((np.abs(a.mean(0)).max(), a.std(0).mean(), a.std(0).max(), np.abs(a).max(), (np.abs(a)>5.19).mean()))
    o=np.array(out).mean(0); print(ds, 'max|mean| %.3f meanSD %.3f maxSD %.3f max|x| %.3f share_at_clip %.3f'%tuple(o))
