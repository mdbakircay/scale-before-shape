import warnings, numpy as np, sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as Q
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
X,y=load_breast_cancer(return_X_y=True)
accs=[];msgs=set();errs=0
for seed in [42,43,44,45,46]:
  for tr,te in StratifiedKFold(10,shuffle=True,random_state=seed).split(X,y):
    sc=StandardScaler().fit(X[tr])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            m=Q().fit(sc.transform(X[tr]),y[tr]); accs.append((m.predict(sc.transform(X[te]))==y[te]).mean())
        except Exception as e: errs+=1; msgs.add(type(e).__name__)
        for x in w: msgs.add(str(x.message)[:60])
print(sklearn.__version__,'errors',errs,'ok',len(accs),'mean acc',np.mean(accs) if accs else None, msgs)
