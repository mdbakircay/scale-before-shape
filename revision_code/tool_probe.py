import warnings, numpy as np, pandas as pd, scipy, sklearn
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as Q
from sklearn.model_selection import cross_validate, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
class Flaky(LogisticRegression):
    def fit(self,X,y,**k):
        if len(X)==456: raise np.linalg.LinAlgError('simulated failure')
        return super().fit(X,y,**k)
X,y=load_breast_cancer(return_X_y=True)
print('versions',sklearn.__version__,pd.__version__,scipy.__version__,np.__version__)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    r=cross_validate(Flaky(max_iter=5000),X,y,cv=5); print('cross_validate test_score',r['test_score'],'warnings',{type(x.message).__name__ for x in w})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    r=cross_val_score(Flaky(max_iter=5000),X,y,cv=5,error_score=0); print('cross_val_score error_score=0',r,{type(x.message).__name__ for x in w})
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    g=GridSearchCV(Flaky(max_iter=5000),{'C':[1.0,0.1]},cv=5).fit(X,y); print('GridSearch best',g.best_params_, g.cv_results_['mean_test_score'], g.cv_results_['rank_test_score'],{type(x.message).__name__ for x in w})
df=pd.DataFrame({'S4':[0.94,0.97],'S5':[np.nan,0.97]})
print('pandas mean',df.mean().to_dict(),'numpy mean',np.mean(df.values,0))
print('pandas rank',df.rank(axis=1,ascending=False).values.tolist())
print('friedman nan', stats.friedmanchisquare([1,2,np.nan,4],[2,3,4,5],[3,1,2,2]))
print('wilcoxon nan', stats.wilcoxon([1,2,np.nan,4,5,6],[2,3,4,5,1,1]))
