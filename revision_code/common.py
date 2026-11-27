import sys, os, json, numpy as np, pandas as pd, importlib.util
SP=__import__('os').environ.get('SBS_ROOT', '.')
spec=importlib.util.spec_from_file_location('rp',SP+'/repo/reproduce.py'); rp=importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)
D=SP+'/data/'
def load_sylhet():
    df=pd.read_csv(D+'sylhet_diabetes.csv')
    return df.drop('Label',axis=1).values.astype(float), df['Label'].values.astype(int)
def load_pima():
    df=pd.read_csv(D+'pima_diabetes.csv'); return df.iloc[:,:-1].values.astype(float), df.iloc[:,-1].values.astype(int)
def load_heart():
    df=pd.read_csv(D+'heart_disease.csv').dropna(); return df.iloc[:,:-1].values.astype(float),(df.iloc[:,-1]>0).astype(int).values
rp.LOADERS.update({'Sylhet':load_sylhet,'PIMA':load_pima,'HeartDisease':load_heart})
from sklearn.preprocessing import QuantileTransformer, StandardScaler
def t_quantile_z(Xtr,Xte):
    a,b=rp.t_quantile(Xtr,Xte); sc=StandardScaler(); return sc.fit_transform(a), sc.transform(b)
