import sys; sys.argv=['x']; exec(open('analysis.py').read().split('res = {"meta"')[0])
def m(ds,c,s,k):
    v=R[ds][c].get(C[s]); return np.nan if v is None else v[k]
rows=[]
for k in ['bacc_mean','auc_mean','f1_mean']:
    for ds in DS:
        for s in ['S2','S3','S4Z']:
            b=[c for c in SHAPE if np.isfinite(m(ds,c,s,k)) and np.isfinite(m(ds,c,'S5',k))]
            d=np.array([m(ds,c,s,k)-m(ds,c,'S5',k) for c in b])
            rows.append({'metric':k,'dataset':LAB[ds],'contrast':s+'-S5','N':len(b),'mean':d.mean(),'p':wil(d),'dz':dz(d),'tost':tost(d)})
df=pd.DataFrame(rows)
for k,g in df.groupby('metric'): df.loc[g.index,'holm']=holm(g.p.values); df.loc[g.index,'tost_holm']=holm(g.tost.values)
df.to_csv('out/robust_metrics.csv',index=False); print(df.round(4).to_string())
