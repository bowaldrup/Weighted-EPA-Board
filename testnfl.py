import warnings, numpy as np, pandas as pd; warnings.filterwarnings('ignore')
from model import *
d,X=load('nfl'); O,seen,*_=rate(d,X,P['nfl']); K=len(X)+1; F,Ft=feats(O,d.neutral.to_numpy(float)); ix={c:i+1 for i,c in enumerate(X)}; ix['pts']=0; S=d.season.to_numpy(); mar=(d.hs-d['as']).to_numpy(float)
o=lambda c:F[:,ix[c]]; f=lambda c:F[:,K+ix[c]]; h=F[:,-1]
V={'points':np.c_[o('pts')+f('pts'),h],'EPA':np.c_[o('x_epa')+f('x_epa'),h],'article WEPA':np.c_[o('x_epa')+o('x_wepa')+f('x_epa')+f('x_dwepa'),h],'article off/def free':np.c_[o('x_epa')+o('x_wepa'),f('x_epa')+f('x_dwepa'),h],'points+article':np.c_[o('pts')+f('pts'),o('x_epa')+o('x_wepa'),f('x_epa')+f('x_dwepa'),h]}
pr={k:np.full(len(d),np.nan) for k in V}; u=np.isfinite(mar)&(seen>=3)
for y in range(2013,2027):
    tr=u&(S<y)&(S>=y-10)
    for k,A in V.items(): b=np.linalg.lstsq(A[tr],mar[tr],rcond=None)[0]; pr[k][S==y]=A[S==y]@b
add_market(d,'nfl'); pr['market']=d.mm.to_numpy()
r2=lambda y,p:1-((y-p)**2).sum()/((y-y.mean())**2).sum()
for a,b in((2013,2019),(2020,2026),(2013,2026)):
    q=u&(S>=a)&(S<=b)&np.isfinite(d.mm); print(a,b,q.sum(),{k:round(r2(mar[q],v[q]),4) for k,v in pr.items()},{k:round(np.corrcoef(v[q]-d.mm[q],mar[q]-d.mm[q])[0,1],3) for k,v in pr.items() if k!='market'})
