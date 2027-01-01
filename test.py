import sys, time, warnings, numpy as np, pandas as pd; warnings.filterwarnings('ignore')
from model import *
mae = lambda a: float(np.abs(a).mean()); r2 = lambda y, p: 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
for s in sys.argv[1:]:
    t = time.time(); d, X, W, O, _ = project(s); sm, st = add_market(d, s); mar, tot = d.hs-d['as'], d.hs+d['as']; u = d.cm.notna() & mar.notna() & (d.seen >= (3 if s in ('nfl','cfb') else 8)); m = u & d.mm.notna() & d.mt.notna()
    print(f"\n## {s} games {u.sum()} / with odds {m.sum()}  ({time.time()-t:.0f}s)  parts {d.loc[mar.notna(), 'h_'+X[0]].notna().mean():.3f}")
    for nme, q in (('all', u), ('odds', m)):
        print(nme, 'margin R2 plain %.4f weighted %.4f' % (r2(mar[q], d.bm[q]), r2(mar[q], d.cm[q])), '' if nme == 'all' else 'market %.4f' % r2(mar[q], d.mm[q]), '| total R2 plain %.4f weighted %.4f' % (r2(tot[q], d.bt[q]), r2(tot[q], d.ct[q])), '' if nme == 'all' else 'market %.4f' % r2(tot[q], d.mt[q]))
    print('by season margin lift:', {int(y): round(r2(mar[u & (d.season == y)], d.cm[u & (d.season == y)])-r2(mar[u & (d.season == y)], d.bm[u & (d.season == y)]), 4) for y in sorted(d.season[u].unique())})
    for c, mk, act in (('cm', 'mm', mar), ('ct', 'mt', tot)):   # how much of the gap to the market is real
        g, e = (d[c]-d[mk])[m], (act-d[mk])[m]; b = (g*e).sum()/(g*g).sum(); se = np.sqrt(((e-b*g)**2).mean()/(g*g).sum()); print(c, 'share of gap that is real %.3f +/- %.3f' % (b, se), 'avg gap %.2f' % mae(g))
    y = max(k[0] for k in W); w, k, a, l = W[y, 'cm']; K = len(X)+1; print('lam', {c: W[y, c][3] for c in ('cm', 'ct')}, 'scale %.3f hfa %.2f' % (a, w[-1])); print(pd.DataFrame(dict(off=w[1:K], deff=w[K+1:2*K]), index=X).div((w[0]+w[K])/2).round(2).T.to_string(), 'pts', w[0].round(2), w[K].round(2))
