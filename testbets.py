import sys, warnings, numpy as np, pandas as pd; warnings.filterwarnings('ignore')
from model import *; from price import *
for s in sys.argv[1:]:
    d, *_ = project(s); add_market(d, s); z, om, ot = sides(d, s); w = walk(z); print(f'\n## {s} miss {om:.1f}/{ot:.1f}')
    for m, g in w.groupby('market'):
        r = g[g.win.notna()]; t = g[g.p.notna() & g.ret.notna()]; b = t[t.ev > 0]; b2 = t[t.ev > .02]; side = r[r.gap > 0]; bb, se = trust(g)
        top = side[side.gap >= side.gap.quantile(.8)]; f = lambda x: f'n={len(x)} roi={x.ret.mean():+.3f} se={x.ret.std()/max(len(x),1)**.5:.3f}'
        print(f'{m:10s} trust {bb:+.2f}+/-{se:.2f} | model side win {side.win.mean():.4f} vs fair {side.fair.mean():.4f} {f(side)} | top fifth win {top.win.mean():.4f} vs {top.fair.mean():.4f} {f(top)} | EV>0 {f(b)} | EV>2% {f(b2)} by yr { {int(k): (len(v), round(v.ret.mean(),3)) for k,v in b.groupby("season")} }')
