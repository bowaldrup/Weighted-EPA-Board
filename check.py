"""Sanity checks: python check.py. (1) changing future results must not move earlier projections, (2) the pick log grades correctly."""
import os, warnings, numpy as np, pandas as pd, model, generate as G; warnings.filterwarnings('ignore')
real = model.load
for s in ('nba', 'nhl', 'cfb'):
    a = model.project(s)[0]; cut = a.date[a.hs.notna()].max()-pd.Timedelta(days=30)
    def fake(t):
        d, X = real(t); f = (d.date >= cut) & d.hs.notna(); d.loc[f, 'hs'] += 40; d.loc[f, ['h_'+c for c in X]] *= 5; return d, X
    model.load = fake; b = model.project(s)[0]; model.load = real; e = a.date <= cut; print(s, 'projections before the change moved by', float((a.cm-b.cm)[e].abs().max()), '| after it moved by', round(float((a.cm-b.cm)[~e].abs().max()), 1))
    assert (a.cm-b.cm)[e].abs().max() < 1e-9
d = model.load('nba')[0]; d = d[d.hs.notna() & d.line.notna()].tail(40); R = []
for x in d.itertuples():
    m, t = x.hs-x._asdict().get('as', d.loc[x.Index, 'as']), x.hs+d.loc[x.Index, 'as']
    for mk, sd, ln, pr, v in (('Spread','home',-x.line,x.h_sp,m-x.line), ('Spread','away',x.line,x.a_sp,x.line-m), ('Total','over',x.tl,x.ov,t-x.tl), ('Total','under',x.tl,x.un,x.tl-t), ('Moneyline','home',np.nan,x.h_ml,m), ('Moneyline','away',np.nan,x.a_ml,-m)):
        R.append(dict(logged='t', id=f'nba:{x.gid}', sport='nba', game='', start='', market=mk, side=sd, pick='', line=ln, price=pr, p=.5, gap=1, tier=2, result=None, ret=np.nan, want='push' if v == 0 else 'win' if v > 0 else 'loss'))
R = pd.DataFrame(R); G.LOG = '/tmp/testlog.csv'; R.drop(columns='want').to_csv(G.LOG, index=False); G.log(dict(games=[], picks=[])); z = pd.read_csv(G.LOG); print('graded', len(z), 'mismatches', int((z.result != R.want).sum()), z.result.value_counts().to_dict()); assert (z.result == R.want).all()
