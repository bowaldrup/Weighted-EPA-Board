"""Turns projections into bets: every side of every market, its no-vig chance, and a chance nudged by the model only as far as the model has earned."""
import numpy as np, pandas as pd
from model import novig, lg, sg
NEED = dict(nfl=3, cfb=3)
def sides(d, s):
    """Two rows per market. gap = model minus book, in units of a typical miss (positive = model likes this side)."""
    R = []; mar, tot = d.hs-d['as'], d.hs+d['as']; done = d.hs.notna(); u = done & d.mm.notna() & d.mt.notna(); om, ot = (mar-d.mm)[u].std(), (tot-d.mt)[u].std()
    gm, gt = (d.cm-d.mm)/om, (d.ct-d.mt)/ot
    def add(m, side, price, fair, gap, win, push, line):
        r = pd.DataFrame(dict(i=d.index, gid=d.gid, season=d.season, date=d.date, market=m, side=side, line=line, price=price, fair=fair, gap=gap, seen=d.seen)); r['ret'] = np.where(~done, np.nan, np.where(push, 0, np.where(win, r.price-1, -1.))); r['win'] = np.where(~done | push, np.nan, win); R.append(r[r.price.notna() & r.fair.notna() & r.gap.notna()])
    if s == 'soccer': q = 1/d[['h_ml', 'o_d', 'a_ml']]; q = q.div(q.sum(axis=1), axis=0); fh, fa = q.h_ml, q.a_ml
    else: fh = novig(d.h_ml, d.a_ml); fa = 1-fh
    draw = (mar == 0) & (s != 'soccer'); add('Moneyline', 'home', d.h_ml, fh, gm, mar > 0, draw, np.nan); add('Moneyline', 'away', d.a_ml, fa, -gm, mar < 0, draw, np.nan)
    if s != 'soccer': f = novig(d.h_sp, d.a_sp); add('Spread', 'home', d.h_sp, f, gm, mar > d.line, mar == d.line, -d.line); add('Spread', 'away', d.a_sp, 1-f, -gm, mar < d.line, mar == d.line, d.line)
    f = novig(d.ov, d.un); add('Total', 'over', d.ov, f, gt, tot > d.tl, tot == d.tl, d.tl); add('Total', 'under', d.un, 1-f, -gt, tot < d.tl, tot == d.tl, d.tl)
    z = pd.concat(R, ignore_index=True); return z[z.seen >= NEED.get(s, 8)].reset_index(drop=True), om, ot
def trust(tr):
    """One number per market: how far to move off the book's chance per unit of gap. 0 = ignore the model, about 1.7 = believe it fully. Starts at 0 and has to be earned."""
    z = tr[tr.win.notna() & tr.side.isin(['home', 'over'])]
    if len(z) < 200: return 0., 9.
    o, g, y = lg(z.fair.to_numpy()), z.gap.to_numpy(), z.win.to_numpy(float); X = np.c_[g, np.ones(len(g))]; b = np.zeros(2); pen = np.array([40., 40.])      # second column soaks up any lasting home/over bias so it isn't credited to the model
    for _ in range(30): p = sg(o+X@b); H = (X*(p*(1-p))[:, None]).T@X+np.diag(pen); b += np.linalg.solve(H, X.T@(y-p)-pen*b)
    return float(b[0]), float(np.sqrt(np.linalg.inv(H)[0, 0]))
def walk(z):
    """Prices each season with trust learned from earlier seasons only."""
    z = z.copy(); z['p'] = np.nan; z['b'] = 0.
    for (m, y), g in z.groupby(['market', 'season']):
        b, se = trust(z[(z.market == m) & (z.season < y)]); b = max(b, 0) if (z.market.eq(m) & (z.season < y)).sum() >= 800 else np.nan; z.loc[g.index, 'p'] = sg(lg(g.fair)+b*g.gap); z.loc[g.index, 'b'] = b
    z['ev'] = z.p*z.price-1; return z
MAXP = 4.0      # no longshots past +300: their book prices carry a much bigger cut, so small model errors look like value
SHOW = dict(nhl='Moneyline', mlb='Moneyline', soccer='Moneyline')      # one side bet per game; the other sports show the spread
def qualifies(tr):
    """A market makes the card when its trust number is at least two standard errors above zero on past games."""
    if (tr.win.notna()).sum() < 1600: return False, 0., 9.
    b, se = trust(tr); return b/se >= 2, b, se
def card(z):
    """Replays the card season by season: which markets qualified and how big a gap was needed are both decided from earlier seasons."""
    P = []
    for (s, m), g in z.groupby(['s', 'market']):
        if m not in ('Total', SHOW.get(s, 'Spread')): continue
        for y in sorted(g.season.unique()):
            tr = g[g.season < y]
            if qualifies(tr)[0]: P.append(g[(g.season == y) & g.win.notna() & (g.gap >= tr.gap[tr.gap > 0].quantile(.8))])
    return pd.concat(P) if P else z.iloc[:0]
