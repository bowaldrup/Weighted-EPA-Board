"""Builds board.json and index.html (page.html with the board inside), and grades data/log.csv. Run after the data is in data/."""
import json, os, sys, warnings, datetime as dt, numpy as np, pandas as pd
from model import *; from price import *
warnings.filterwarnings('ignore')
NOW = pd.Timestamp(os.environ.get('NOW') or dt.datetime.now(dt.timezone.utc).isoformat()).tz_convert('UTC')
ALL = dict(nfl='NFL', cfb='College football', nba='NBA', cbb='College basketball', nhl='NHL', mlb='MLB', soccer='Soccer'); UNIT = dict(nhl='goals', soccer='goals', mlb='runs')
LAB = dict(x_epa='Play-by-play value (EPA)', x_scramble='QB scrambles', x_stuffed2='Stuffed 2nd-down runs', x_incdepth='Incompletions', x_fumble='Lost fumbles', x_sackfum='Strip sacks lost', x_int='Interceptions', x_goalline='Goal-line plays', x_wp='Plays in close games', x_fg='Field goals', x_third='3rd-down conversions', x_kicks='Punts and kickoffs', x_wepa="Article's offense formula", x_dwepa="Article's defense formula",
    x_hot3='3-point shooting luck', x_hot2='2-point shooting luck', x_hotft='Free-throw luck', x_vol3='3-point volume', x_ftdrawn='Getting to the line', x_oreb='Offensive rebounds', x_tov='Turnovers', x_poss='Pace', x_xg='Even-strength chances', x_finish='Even-strength finishing', x_ppxg='Power-play chances', x_ppfinish='Power-play finishing', x_empty='Empty-net goals', x_wp_nhl='Chances in close games',
    x_events='Hits and walks value', x_hr='Home runs', x_bb='Walks', x_k='Strikeouts', x_hits='Balls in play', x_blowout='Blowout offense', x_sot='Shots on target', x_miss='Shots off target', x_corner='Corners', x_red='Opponent red cards')
lab = lambda s, c: LAB['x_wp_nhl'] if s == 'nhl' and c == 'x_wp' else LAB[c]
r = lambda x, n=2: None if x is None or not np.isfinite(x) else round(float(x), n)
R2 = lambda y, p: 1-((y-p)**2).sum()/((y-y.mean())**2).sum()

def sport(s, out, zs):
    d, X, W, O, e = project(s); add_market(d, s); z, om, ot = sides(d, s); z['s'] = s; z = z[z.price < MAXP]; zs.append(z); K = len(X)+1; y = int(d.season.max()); wm, km, am, _ = W[y, 'cm']; wt, kt, at, _ = W[y, 'ct']
    mar, tot = d.hs-d['as'], d.hs+d['as']; u = d.cm.notna() & mar.notna() & (d.seen >= NEED.get(s, 8)); q = u & d.mm.notna(); Fm, Ft = feats(O, d.neutral.to_numpy(float))
    byy = [[int(k), r(R2(mar[g.index], g.bm), 4), r(R2(mar[g.index], g.cm), 4)] for k, g in d[u].groupby('season')]; b0 = (wm[0]+wm[K])/2
    out['sports'][s] = dict(name=ALL[s], unit=UNIT.get(s, 'points'), games=int(u.sum()), plain=r(R2(mar[u], d.bm[u]), 4), weighted=r(R2(mar[u], d.cm[u]), 4), up=sum(b[2] > b[1] for b in byy), seasons=len(byy), since=byy[0][0], mg=int(q.sum()), mplain=r(R2(mar[q], d.bm[q]), 4), mweighted=r(R2(mar[q], d.cm[q]), 4), book=r(R2(mar[q], d.mm[q]), 4), last=str(d.date[d.hs.notna()].max().date()), lastdata=str(d.date[d.hs.notna() & d['h_'+X[0]].notna()].max().date()))
    sdo, sdd = np.nanstd(Fm[u, 1:K], axis=0), np.nanstd(Fm[u, K+1:2*K], axis=0)      # swing = points of spread a typical edge in this part adds or removes
    out['weights'][s] = [dict(n=lab(s, c), o=r(wm[1+j]/b0), d=r(wm[K+1+j]/b0), so=r(wm[1+j]*sdo[j]), sd=r(wm[K+1+j]*sdd[j])) for j, c in enumerate(X)]
    # record of every market's strongest fifth, and whether the market has earned a place on the card
    mk = {}
    for m in ('Total', SHOW.get(s, 'Spread')):
        g = z[z.market == m]; ok, b, se = qualifies(g); c = float(g.gap[g.gap > 0].quantile(.8)); t = g[g.win.notna() & (g.gap >= c)]; mk[m] = dict(on=bool(ok), b=max(b, 0.), t=r(b/se), cut=c, n=len(t), win=r(t.win.mean(), 4), fair=r(t.fair.mean(), 4), roi=r(t.ret.mean(), 4))
    out['markets'][s] = {m: {k: (r(v, 3) if isinstance(v, float) and k in ('b', 'cut') else v) for k, v in x.items()} for m, x in mk.items()}
    # team table: what plain scoring says versus what the reweighted parts say
    nm = pd.read_csv(f'{D}{s}_names.csv').set_index('id').name.to_dict() if os.path.exists(f'{D}{s}_names.csv') else {}; name = lambda t: nm.get(t) or (str(t).split(' ', 1)[1] if s == 'soccer' else str(t))
    cur = d[(d.season == y) & d.hs.notna()]; T = []; n, x = e['n'], e['x']; A = (cur.hi.value_counts().add(cur.ai.value_counts(), fill_value=0)); key = {**dict(zip(d.ai, d['at'])), **dict(zip(d.hi, d.ht))}
    for i, c in A.items():
        if c < (4 if s in ('nfl', 'cfb') else 8) or (s in ('cfb', 'cbb') and i in set(d.hi[d.hk == -1]) | set(d.ai[d.ak == -1])): continue
        T.append([name(key[i]), float(am*(x[i, 0]-x[n+i, 0])), float(wm[:K]@x[i]-wm[K:2*K]@x[n+i])])
    if T:
        t = np.array([a[1:] for a in T]); t -= t.mean(0); o = np.argsort(t[:, 1]-t[:, 0]); J = lambda ix: [[T[i][0], r(t[i, 0], 1+(s in UNIT)), r(t[i, 1], 1+(s in UNIT))] for i in ix]; out['teams'][s] = dict(up=J(o[::-1][:8]), down=J(o[:8]), top=J(np.argsort(-t[:, 1])[:10]), n=len(T))
    # upcoming games
    up = d[d.hs.isna() & d.cm.notna() & d.mm.notna() & d.mt.notna() & d.start.notna()].copy()
    if not len(up): return
    up['t0'] = pd.to_datetime(up.start, utc=True, format='mixed'); up = up[(up.t0 > NOW) & (up.t0 < NOW+pd.Timedelta(days=5 if s in ('nfl', 'cfb') else 1.5))]; cm_ = np.nanmean(Ft[(d.season == y) & u], axis=0)
    for i, g in up.iterrows():
        gid = f'{s}:{g.gid}'; H, V = name(g.ht), name(g['at']); xm, xt = Fm[i]*wm, (Ft[i]-cm_)*wt; part = {c: (float(xm[1+j]+xm[K+1+j]), float(xt[1+j]+xt[K+1+j])) for j, c in enumerate(X)}; dm = (wm[0]-am)*Fm[i, 0]+(wm[K]-am)*Fm[i, K]
        G = dict(id=gid, s=s, t=g.t0.isoformat(), h=H, a=V, n=int(g.neutral or 0), line=r(g.line), tl=r(g.tl), ml=[r(g.h_ml, 3), r(g.a_ml, 3)], m=r(g.cm), mm=r(g.mm), p=r(g.bm), tt=r(g.ct), mt=r(g.mt), early=int(g.seen < NEED.get(s, 8))); out['games'].append(G)
        for m in mk:
            q = z[(z.i == i) & (z.market == m) & (z.gap > 0)]
            if not len(q): continue
            k = q.iloc[0]; M = mk[m]; sgn = 1 if k.side in ('home', 'over') else -1; tt = m == 'Total'; p = float(sg(lg(k.fair)+M['b']*k.gap))
            dr = sorted(((lab(s, c), sgn*v[tt]) for c, v in part.items()), key=lambda a: -a[1])[:3]; side = {'home': H, 'away': V}.get(k.side, k.side.title())
            out['picks'].append(dict(id=gid, s=s, mk=m, side=k.side, pick=side+('' if m == 'Moneyline' else f' {k.line:+g}' if m == 'Spread' else f' {k.line:g}'), line=r(k.line), price=r(k.price, 3), fair=r(k.fair, 4), p=r(p, 4), gap=r(k.gap*(ot if tt else om)), g=r(k.gap, 3), x=r(k.gap/M['cut'], 3), tier=0 if k.gap < M['cut'] else 2 if M['on'] else 1 if M['win'] > M['fair'] and M['roi'] > 0 else -1, why=[[a, r(b)] for a, b in dr if b > (.05 if s in UNIT else .15)]))

LOG, LC = D+'log.csv', ['logged','id','sport','game','start','market','side','pick','line','price','p','gap','tier','result','ret']
def log(out):
    """Every pick is written down before the game starts at the price shown, then graded. Nothing is edited later."""
    L = pd.read_csv(LOG, dtype={'id': str}) if os.path.exists(LOG) else pd.DataFrame(columns=LC); have = set(zip(L.id, L.market)); g = {x['id']: x for x in out['games']}
    N = [dict(logged=NOW.isoformat(), id=p['id'], sport=p['s'], game=f"{g[p['id']]['a']} at {g[p['id']]['h']}", start=g[p['id']]['t'], market=p['mk'], side=p['side'], pick=p['pick'], line=p['line'], price=p['price'], p=p['p'], gap=p['gap'], tier=p['tier']) for p in out['picks'] if p['tier'] and (p['id'], p['mk']) not in have]
    if N: L = pd.concat([L, pd.DataFrame(N)], ignore_index=True)[LC] if len(L) else pd.DataFrame(N).reindex(columns=LC)
    L['result'] = L.result.astype(object); L['ret'] = L.ret.astype(float)
    for s, o in L[L.result.isna()].groupby('sport'):
        d = load(s)[0]; d = d[d.hs.notna()].drop_duplicates('gid'); d.index = d.gid.map(str)
        for i, x in o.iterrows():
            k = x.id.split(':', 1)[1]; k = k if k in d.index else k+'.0'
            if k not in d.index: continue
            e = d.loc[k]; v = dict(home=e.hs-e['as'], away=e['as']-e.hs, over=e.hs+e['as'], under=-e.hs-e['as'])[x.side]; n = 0 if x.market == 'Moneyline' else -x.line if x.market == 'Spread' else x.line if x.side == 'over' else -x.line; push = v == n and not (s == 'soccer' and x.market == 'Moneyline')
            L.loc[i, 'result'] = 'push' if push else 'win' if v > n else 'loss'; L.loc[i, 'ret'] = 0. if push else x.price-1 if v > n else -1.
    L.to_csv(LOG, index=False); z = L[L.result.notna()]
    f = lambda t: dict(w=int((t.result == 'win').sum()), l=int((t.result == 'loss').sum()), p=int((t.result == 'push').sum()), units=r(t.ret.sum())); return dict(card=f(z[z.tier == 2]), leans=f(z[z.tier == 1]), passes=f(z[z.tier == -1]), open=int(L.result.isna().sum()), since=None if not len(L) else str(L.logged.min())[:10], recent=z.sort_values('start').tail(25)[['start','sport','game','pick','price','tier','result','ret']].to_dict('records')[::-1])

def main():
    out = dict(at=NOW.isoformat(), odds_at=open(D+'odds_at.txt').read().strip() if os.path.exists(D+'odds_at.txt') else None, sports={}, weights={}, markets={}, teams={}, games=[], picks=[], notes=[]); zs = []
    for s in ALL:
        try: sport(s, out, zs); print(s, len([g for g in out['games'] if g['s'] == s]), 'games', flush=True)
        except Exception as e:
            if '--strict' in sys.argv: raise
            out['notes'].append(f'{ALL[s]} could not be built today.'); print(s, 'FAILED', repr(e), flush=True)
    c = card(pd.concat(zs)); out['card'] = dict(n=len(c), win=r(c.win.mean(), 4), fair=r(c.fair.mean(), 4), roi=r(c.ret.mean(), 4), by=[dict(s=s, mk=m, y=int(y), n=len(g), win=r(g.win.mean(), 4), roi=r(g.ret.mean(), 4)) for (s, m, y), g in c.groupby(['s', 'market', 'season'])])
    out['log'] = log(out); j = json.dumps(out, default=lambda o: o.item() if hasattr(o, 'item') else str(o), separators=(',', ':')).replace('NaN', 'null'); open('board.json', 'w').write(j)
    open('index.html', 'w').write(open('page.html').read().replace('/*BOARD*/null', j.replace('</', '<\\/'))) if os.path.exists('page.html') else None; print(len(out['picks']), 'picks', out['card'])
if __name__ == '__main__': main()
