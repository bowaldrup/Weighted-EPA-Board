"""WEPA for every sport. Method, after Robby Greer's weighted EPA (nfeloapp.com):
 1. Split each team's scoring into parts (football: EPA by play type; other sports: the closest equivalent).
 2. Rate every team on every part, offense and defense separately, adjusted for opponents, recent games counting more.
 3. Learn a weight for each part from how well it predicted the NEXT games in earlier seasons. Lucky parts shrink, repeatable parts grow.
Every projection uses only games finished on earlier days and weights learned only from earlier seasons."""
import numpy as np, pandas as pd
from scipy.stats import norm, poisson
D = 'data/'
# half = days for a game to lose half its weight, carry = memory kept between seasons, ridge = pull toward average
P = dict(nfl=dict(half=160, carry=.55, ridge=2.5), cfb=dict(half=160, carry=.6, ridge=1.2), nba=dict(half=60, carry=.5, ridge=3), cbb=dict(half=70, carry=.5, ridge=1.5),
         nhl=dict(half=110, carry=.6, ridge=12), mlb=dict(half=120, carry=.6, ridge=20), soccer=dict(half=240, carry=.8, ridge=6))
NHL = dict(TBL='TB', LAK='LA', NJD='NJ', SJS='SJ', PHX='ARI')
MLB = {'Arizona Diamondbacks':'ARI','Athletics':'ATH','Oakland Athletics':'ATH','Atlanta Braves':'ATL','Baltimore Orioles':'BAL','Boston Red Sox':'BOS','Chicago Cubs':'CHC','Chicago White Sox':'CHW','Cincinnati Reds':'CIN','Cleveland Guardians':'CLE','Cleveland Indians':'CLE','Colorado Rockies':'COL','Detroit Tigers':'DET','Houston Astros':'HOU','Kansas City Royals':'KC','Los Angeles Angels':'LAA','Los Angeles Dodgers':'LAD','Miami Marlins':'MIA','Milwaukee Brewers':'MIL','Minnesota Twins':'MIN','New York Mets':'NYM','New York Yankees':'NYY','Philadelphia Phillies':'PHI','Pittsburgh Pirates':'PIT','San Diego Padres':'SD','San Francisco Giants':'SF','Seattle Mariners':'SEA','St. Louis Cardinals':'STL','Tampa Bay Rays':'TB','Texas Rangers':'TEX','Toronto Blue Jays':'TOR','Washington Nationals':'WSH'}
ODDS = ['line','h_sp','a_sp','h_ml','a_ml','tl','ov','un']

def dec(o):
    o = np.asarray(pd.to_numeric(o, errors='coerce'), float); return np.where(o > 0, 1+o/100, 1+100/np.abs(np.where(o == 0, np.nan, o)))
def novig(a, b): x, y = 1/a, 1/b; return x/(x+y)
def lg(p): p = np.clip(p, .001, .999); return np.log(p/(1-p))
def sg(x): return 1/(1+np.exp(-x))

def load(s):
    """One row per game: teams, score, pre-game odds, and both teams' parts (h_x_*, a_x_*). Games without a score are upcoming."""
    p = pd.read_csv(f'{D}{s}_parts.csv', low_memory=False); X = [c for c in p if c.startswith('x_')]
    if s == 'nfl':
        g = pd.read_csv(D+'games.csv', low_memory=False); g = g[g.season >= p.season.min()]
        d = pd.DataFrame(dict(gid=g.game_id, date=g.gameday, start=(pd.to_datetime(g.gameday+' '+g.gametime.fillna('13:00')).dt.tz_localize('America/New_York').dt.tz_convert('UTC')).astype(str), season=g.season, neutral=(g.location == 'Neutral').astype(int), home=g.home_team, away=g.away_team, hs=g.home_score, **{'as': g.away_score},
            line=g.spread_line, h_sp=g.home_spread_odds.fillna(-110), a_sp=g.away_spread_odds.fillna(-110), h_ml=g.home_moneyline, a_ml=g.away_moneyline, tl=g.total_line, ov=g.over_odds.fillna(-110), un=g.under_odds.fillna(-110)))
        mv = dict(OAK='LV', SD='LAC', STL='LA'); d['k'] = d.gid; d['ht'], d['at'] = d.home.replace(mv), d.away.replace(mv)
    else:
        o = pd.concat([pd.read_csv(f'{D}{s}.csv', low_memory=False), pd.read_csv(f'{D}{s}_next.csv', low_memory=False)], ignore_index=True)
        if s == 'soccer':
            o = o[o.league.isin(['E0','SP1','D1','I1','F1'])].copy(); o['gid'] = o.league+o.date+o.home.str.split(' ', n=1).str[1]; o['neutral'] = 0; o = o.rename(columns=dict(o_h='h_ml', o_a='a_ml')); o['tl'] = 2.5
        else: o = o.sort_values('hs', na_position='last').drop_duplicates('id'); o['gid'] = o.id
        o['post'] = o.get('post', 0)
        if s in ('nhl', 'mlb'):
            p['team'], p['opp'] = (p[c].replace(NHL if s == 'nhl' else MLB) for c in ('team', 'opp')); o[['home', 'away']] = o[['home', 'away']].replace({'OAK': 'ATH', 'UTAH': 'UTA'}); o['ht'], o['at'] = o.home, o.away
            p = p[~p.team.isin(['USA', 'CAN', 'FIN', 'SWE'])]; o = o[~o.home.isin(['USA', 'CAN', 'FIN', 'SWE', 'AL', 'NL'])]
            h = p[p.home == 1].copy(); h['n'] = h.sort_values('gid').groupby(['date', 'team', 'opp']).cumcount(); o = o.sort_values('start'); o['n'] = o.groupby(['date', 'home', 'away']).cumcount()
            o = o.merge(h[['date','team','opp','n','gid']].rename(columns=dict(gid='k', team='home', opp='away')), on=['date','home','away','n'], how='left')
        elif s == 'soccer': o['ht'], o['at'] = o.home, o.away; o['k'] = o.gid
        else:       # ESPN names -> team ids: take the id each abbreviation is paired with most often
            a = p[p.home == 1][['gid','team','opp']].merge(o[['gid','home','away']], on='gid'); m = pd.concat([a[['home','team']].set_axis(['ab','id'], axis=1), a[['away','opp']].set_axis(['ab','id'], axis=1)]).groupby('ab').id.agg(lambda x: x.mode()[0])
            o['ht'], o['at'] = o.home.map(m), o.away.map(m); o['k'] = o.gid; o = o[o.ht.notna() & o['at'].notna()]
        h = p[p.home == 1]; h = h[~h.gid.isin(set(o.k.dropna()))]      # older games, before the odds history starts
        old = pd.DataFrame(dict(gid=h.gid, k=h.gid, date=h.date, season=h.season, neutral=h.get('neutral', 0), ht=h.team, at=h.opp, home=h.team, away=h.opp))
        sc = p.drop_duplicates(['gid', 'team']).set_index(['gid', 'team']).pts; old['hs'] = sc.reindex(list(zip(old.k, old.ht))).to_numpy(); old['as'] = sc.reindex(list(zip(old.k, old['at']))).to_numpy(); old = old[old.hs.notna() & old['as'].notna() & (old.hs+old['as'] > 0)]
        d = pd.concat([old, o], ignore_index=True)
    q = p.drop_duplicates(['gid', 'team']).set_index(['gid', 'team'])[X]
    for side, t in (('h_', 'ht'), ('a_', 'at')):
        z = q.reindex(list(zip(d.k, d[t]))).to_numpy(float)
        for j, c in enumerate(X): d[side+c] = z[:, j]
    d = d[d.date.notna()].copy(); d['date'] = pd.to_datetime(d.date); d = d.sort_values('date', kind='stable').reset_index(drop=True)
    for c in ODDS+['hs', 'as']: d[c] = d.get(c, pd.Series(np.nan, d.index)); d[c] = pd.to_numeric(d[c], errors='coerce')
    for c in ('h_sp','a_sp','h_ml','a_ml','ov','un'):
        if s != 'soccer': d[c] = dec(d[c])
    if s in ('cfb', 'cbb'):             # teams that only show up as somebody's tune-up opponent share one rating
        n = pd.concat([d[['season', x]].set_axis(['y', 't'], axis=1) for x in ('ht', 'at')]); n = n.groupby(['t', 'y']).size().groupby('t').max(); small = set(n[n < (6 if s == 'cfb' else 12)].index)
        d['hk'], d['ak'] = d.ht.where(~d.ht.isin(small), -1), d['at'].where(~d['at'].isin(small), -1)
        d = d[~((d.hk == -1) & (d.ak == -1))].reset_index(drop=True)
    else: d['hk'], d['ak'] = d.ht, d['at']
    ids = {t: i for i, t in enumerate(sorted(set(d.hk) | set(d.ak), key=str))}; d['hi'], d['ai'] = d.hk.map(ids), d.ak.map(ids)
    return d, X

def rate(d, X, p):
    """Walks day by day. Returns each game's pre-game opponent-adjusted ratings: offense and defense for both teams on every part."""
    n = len(set(d.hi) | set(d.ai)); m = 2*n+2; K = len(X)+1; A = np.zeros((m, m)); B = np.zeros((m, K)); done = d.hs.notna().to_numpy()
    YH = np.c_[d.hs, d[['h_'+c for c in X]]]; YA = np.c_[d['as'], d[['a_'+c for c in X]]]; ok = done & np.isfinite(YH).all(1) & np.isfinite(YA).all(1)
    mu0 = np.r_[YH[ok][:400], YA[ok][:400]].mean(0); r = np.full(m, float(p['ridge'])); r[-2] = .5; r[-1] = 20; H, V, N = d.hi.to_numpy(), d.ai.to_numpy(), d.neutral.fillna(0).to_numpy(int); S = d.season.to_numpy(); days = d.date.to_numpy('datetime64[D]')
    O = np.full((len(d), 4, K), np.nan); G = np.zeros(n); seen = np.zeros(len(d)); last = season = None
    for day in np.unique(days):
        ix = np.where(days == day)[0]
        if season is not None and S[ix[0]] > season: A *= p['carry']**2; B *= p['carry']**2; G[:] = 0
        season = S[ix[0]] if season is None else max(season, S[ix[0]])
        if last is not None: f = .5**((day-last).astype(int)/p['half']); A *= f; B *= f
        last = day; b = B.copy(); b[-2] += .5*mu0; x = np.linalg.solve(A+np.diag(r), b)
        O[ix, 0], O[ix, 1], O[ix, 2], O[ix, 3] = x[H[ix]], x[n+H[ix]], x[V[ix]], x[n+V[ix]]; seen[ix] = np.minimum(G[H[ix]], G[V[ix]])
        for i in ix[ok[ix]]:
            for o, q, e, y in ((H[i], n+V[i], 0 if N[i] else 1, YH[i]), (V[i], n+H[i], 0 if N[i] else -1, YA[i])):
                j = np.array([o, q, m-2, m-1]); w = np.array([1., 1, 1, e]); A[np.ix_(j, j)] += np.outer(w, w); B[j] += np.outer(w, y)
            G[H[i]] += 1; G[V[i]] += 1
    return O, seen, x, n, ids_last(d, n)
def ids_last(d, n):
    nm = {}
    for t, l in zip(np.r_[d.hi, d.ai], np.r_[d.home.astype(str), d.away.astype(str)]): nm[int(t)] = l
    return nm

def feats(O, neutral):
    """Margin inputs: offense edge and defense edge on each part. Total inputs: both offenses plus both defenses."""
    ho, hd, ao, ad = (O[:, j] for j in range(4)); hf = 1-np.nan_to_num(neutral)
    return np.c_[ho-ao, ad-hd, hf], np.c_[ho+ao, ad+hd]
def fit(F, y, K, lam, cen=False, free=True):
    """Ridge pulled toward 'plain points, every part weighted 1x'. Parts only move off 1x if earlier seasons say so."""
    c = y.mean() if cen else 0.; fm = F.mean(0) if cen else np.zeros(F.shape[1]); Z = F-fm; raw = Z[:, 0]+Z[:, K]; base = [raw]+([Z[:, -1]] if Z.shape[1] > 2*K else []); a = np.linalg.lstsq(np.stack(base, 1), y-c, rcond=None)[0]
    b0 = np.zeros(F.shape[1]); b0[0] = b0[K] = a[0]
    if len(a) > 1: b0[-1] = a[1]
    if not free: return b0, c-fm@b0, a[0]
    sd = Z.std(0)+1e-9; W = Z/sd; pen = np.full(F.shape[1], lam*len(y)); 
    if len(a) > 1: sd[-1] = 1; W[:, -1] = Z[:, -1]; pen[-1] = 0
    b = b0+np.linalg.solve(W.T@W+np.diag(pen)+1e-9*np.eye(len(pen)), W.T@(y-c-Z@b0))/sd
    return b, c-fm@b, a[0]

LAM = (.003, .01, .03, .1, .3, 1., 3.)
def project(s, back=8, verbose=False):
    """Adds cm/ct (weighted projection of margin and total) and bm/bt (same model with no reweighting) to every game."""
    d, X = load(s); O, seen, x, n, nm = rate(d, X, P[s]); K = len(X)+1; d['seen'] = seen; Fm, Ft = feats(O, d.neutral.to_numpy(float)); mar, tot = (d.hs-d['as']).to_numpy(float), (d.hs+d['as']).to_numpy(float); S = d.season.to_numpy(); need = 3 if s in ('nfl', 'cfb') else 8
    for c in ('cm', 'ct', 'bm', 'bt'): d[c] = np.nan
    W = {}; seas = sorted(set(S)); use = np.isfinite(mar) & (seen >= need)
    for i, y in enumerate(seas):
        if i < 3: continue
        te = S == y
        for F, t, c, b, cen in ((Fm, mar, 'cm', 'bm', False), (Ft, tot, 'ct', 'bt', True)):
            tr = use & (S < y) & (S >= y-back); inn = tr & (S < y-2); val = tr & (S >= y-2); best = LAM[-1]
            if inn.sum() > 200: best = min(LAM, key=lambda l: (lambda q: ((t[val]-F[val]@q[0]-q[1])**2).mean())(fit(F[inn], t[inn], K, l, cen)))      # how hard to hold weights at 1x, tuned inside the past
            w, k, a = fit(F[tr], t[tr], K, best, cen); d.loc[te, c] = F[te]@w+k; w0, k0, _ = fit(F[tr], t[tr], K, 1, cen, free=False); d.loc[te, b] = F[te]@w0+k0; W[y, c] = (w, k, a, best)
    return d, X, W, O, dict(x=x, n=n, names=nm)

K13 = np.arange(13)
def market(d, s, sm, st):
    """The book's own margin and total with the price folded in."""
    if s == 'soccer':
        po = novig(d.ov, d.un).clip(.12, .92); ts = np.linspace(.8, 6, 400); t = np.interp(po, 1-poisson.cdf(2, ts), ts); q = 1/d[['h_ml', 'o_d', 'a_ml']]; q = q.div(q.sum(axis=1), axis=0); return norm.ppf(np.clip(q.h_ml+q.o_d/2, .01, .99))*np.sqrt(t), t
    t = d.tl+st*norm.ppf(novig(d.ov, d.un).clip(.2, .8))
    return (sm*norm.ppf(novig(d.h_ml, d.a_ml).clip(.03, .97)) if s in ('nhl', 'mlb') else d.line+sm*norm.ppf(novig(d.h_sp, d.a_sp).clip(.2, .8))), t
def add_market(d, s):
    mar, tot = d.hs-d['as'], d.hs+d['as']; sm, st = mar.std(), tot.std()
    for _ in range(3): d['mm'], d['mt'] = market(d, s, sm, st); sm, st = (mar-d.mm).std(), (tot-d.mt).std()
    return sm, st
