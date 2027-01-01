"""Turns public play-by-play and box scores into data/<sport>_parts.csv: one row per team per game.
Each row holds the points scored (pts) plus the "parts" of that performance the model is allowed to weight up or down.
  python collect.py nfl [first_season]     Past seasons are kept once built; the current season is rebuilt every run."""
import sys, os, io, datetime as dt, numpy as np, pandas as pd, fsspec, urllib.request
SDV = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/'
FIRST = dict(nfl=2009, cfb=2014, nba=2013, cbb=2013, nhl=2013, mlb=2015, soccer=2011)

def pq(url, cols):
    for t in range(3):
        try: return pd.read_parquet(fsspec.open(url).open(), columns=cols)
        except FileNotFoundError: raise
        except Exception:
            if t == 2: raise
def wp_curve(wp):
    """The article's bell curve: near +0.5 in toss-up spots, near -0.5 once a game is decided."""
    w = np.minimum(wp, 1-wp); return 1/(1+np.exp(-10*(2*w-.5)))-.5
def s01(x): return pd.to_numeric(x, errors='coerce').fillna(0).to_numpy(float)
def save_names(s, ids, names): pd.DataFrame(dict(id=ids, name=names)).drop_duplicates('id').to_csv(f'data/{s}_names.csv', index=False)
def roll(d, keys, parts): return d.groupby(keys, sort=False)[parts].sum().reset_index()

# ---------- football: the article's own play types, as EPA x feature ----------
def nfl(y):
    c = ['game_id','season','posteam','defteam','epa','wp','qb_scramble','fumble_lost','down','yardline_100','rush_attempt','qb_dropback','incomplete_pass','interception','air_yards','sack','play_type','penalty']
    d = pq(f'https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet', c)
    d = d[d.posteam.notna() & (d.posteam != '') & d.epa.notna()].copy(); e = d.epa.clip(-10, 10).to_numpy(float); fl = s01(d.fumble_lost); sk = s01(d.sack); dn = s01(d.down); yl = s01(d.yardline_100); scr = s01(d.qb_scramble)
    run = (s01(d.rush_attempt) == 1) & (s01(d.qb_dropback) == 0); wp = d.wp.fillna(.5).to_numpy(float)
    depth = 2*(1/(1+np.exp(-.1*d.air_yards.fillna(0).to_numpy(float)+.75))-.5)
    F = dict(epa=1, scramble=(scr == 1) & (fl != 1), stuffed2=(dn == 2) & run & (yl > 20) & (yl < 85) & (scr != 1) & (fl != 1) & (e < 0), incdepth=np.where((s01(d.incomplete_pass) == 1) & (s01(d.interception) != 1), depth, 0),
        fumble=(sk != 1) & (fl == 1), sackfum=(sk == 1) & (fl == 1), int=s01(d.interception) == 1, goalline=(yl < 3) & (dn > 0) & (dn < 4), wp=wp_curve(wp), fg=d.play_type.to_numpy() == 'field_goal', third=(dn == 3) & (e > 0), kicks=d.play_type.isin(['kickoff', 'punt']).to_numpy())
    for k, f in F.items(): d['x_'+k] = e*f
    # the article's own formula and published weights (github.com/greerreNFL/wepa_v2): weights multiply together on each play, offense and defense use different ones
    ep = d.epa.to_numpy(float); W = lambda k, w: 1+w*np.asarray(F[k], float); bell = W('wp', 1.)-1
    d['x_wepa'] = np.clip(ep*W('scramble', 1.15)*W('stuffed2', 1.30)*W('incdepth', -.69)*W('fumble', -.60)*W('int', -.15)*W('goalline', -1.)*(1+.55*bell), -10, 10)-ep
    d['x_dwepa'] = np.clip(ep*.80*W('scramble', 1.17)*W('stuffed2', 1.49)*W('incdepth', -1.)*W('sackfum', -.90)*W('int', -.75)*W('fg', -.85)*W('third', -.45), -10, 10)-ep
    return roll(d.rename(columns=dict(game_id='gid', posteam='team', defteam='opp')), ['gid','season','team','opp'], ['x_'+k for k in F]+['x_wepa','x_dwepa'])
def cfb(y):
    c = ['game_id','year','pos_team','def_pos_team','EPA','wp_before','down','yards_to_goal','rush','pass','completion','sack','int','fumble_vec','turnover','play_type','play_text','kickoff_play','punt_play','fg_inds','home_team','home_team_id','away_team_id','pos_team_score','def_pos_team_score','start_date','week','season_type','neutral_site']
    d = pq(f'{SDV}cfbfastR_cfb_pbp/play_by_play_{y}.parquet', c); d = d[d.pos_team.notna() & d.home_team.notna() & d.EPA.notna()].copy(); e = pd.to_numeric(d.EPA, errors='coerce').fillna(0).clip(-10, 10).to_numpy(float)
    sk, it, dn, yl, ru, pa = (s01(d[k]) for k in ('sack','int','down','yards_to_goal','rush','pass')); lost = d.play_type.fillna('').str.contains('Fumble Recovery \\(Opponent|Fumble Return').to_numpy(); wp = pd.to_numeric(d.wp_before, errors='coerce').fillna(.5).to_numpy(float)
    inc = d.play_type.fillna('').str.contains('Pass Incompletion').to_numpy()
    F = dict(epa=1, stuffed2=(dn == 2) & (ru == 1) & (yl > 20) & (yl < 85) & ~lost & (e < 0), incdepth=inc, fumble=(sk != 1) & lost, sackfum=(sk == 1) & lost, int=it == 1,
        goalline=(yl < 3) & (dn > 0) & (dn < 4) & ((ru == 1) | (pa == 1)), wp=wp_curve(np.clip(wp, 0, 1)), fg=s01(d.fg_inds) == 1, third=(dn == 3) & (e > 0), kicks=(s01(d.kickoff_play) == 1) | (s01(d.punt_play) == 1))
    for k, f in F.items(): d['x_'+k] = e*f
    d['home'] = (d.pos_team == d.home_team).astype(int); d['team'] = np.where(d.home == 1, d.home_team_id, d.away_team_id); d['opp'] = np.where(d.home == 1, d.away_team_id, d.home_team_id)
    hm = d.home == 1; d['hp'] = np.where(hm, d.pos_team_score, d.def_pos_team_score); d['ap'] = np.where(hm, d.def_pos_team_score, d.pos_team_score)
    g = d.groupby('game_id').agg(hp=('hp','max'), ap=('ap','max'), date=('start_date','first'), neutral=('neutral_site','first')); r = roll(d, ['game_id','year','team','opp','home'], ['x_'+k for k in F]).merge(g, left_on='game_id', right_index=True)
    r['pts'] = np.where(r.home == 1, r.hp, r.ap); r['date'] = pd.to_datetime(r.date, utc=True, format='mixed').dt.tz_convert('America/New_York').dt.date.astype(str); r['neutral'] = r.neutral.fillna(False).astype(int)
    save_names('cfb', d.team, d.pos_team)
    return r.rename(columns=dict(game_id='gid', year='season')).drop(columns=['hp','ap'])

# ---------- basketball: points above what an average possession gives, by how they came ----------
def hoops(y, tag, sch):
    c = ['game_id','season','team_id','opponent_team_id','team_home_away','team_score','game_date','field_goals_made','field_goals_attempted','three_point_field_goals_made','three_point_field_goals_attempted','free_throws_made','free_throws_attempted','offensive_rebounds','turnovers','team_abbreviation','season_type','team_short_display_name']
    d = pq(f'{SDV}{tag}_team_boxscores/team_box_{y}.parquet', c); d = d[d.field_goals_attempted.fillna(0) > 20].copy()
    n = lambda k: s01(d[k]); m3, a3, ft, fa, orb, tov = n('three_point_field_goals_made'), n('three_point_field_goals_attempted'), n('free_throws_made'), n('free_throws_attempted'), n('offensive_rebounds'), n('turnovers'); m2, a2 = n('field_goals_made')-m3, n('field_goals_attempted')-a3
    p3, p2, pf = m3.sum()/a3.sum(), m2.sum()/a2.sum(), ft.sum()/fa.sum()
    d['x_hot3'] = 3*(m3-p3*a3); d['x_hot2'] = 2*(m2-p2*a2); d['x_hotft'] = ft-pf*fa; d['x_vol3'] = a3; d['x_ftdrawn'] = pf*fa; d['x_oreb'] = orb; d['x_tov'] = -tov; d['x_poss'] = a2+a3+.44*fa-orb+tov
    d['home'] = (d.team_home_away == 'home').astype(int); d['pts'] = n('team_score')
    save_names('nba' if sch == 'nba' else 'cbb', d.team_id, d.team_short_display_name)
    nt = pq(f'{SDV}{tag}_schedules/{sch}_schedule_{y}.parquet', ['game_id','neutral_site']); nt = set(nt[nt.neutral_site.fillna(False).astype(bool)].game_id.astype(int)); d['neutral'] = d.game_id.astype(int).isin(nt).astype(int)
    return d.rename(columns=dict(game_id='gid', team_id='team', opponent_team_id='opp', game_date='date', team_abbreviation='ab'))[['gid','season','date','team','opp','ab','home','neutral','pts','x_hot3','x_hot2','x_hotft','x_vol3','x_ftdrawn','x_oreb','x_tov','x_poss']]
def nba(y): return hoops(y, 'espn_nba', 'nba')
def cbb(y): return hoops(y, 'espn_mens_college_basketball', 'mbb')

# ---------- hockey: goals split into chance quality and finishing ----------
def nhl(y):
    c = ['game_id','event_type','event_owner_team_id','home_team_id','away_team_id','home_abbr','away_abbr','game_date','period','empty_net','xg','home_win_prob','home_skaters','away_skaters','season_type','home_score','away_score','period_type']
    d = pq(f'{SDV}nhl_pbp_lite/play_by_play_lite_{y}.parquet', c); g = d.groupby('game_id', sort=False).agg(hid=('home_team_id','first'), aid=('away_team_id','first'), h=('home_abbr','first'), a=('away_abbr','first'), date=('game_date','first'), hs=('home_score','max'), as_=('away_score','max'))
    s = d[d.event_type.isin(['GOAL','SHOT','MISSED_SHOT','BLOCKED_SHOT']) & (d.period_type.fillna('') != 'SHOOTOUT') & (d.period_type.fillna('') != 'SO')].copy(); home = (s.event_owner_team_id == s.home_team_id).to_numpy(); xg = s01(s.xg); gl = (s.event_type == 'GOAL').to_numpy(float); en = s.empty_net.fillna(False).astype(bool).to_numpy() & (gl == 1)
    hk, ak = s01(s.home_skaters), s01(s.away_skaters); up = np.where(home, hk > ak, ak > hk) & ~en; w = s.home_win_prob.astype(float).fillna(.5).clip(0, 1).to_numpy()
    s['home'] = home.astype(int); s['x_xg'] = xg*~en; s['x_finish'] = (gl-xg)*~en*~up; s['x_ppxg'] = xg*up; s['x_ppfinish'] = (gl-xg)*up; s['x_empty'] = gl*en; s['x_wp'] = xg*~en*wp_curve(w); P = ['x_xg','x_finish','x_ppxg','x_ppfinish','x_empty','x_wp']
    r = roll(s, ['game_id','home'], P).merge(g, left_on='game_id', right_index=True); hm = r.home == 1
    r['team'], r['opp'] = np.where(hm, r.h, r.a), np.where(hm, r.a, r.h); r['pts'] = np.where(hm, r.hs, r.as_); r['season'] = y
    return r.rename(columns=dict(game_id='gid'))[['gid','season','date','team','opp','home','pts']+P]

# ---------- baseball: runs split into repeatable events and sequencing ----------
RV = dict(single=.47, double=.77, triple=1.05, home_run=1.40, walk=.32, hit_by_pitch=.34, intent_walk=.18)
def mlb(y):
    d = pq(f'{SDV}mlb_pbp/mlb_pbp_{y}.parquet', ['game_pk','inning','half_inning','event_type','away_score','home_score','game_type']); d = d[d.game_type.isin(['R','F','D','L','W'])].copy()
    sc = pq(f'{SDV}mlb_schedules/mlb_schedule_{y}.parquet', ['game_pk','game_date','home_team_name','away_team_name','home_score','away_score','abstract_state','game_number']).drop_duplicates('game_pk', keep='last'); sc = sc[sc.home_score.notna()]
    h = d.half_inning.str.lower().str.startswith('b').to_numpy(); ev = d.event_type.fillna(''); is_ = lambda *k: ev.isin(k).to_numpy(float); d['home'] = h.astype(int); out = (~ev.isin(list(RV))).to_numpy(float); k = is_('strikeout', 'strikeout_double_play')
    d['x_events'] = ev.map(RV).fillna(0).to_numpy()-.26*out; d['x_hr'] = 1.40*is_('home_run'); d['x_bb'] = .32*is_('walk', 'hit_by_pitch'); d['x_k'] = -.27*k; d['x_hits'] = .47*is_('single')+.77*is_('double')+1.05*is_('triple'); gap = (d.home_score-d.away_score).abs().to_numpy()
    d['x_blowout'] = d.x_events*(gap >= 6); P = ['x_events','x_hr','x_bb','x_k','x_hits','x_blowout']
    r = roll(d, ['game_pk','home'], P).merge(sc, on='game_pk'); hm = r.home == 1; r['team'], r['opp'] = np.where(hm, r.home_team_name, r.away_team_name), np.where(hm, r.away_team_name, r.home_team_name); r['pts'] = np.where(hm, r.home_score, r.away_score); r['season'] = y
    return r.rename(columns=dict(game_pk='gid', game_date='date'))[['gid','season','date','team','opp','home','pts','game_number']+P]

# ---------- soccer: goals split into shots and finishing ----------
LG = dict(E0='premier-league', SP1='la-liga', D1='bundesliga', I1='serie-a', F1='ligue-1')
def soccer(y):
    R = []
    for c, n in LG.items():
        u = f'https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/{n}/season-{(y-1)%100:02d}{y%100:02d}.csv'
        with urllib.request.urlopen(u, timeout=60) as r: d = pd.read_csv(io.StringIO(r.read().decode('utf-8-sig')))
        d = d[d.HST.notna() & d.FTHG.notna()]; d['date'] = pd.to_datetime(d.Date, format='mixed', dayfirst=False).dt.date.astype(str)
        for H, (t, o, g, s, st, k, red) in ((1, ('HomeTeam','AwayTeam','FTHG','HS','HST','HC','AR')), (0, ('AwayTeam','HomeTeam','FTAG','AS','AST','AC','HR'))):
            x = pd.DataFrame(dict(gid=c+d.date+d.HomeTeam, season=y, date=d.date, team=c+' '+d[t], opp=c+' '+d[o], home=H, pts=d[g], x_sot=.3*d[st], x_miss=.05*(d[s]-d[st]), x_corner=.05*d[k], x_red=d[red])); R.append(x)
    return pd.concat(R)

def season_now(s):
    t = dt.date.today(); return t.year if s == 'mlb' else t.year-(t.month < 8) if s in ('nfl', 'cfb') else t.year+(t.month >= 8)
def main(s, first=None):
    f = f'data/{s}_parts.csv'; old = pd.read_csv(f, low_memory=False) if os.path.exists(f) else None; last = season_now(s); out = []
    for y in range(int(first or FIRST[s]), last+1):
        if old is not None and y < last-(dt.date.today().month in (1, 2, 8, 9, 10)) and (old.season == y).any(): out.append(old[old.season == y]); continue
        try: r = globals()[s](y); print(s, y, len(r), flush=True); out.append(r)
        except Exception as e:
            print(s, y, 'skipped:', repr(e)[:120], flush=True)
            if old is not None and (old.season == y).any(): out.append(old[old.season == y])
    d = pd.concat(out, ignore_index=True)
    for c in d.columns:
        if c.startswith('x_'): d[c] = d[c].astype(float).round(3)
    d.to_csv(f, index=False)
if __name__ == '__main__': main(*sys.argv[1:])
