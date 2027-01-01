#!/bin/bash
# Odds history comes from the Edge-Finder repo; then today's scores and lines are refreshed and the play data is rebuilt.
mkdir -p data; O=https://raw.githubusercontent.com/bowaldrup/Edge-Finder/main/data
for s in nba nhl mlb cfb cbb; do for f in $s.csv ${s}_next.csv ${s}_days.txt; do curl -fsSL $O/$f -o data/$f || exit 1; done; done
for f in soccer.csv soccer_next.csv; do curl -fsSL $O/$f -o data/$f || exit 1; done
curl -fsSL https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv -o data/games.csv || exit 1
# if the refresh fails the page says how old the lines are
curl -fsSL 'https://api.github.com/repos/bowaldrup/Edge-Finder/commits?per_page=1&path=data' | python -c "import json,sys;print(json.load(sys.stdin)[0]['commit']['committer']['date'])" > data/odds_at.txt 2>/dev/null || rm -f data/odds_at.txt
if [ "$1" != offline ]; then ok=1; for s in nba nhl mlb cfb cbb soccer; do timeout 12m python odds.py $s || { ok=0; echo "$s lines not refreshed"; }; done; [ $ok = 1 ] && date -u +%Y-%m-%dT%H:%M:%S+00:00 > data/odds_at.txt; fi
for s in nfl cfb nba cbb nhl mlb soccer; do timeout 20m python collect.py $s || echo "$s play data not refreshed"; done
exit 0
