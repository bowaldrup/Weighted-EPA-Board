# Weighted EPA board

A daily betting board for NFL, college football, NBA, college basketball, NHL, MLB and soccer, built on the weighted EPA idea from [nfelo](https://www.nfeloapp.com/analysis/weighted-EPA-methodology-and-performance/): plays that are mostly luck count less, plays that predict the future count more.

## Setup
1. Settings > Pages > Source: GitHub Actions.
2. Actions > Build board > Run workflow. After that it runs twice a day.

It needs the public Edge-Finder repo, which holds the odds history.

## How it works
- `collect.py` splits each team's scoring into parts. NFL and college football use play-by-play EPA and the article's play types. The NFL also includes the article's exact published formula. Other sports use the closest equivalent (shooting luck, expected goals and finishing, run values, shots on target).
- `model.py` rates every team on every part, adjusted for schedule, then learns each part's weight from how well it predicted later games. A season's weights come only from earlier seasons.
- `price.py` compares projections with the line and only trusts the model as far as past results support.
- `generate.py` builds the page and grades `data/log.csv`. `odds.py` pulls scores and lines.
- `test.py`, `testbets.py`, `testnfl.py` rerun the backtests. `check.py` checks for leaks and grading errors.

## Play, lean, pass
- Play: one of the largest gaps with the book (top fifth) in a market where the model has been right by at least two standard errors.
- Lean: same size gap, in a market that has done well but isn't proven.
- Pass: same size gap, in a market where big gaps have lost.

## What the test found
Weighting beat plain scoring at predicting margins in all seven sports. It did not beat the book. Replaying the card on past seasons won 51.7% of 1,940 bets and lost 1.3% per bet at closing prices. Use the "take it at" price and shop for it.

The model can't see injuries, resting starters, goalies or starting pitchers. Soccer covers the top five European leagues.
