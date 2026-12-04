#!/bin/bash
# Downloads the data and reproduces every number and figure in the paper.
set -e
mkdir -p data out
[ -d data/nfl-draft-data ] || git clone --depth 1 https://github.com/JackLich10/nfl-draft-data.git data/nfl-draft-data
[ -f data/draft_picks.csv ] || curl -sSL -o data/draft_picks.csv https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.csv
python prep.py data out/reports.csv
python analyze.py out/reports.csv out/results.json
python extra.py out/results_drafted.csv out/results_theta.csv out/reports.csv out/extra.json
python figures.py out/results.json out
