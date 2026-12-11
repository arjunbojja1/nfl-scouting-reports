#!/bin/bash
# Downloads the data and reproduces every number and figure in the paper.
set -e
mkdir -p data out

# Data: ESPN scouting reports and nflverse draft picks.
[ -d data/nfl-draft-data ] || git clone --depth 1 https://github.com/JackLich10/nfl-draft-data.git data/nfl-draft-data
[ -f data/draft_picks.csv ] || curl -sSL -o data/draft_picks.csv https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.csv

python prep.py data out/reports.csv                       # Step 1: clean and join
python analyze.py out/reports.csv out/results.json         # Step 2: main results
python extra.py out/results_drafted.csv out/results_theta.csv out/reports.csv out/extra.json  # Step 3
python figures.py out/results.json out                     # Step 4: figures
python sample_sentences.py out/reports.csv out/sentences_to_label.csv  # Step 5a: labeling sample
python label_agreement.py                                  # Step 5: LLM labeling check
python tuning.py out/reports.csv out/results_drafted.csv out/tuning.json  # Step 6: Appendix A
