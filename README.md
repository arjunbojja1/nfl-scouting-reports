# Does Scouting Report Language Predict NFL Careers?

INST 425 final project (Arjun Bojja, Fall 2026). Links 1,909 ESPN NFL draft scouting reports (2016 to 2021) to NFL career outcomes and tests whether report text predicts careers beyond draft position.

## Data
- ESPN NFL draft prospect data: https://github.com/JackLich10/nfl-draft-data
- nflverse draft picks: https://github.com/nflverse/nflverse-data/releases/download/draft_picks/draft_picks.csv

## Run
```
pip install -r requirements.txt
python -m spacy download en_core_web_md
bash run_all.sh
```

## Files
- `prep.py`: picks the pre-draft text column, strips HTML and bylines, joins to nflverse on draft year and pick
- `analyze.py`: descriptive stats, TF-IDF prediction models, weighted log-odds (Monroe et al., 2008), 10-topic LDA
- `extra.py`: word-embedding models, hit-threshold robustness, controlled regressions with Benjamini-Hochberg correction, within-position log-odds
- `figures.py`: figures used in the paper
- `sample_sentences.py`: draws the 100 sentences for the labeling check (seed 425) and writes the blank labeling sheet
- `label_agreement.py`: agreement between my hand labels and the LLM labels on 100 sampled sentences (percent agreement, Cohen's kappa)
- `tuning.py`: regularization sensitivity, nested CV for C, ridge alpha, and LDA perplexity for 5 to 20 topics (Appendix A)
- `labels/`: `human_labels.csv` (my labels and notes) and `llm_labels.csv` (LLM labels, same codebook)
