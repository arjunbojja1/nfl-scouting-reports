"""Step 3: follow-up analyses for the final paper.

1. Word-embedding version of the career models (spaCy word vectors).
2. Robustness: does the result change if a "hit" means 1 or 3 seasons started?
3. Topic regressions that control for draft pick and position, with a
   Benjamini-Hochberg correction for testing 10 topics.
4. The same controlled regression for four words from the log-odds results.
5. Weighted log-odds within each of the five largest position groups.

Usage: python extra.py results_drafted.csv results_theta.csv reports.csv extra.json
"""

import json
import re
import sys
import warnings

import numpy as np
import pandas as pd
import spacy
import statsmodels.api as sm
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

drafted = pd.read_csv(sys.argv[1])  # drafted players with outcome labels (from analyze.py)
topic_shares = pd.read_csv(sys.argv[2], index_col=0)  # LDA topic shares, all reports
all_reports = pd.read_csv(sys.argv[3])
output_path = sys.argv[4]
results = {}

# Same stop words and TF-IDF settings as analyze.py.
player_name_tokens = set(
    word.lower()
    for name in all_reports.player_name
    for word in str(name).replace(".", " ").split()
)
stop_words = list(ENGLISH_STOP_WORDS | player_name_tokens)


def make_tfidf():
    return TfidfVectorizer(
        stop_words=stop_words,
        min_df=5,
        max_df=0.5,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )


position_dummies = pd.get_dummies(drafted.pos_group, drop_first=True).astype(float)
baseline_features = pd.concat([drafted[["logpick"]], position_dummies], axis=1).values

# Each report as the average of its 300-dimensional spaCy word vectors.
# Only the word vectors are needed, so the other pipeline parts are turned off.
nlp = spacy.load(
    "en_core_web_md",
    disable=["parser", "ner", "tagger", "lemmatizer", "attribute_ruler"],
)
report_embeddings = np.vstack(
    [doc.vector for doc in nlp.pipe(drafted.text.tolist(), batch_size=64)]
)


def compare_models(outcome, features, seeds=range(5)):
    """Same comparison as evaluate() in analyze.py (baseline, text only, baseline +
    text), but the text features can be "tfidf" or "embeddings"."""
    scores = {"base": [], "text": [], "both": []}
    for seed in seeds:
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        baseline_prob = np.zeros(len(outcome))
        text_score = np.zeros(len(outcome))
        combined_prob = np.zeros(len(outcome))
        for train_idx, test_idx in folds.split(baseline_features, outcome):
            if features == "tfidf":
                tfidf = make_tfidf().fit(drafted.text.iloc[train_idx])
                text_train = tfidf.transform(drafted.text.iloc[train_idx])
                text_test = tfidf.transform(drafted.text.iloc[test_idx])
                text_clf = LogisticRegression(
                    C=1, max_iter=3000, class_weight="balanced"
                )
            else:
                text_train = report_embeddings[train_idx]
                text_test = report_embeddings[test_idx]
                # 300 dense features: standardize them and use a stronger penalty.
                text_clf = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"),
                )
            # Inner CV so each training player's text score comes from a model that
            # never saw that player (see evaluate() in analyze.py).
            train_text_score = cross_val_predict(
                text_clf,
                text_train,
                outcome[train_idx],
                cv=StratifiedKFold(5, shuffle=True, random_state=99),
                method="decision_function",
            )
            text_clf.fit(text_train, outcome[train_idx])
            test_text_score = text_clf.decision_function(text_test)
            text_score[test_idx] = test_text_score
            baseline_prob[test_idx] = (
                LogisticRegression(max_iter=2000, class_weight="balanced")
                .fit(baseline_features[train_idx], outcome[train_idx])
                .predict_proba(baseline_features[test_idx])[:, 1]
            )
            combined_prob[test_idx] = (
                LogisticRegression(max_iter=2000, class_weight="balanced")
                .fit(
                    np.c_[baseline_features[train_idx], train_text_score],
                    outcome[train_idx],
                )
                .predict_proba(np.c_[baseline_features[test_idx], test_text_score])[
                    :, 1
                ]
            )
        scores["base"].append(roc_auc_score(outcome, baseline_prob))
        scores["text"].append(roc_auc_score(outcome, text_score))
        scores["both"].append(roc_auc_score(outcome, combined_prob))
    return {
        name: [round(np.mean(vals), 3), round(np.std(vals), 3)]
        for name, vals in scores.items()
    }


# 1. Word embeddings instead of TF-IDF.
results["emb_hit"] = compare_models(drafted.hit.values, "embeddings")
results["emb_beat"] = compare_models(drafted.beat_slot.values, "embeddings")

# 2. Robustness: a "hit" defined as 1+ or 3+ seasons started (TF-IDF, 3 seeds).
for min_seasons in [1, 3]:
    outcome = (drafted.seasons_started >= min_seasons).astype(int).values
    results[f"thr{min_seasons}"] = {
        "rate": round(outcome.mean(), 3),
        **compare_models(outcome, "tfidf", seeds=range(3)),
    }

# 3. Topic regressions with controls.
topic_names = [
    "Effort and flashes",
    "Line play and blocking",
    "Production and injuries",
    "Ball-carrier skills",
    "Draft projection",
    "Pass-rush development",
    "Special teams and role",
    "Starter outlook and character",
    "Coverage",
    "Box-score stats",
]
topic_shares.index = topic_shares.index.astype(int)
# results_drafted.csv keeps the drafted rows in the same order as reports.csv,
# so the drafted rows' positions in reports.csv line up with the topic shares.
drafted_rows = all_reports.index[all_reports.drafted]
drafted_topic_shares = topic_shares.loc[drafted_rows].values
controls = sm.add_constant(
    pd.concat([drafted[["logpick"]], position_dummies], axis=1).astype(float)
)
for label in ["hit", "beat_slot"]:
    topic_rows = []
    for topic in range(10):
        features = controls.copy()
        # Scale so the coefficient means "per 10 percentage points of the report".
        features["topic"] = drafted_topic_shares[:, topic] * 10
        fit = sm.Logit(drafted[label].values, features).fit(disp=0)
        topic_rows.append(
            [
                topic_names[topic],
                round(fit.params["topic"], 3),
                round(fit.bse["topic"], 3),
                fit.pvalues["topic"],
            ]
        )
    # Testing 10 topics makes a false positive more likely, so adjust the p-values.
    adjusted_p = multipletests([row[3] for row in topic_rows], method="fdr_bh")[1]
    results[f"topic_reg_{label}"] = [
        row[:3] + [round(row[3], 4), round(q, 4)]
        for row, q in zip(topic_rows, adjusted_p)
    ]

# 4. Does a report using the word predict the outcome, given pick and position?
# (These four words were picked after seeing the log-odds results, so this is a
# follow-up check, not an independent test.)
for word in ["upside", "limited", "plug-and-play", "elite"]:
    features = controls.copy()
    features["w"] = (
        drafted.text.str.lower()
        .str.contains(r"\b" + re.escape(word) + r"\b")
        .astype(float)
    )
    for label in ["hit", "beat_slot"]:
        fit = sm.Logit(drafted[label].values, features).fit(disp=0)
        results[f"word_{word}_{label}"] = [
            int(features.w.sum()),  # number of reports with the word
            round(fit.params["w"], 3),
            round(fit.bse["w"], 3),
            round(fit.pvalues["w"], 4),
            round(np.exp(fit.params["w"]), 2),  # odds ratio
        ]

# 5. Weighted log-odds within each of the five largest position groups.
# The prior is still the whole corpus, so every group is compared on the same scale.
word_counter = CountVectorizer(
    stop_words=stop_words, min_df=10, token_pattern=r"(?u)\b[a-z][a-z\-]*[a-z]\b"
)
word_counts = word_counter.fit_transform(drafted.text)
vocab = np.array(word_counter.get_feature_names_out())
prior = np.asarray(word_counts.sum(0)).ravel()
prior_total = prior.sum()
results["within_pos"] = {}
for group in ["DB", "DL", "OL", "WR", "LB"]:
    in_group = (drafted.pos_group == group).values
    group_counts = word_counts[in_group]
    is_hit = drafted.hit.values[in_group] == 1
    hit_counts = np.asarray(group_counts[is_hit].sum(0)).ravel()
    miss_counts = np.asarray(group_counts[~is_hit].sum(0)).ravel()
    hit_total = hit_counts.sum()
    miss_total = miss_counts.sum()
    z_scores = (
        np.log((hit_counts + prior) / (hit_total + prior_total - hit_counts - prior))
        - np.log(
            (miss_counts + prior) / (miss_total + prior_total - miss_counts - prior)
        )
    ) / np.sqrt(1 / (hit_counts + prior) + 1 / (miss_counts + prior))
    order = np.argsort(z_scores)
    results["within_pos"][group] = {
        "n": int(in_group.sum()),
        "hit": [vocab[i] for i in order[::-1][:6]],
        "miss": [vocab[i] for i in order[:6]],
    }

json.dump(results, open(output_path, "w"), indent=1, default=str)
print(json.dumps(results, indent=0, default=str))
