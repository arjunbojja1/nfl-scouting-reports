"""Step 2: main analysis.

Descriptive stats, prediction models with TF-IDF features (RQ1), weighted
log-odds word comparisons (RQ2), position-group results (RQ3), and the 10-topic
LDA model.

Usage: python analyze.py reports.csv results.json
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_ind
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

warnings.filterwarnings("ignore")

results = {}
all_reports = pd.read_csv(sys.argv[1])
output_path = sys.argv[2]

# ---------- Outcome labels (drafted players only) ----------
drafted = all_reports[all_reports.drafted].copy()
# Players with no nflverse value never started or played, so missing means 0.
drafted["seasons_started"] = drafted.seasons_started.fillna(0)
drafted["w_av"] = drafted.w_av.fillna(0)
# "Hit" = started at least two seasons.
drafted["hit"] = (drafted.seasons_started >= 2).astype(int)
drafted["logpick"] = np.log(drafted.overall)

# "Beat slot" = more career value (AV) than expected for where he was picked.
# Expected AV comes from a regression on log(pick) plus draft-year dummies (older
# classes have had more seasons to build up AV). A positive residual beats the slot.
slot_features = pd.get_dummies(
    drafted[["logpick", "draft_year"]].astype({"draft_year": str}), drop_first=True
).astype(float)
slot_model = LinearRegression().fit(slot_features, drafted.w_av)
drafted["av_resid"] = drafted.w_av - slot_model.predict(slot_features)
drafted["beat_slot"] = (drafted.av_resid > 0).astype(int)

# Remove every token from every player's name so the models can't memorize players.
player_name_tokens = set(
    word.lower()
    for name in all_reports.player_name
    for word in str(name).replace(".", " ").split()
)
stop_words = list(ENGLISH_STOP_WORDS | player_name_tokens)

# ---------- Descriptive stats ----------
results["n_reports"] = len(all_reports)
results["n_byline"] = int(all_reports.author.notna().sum())
results["authors"] = all_reports.author.value_counts().to_dict()
results["n_drafted"] = int(all_reports.drafted.sum())
results["n_undrafted"] = int((~all_reports.drafted).sum())
results["words_mean"] = round(all_reports.n_words.mean(), 1)
results["words_median"] = int(all_reports.n_words.median())
results["total_words"] = int(all_reports.n_words.sum())
results["by_year"] = (
    all_reports.groupby("draft_year")
    .agg(
        reports=("text", "size"), drafted=("drafted", "sum"), words=("n_words", "mean")
    )
    .round(1)
    .reset_index()
    .to_dict("records")
)
results["by_pos"] = (
    drafted.groupby("pos_group")
    .agg(n=("hit", "size"), hit_rate=("hit", "mean"), avg_pick=("overall", "mean"))
    .round(2)
    .reset_index()
    .to_dict("records")
)
results["hit_rate"] = round(drafted.hit.mean(), 3)
results["beat_slot_rate"] = round(drafted.beat_slot.mean(), 3)
results["hit_by_round"] = drafted.groupby("round").hit.mean().round(3).to_dict()


def make_tfidf():
    """TF-IDF settings used everywhere: unigrams + bigrams, terms in 5+ reports
    and no more than half of them, sublinear term frequency."""
    return TfidfVectorizer(
        stop_words=stop_words,
        min_df=5,
        max_df=0.5,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )


# ---------- RQ1a: does the text predict draft position? ----------
# Ridge regression from TF-IDF to log(pick). The vectorizer is refit inside each
# fold so the test reports never affect the vocabulary.
pick_folds = KFold(5, shuffle=True, random_state=0)
predicted_logpick = np.zeros(len(drafted))
for train_idx, test_idx in pick_folds.split(drafted):
    tfidf = make_tfidf().fit(drafted.text.iloc[train_idx])
    ridge = Ridge(alpha=1.0).fit(
        tfidf.transform(drafted.text.iloc[train_idx]), drafted.logpick.iloc[train_idx]
    )
    predicted_logpick[test_idx] = ridge.predict(
        tfidf.transform(drafted.text.iloc[test_idx])
    )
results["rq1_text_spearman_pick"] = round(
    spearmanr(predicted_logpick, drafted.overall).correlation, 3
)
# For comparison: how well ESPN's own numeric grade tracks draft position.
has_grade = drafted.dropna(subset=["grade"])
results["rq1_espn_grade_spearman_pick"] = round(
    spearmanr(has_grade.grade, has_grade.overall).correlation, 3
)
results["n_with_grade"] = len(has_grade)

# Drafted vs. undrafted, using all 1,909 reports.
is_drafted = all_reports.drafted.astype(int)
drafted_folds = StratifiedKFold(5, shuffle=True, random_state=0)
drafted_prob = np.zeros(len(all_reports))
for train_idx, test_idx in drafted_folds.split(all_reports, is_drafted):
    tfidf = make_tfidf().fit(all_reports.text.iloc[train_idx])
    drafted_clf = LogisticRegression(C=2, max_iter=2000).fit(
        tfidf.transform(all_reports.text.iloc[train_idx]), is_drafted.iloc[train_idx]
    )
    drafted_prob[test_idx] = drafted_clf.predict_proba(
        tfidf.transform(all_reports.text.iloc[test_idx])
    )[:, 1]
results["rq1_drafted_auc"] = round(roc_auc_score(is_drafted, drafted_prob), 3)

# ---------- RQ1b: career outcomes, baseline vs. baseline + text ----------
# Baseline features: log(pick) and position-group dummies.
position_dummies = pd.get_dummies(drafted.pos_group, drop_first=True).astype(float)
baseline_features = pd.concat([drafted[["logpick"]], position_dummies], axis=1).values


def evaluate(label, seeds=(0, 1, 2, 3, 4)):
    """Compare three models for one outcome label with 5-fold CV, repeated once per
    seed: baseline only, text only, and baseline + text score.

    Returns the mean and SD (across seeds) of AUC, plus F1 and accuracy."""
    outcome = drafted[label].values
    scores = {
        "base": [],
        "text": [],
        "both": [],
        "f1_base": [],
        "f1_both": [],
        "acc_base": [],
        "acc_both": [],
    }
    for seed in seeds:
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        baseline_prob = np.zeros(len(drafted))
        text_score = np.zeros(len(drafted))
        combined_prob = np.zeros(len(drafted))
        for train_idx, test_idx in folds.split(baseline_features, outcome):
            tfidf = make_tfidf().fit(drafted.text.iloc[train_idx])
            text_train = tfidf.transform(drafted.text.iloc[train_idx])
            text_test = tfidf.transform(drafted.text.iloc[test_idx])
            text_clf = LogisticRegression(C=1, max_iter=3000, class_weight="balanced")

            # The combined model needs a text score for every TRAINING player too.
            # If I used the text model's score on players it was trained on, that
            # score would look better than it really is. So the training scores come
            # from an inner 5-fold CV: each player's score is from a text model that
            # never saw that player.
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

            # Baseline: pick + position only.
            baseline_clf = LogisticRegression(
                max_iter=2000, class_weight="balanced"
            ).fit(baseline_features[train_idx], outcome[train_idx])
            baseline_prob[test_idx] = baseline_clf.predict_proba(
                baseline_features[test_idx]
            )[:, 1]

            # Combined: pick + position + the text score as one extra feature.
            combined_clf = LogisticRegression(
                max_iter=2000, class_weight="balanced"
            ).fit(
                np.c_[baseline_features[train_idx], train_text_score],
                outcome[train_idx],
            )
            combined_prob[test_idx] = combined_clf.predict_proba(
                np.c_[baseline_features[test_idx], test_text_score]
            )[:, 1]
        scores["base"].append(roc_auc_score(outcome, baseline_prob))
        scores["text"].append(roc_auc_score(outcome, text_score))
        scores["both"].append(roc_auc_score(outcome, combined_prob))
        scores["f1_base"].append(f1_score(outcome, baseline_prob > 0.5))
        scores["f1_both"].append(f1_score(outcome, combined_prob > 0.5))
        scores["acc_base"].append(accuracy_score(outcome, baseline_prob > 0.5))
        scores["acc_both"].append(accuracy_score(outcome, combined_prob > 0.5))
    return {
        name: [round(np.mean(vals), 3), round(np.std(vals), 3)]
        for name, vals in scores.items()
    }


results["rq1_hit"] = evaluate("hit")
results["rq1_beat_slot"] = evaluate("beat_slot")

# ---------- RQ3: baseline vs. combined AUC within each position group ----------
# One 5-fold run over all drafted players, then AUC computed separately per group.
# (Here the inner CV is a plain 5-fold split.)
hit = drafted.hit.values
position_folds = StratifiedKFold(5, shuffle=True, random_state=0)
baseline_prob = np.zeros(len(drafted))
combined_prob = np.zeros(len(drafted))
for train_idx, test_idx in position_folds.split(baseline_features, hit):
    tfidf = make_tfidf().fit(drafted.text.iloc[train_idx])
    text_train = tfidf.transform(drafted.text.iloc[train_idx])
    text_test = tfidf.transform(drafted.text.iloc[test_idx])
    text_clf = LogisticRegression(C=1, max_iter=3000, class_weight="balanced")
    train_text_score = cross_val_predict(
        text_clf, text_train, hit[train_idx], cv=5, method="decision_function"
    )
    text_clf.fit(text_train, hit[train_idx])
    baseline_prob[test_idx] = (
        LogisticRegression(max_iter=2000, class_weight="balanced")
        .fit(baseline_features[train_idx], hit[train_idx])
        .predict_proba(baseline_features[test_idx])[:, 1]
    )
    combined_prob[test_idx] = (
        LogisticRegression(max_iter=2000, class_weight="balanced")
        .fit(np.c_[baseline_features[train_idx], train_text_score], hit[train_idx])
        .predict_proba(
            np.c_[baseline_features[test_idx], text_clf.decision_function(text_test)]
        )[:, 1]
    )
results["rq3_pos_auc"] = {}
for group_name, group_rows in drafted.groupby("pos_group"):
    row_positions = drafted.index.get_indexer(group_rows.index)
    # Skip tiny groups and groups where everyone has the same outcome.
    if len(group_rows) >= 60 and 0 < group_rows.hit.mean() < 1:
        results["rq3_pos_auc"][group_name] = [
            len(group_rows),
            round(roc_auc_score(hit[row_positions], baseline_prob[row_positions]), 3),
            round(roc_auc_score(hit[row_positions], combined_prob[row_positions]), 3),
        ]

# ---------- RQ2: weighted log-odds (Monroe et al., 2008) ----------
word_counter = CountVectorizer(
    stop_words=stop_words,
    min_df=10,
    token_pattern=r"(?u)\b[a-z][a-z\-]*[a-z]\b",
    lowercase=True,
)
word_counts = word_counter.fit_transform(drafted.text)
vocab = np.array(word_counter.get_feature_names_out())


def weighted_log_odds(group_mask):
    """z-score for each word: how much more often it appears in the group than in
    everyone else. The prior is each word's count in the whole corpus, which keeps
    rare words from getting extreme scores from just a few uses."""
    group_counts = np.asarray(word_counts[group_mask].sum(0)).ravel()
    other_counts = np.asarray(word_counts[~group_mask].sum(0)).ravel()
    prior = np.asarray(word_counts.sum(0)).ravel()
    prior_total = prior.sum()
    group_total = group_counts.sum()
    other_total = other_counts.sum()
    log_odds_diff = np.log(
        (group_counts + prior) / (group_total + prior_total - group_counts - prior)
    ) - np.log(
        (other_counts + prior) / (other_total + prior_total - other_counts - prior)
    )
    variance = 1 / (group_counts + prior) + 1 / (other_counts + prior)
    return log_odds_diff / np.sqrt(variance)


for label in ["hit", "beat_slot"]:
    z_scores = weighted_log_odds(drafted[label].values == 1)
    order = np.argsort(z_scores)
    results[f"rq2_{label}_top"] = [
        (vocab[i], round(z_scores[i], 2)) for i in order[::-1][:15]
    ]
    results[f"rq2_{label}_bottom"] = [
        (vocab[i], round(z_scores[i], 2)) for i in order[:15]
    ]

# ---------- Topics: 10-topic LDA on all 1,909 reports ----------
topic_counter = CountVectorizer(
    stop_words=stop_words,
    min_df=10,
    max_df=0.4,
    token_pattern=r"(?u)\b[a-z][a-z\-]*[a-z]\b",
)
topic_counts = topic_counter.fit_transform(all_reports.text)
topic_vocab = np.array(topic_counter.get_feature_names_out())
lda = LatentDirichletAllocation(
    n_components=10, random_state=0, learning_method="batch", max_iter=50
).fit(topic_counts)
topic_shares = lda.transform(topic_counts)  # each report's share of each topic
results["topics"] = [
    list(topic_vocab[np.argsort(-topic_weights)[:10]])
    for topic_weights in lda.components_
]
topic_shares_df = pd.DataFrame(topic_shares, index=all_reports.index)
drafted_topic_shares = topic_shares_df.loc[drafted.index]

# Simple comparison (no controls): average topic share for hits vs. misses.
# The controlled version of this test is in extra.py.
results["topic_hit_diff"] = []
for topic in range(10):
    hit_shares = drafted_topic_shares[topic][drafted.hit == 1]
    miss_shares = drafted_topic_shares[topic][drafted.hit == 0]
    hit_test = ttest_ind(hit_shares, miss_shares)
    beat_shares = drafted_topic_shares[topic][drafted.beat_slot == 1]
    not_beat_shares = drafted_topic_shares[topic][drafted.beat_slot == 0]
    beat_test = ttest_ind(beat_shares, not_beat_shares)
    results["topic_hit_diff"].append(
        [
            topic,
            round(hit_shares.mean(), 3),
            round(miss_shares.mean(), 3),
            round(hit_test.pvalue, 4),
            round(beat_shares.mean() - not_beat_shares.mean(), 3),
            round(beat_test.pvalue, 4),
        ]
    )
# Most common topic for each position group (used to label the topics).
results["topic_pos_top"] = {
    group: int(
        np.argmax(
            topic_shares_df.loc[
                all_reports[all_reports.pos_group == group].index
            ].mean().values
        )
    )
    for group in ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB"]
}

json.dump(results, open(output_path, "w"), indent=1, default=str)
drafted.to_csv(output_path.replace(".json", "_drafted.csv"), index=False)
topic_shares_df.to_csv(output_path.replace(".json", "_theta.csv"))
print(json.dumps(results, indent=1, default=str)[:9000])
