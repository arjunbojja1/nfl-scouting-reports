"""Step 6: tuning and sensitivity checks (Appendix A of the paper).

1. Does the hit result depend on the regularization strength C?
2. Nested CV: what C would have been picked inside each training fold?
3. Ridge alpha for the draft-position model.
4. Held-out LDA perplexity for 5, 10, 15, and 20 topics.

Usage: python tuning.py reports.csv results_drafted.csv tuning.json
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

all_reports = pd.read_csv(sys.argv[1])
drafted = pd.read_csv(sys.argv[2])
output_path = sys.argv[3] if len(sys.argv) > 3 else "tuning.json"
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
hit = drafted.hit.values
folds = StratifiedKFold(5, shuffle=True, random_state=0)


def text_and_combined_auc(C):
    """Text-only and baseline + text AUC for the hit label at one value of C
    (one 5-fold split, seed 0)."""
    text_score = np.zeros(len(drafted))
    combined_prob = np.zeros(len(drafted))
    for train_idx, test_idx in folds.split(baseline_features, hit):
        tfidf = make_tfidf().fit(drafted.text.iloc[train_idx])
        text_train = tfidf.transform(drafted.text.iloc[train_idx])
        text_test = tfidf.transform(drafted.text.iloc[test_idx])
        text_clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        # Inner CV for the training players' text scores (see analyze.py).
        train_text_score = cross_val_predict(
            text_clf,
            text_train,
            hit[train_idx],
            cv=StratifiedKFold(5, shuffle=True, random_state=99),
            method="decision_function",
        )
        text_clf.fit(text_train, hit[train_idx])
        test_text_score = text_clf.decision_function(text_test)
        text_score[test_idx] = test_text_score
        combined_prob[test_idx] = (
            LogisticRegression(max_iter=2000, class_weight="balanced")
            .fit(np.c_[baseline_features[train_idx], train_text_score], hit[train_idx])
            .predict_proba(np.c_[baseline_features[test_idx], test_text_score])[:, 1]
        )
    return round(roc_auc_score(hit, text_score), 3), round(
        roc_auc_score(hit, combined_prob), 3
    )


# 1. Sweep C.
c_values = [0.1, 0.3, 1, 3, 10]
results["C_grid"] = {C: text_and_combined_auc(C) for C in c_values}

# 2. Nested CV: inside each training fold, pick the C with the best inner-CV AUC,
# then score the held-out fold with that model.
chosen_c = []
nested_text_score = np.zeros(len(drafted))
for train_idx, test_idx in folds.split(baseline_features, hit):
    search = GridSearchCV(
        make_pipeline(
            make_tfidf(), LogisticRegression(max_iter=3000, class_weight="balanced")
        ),
        {"logisticregression__C": c_values},
        scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=99),
    )
    search.fit(drafted.text.iloc[train_idx], hit[train_idx])
    chosen_c.append(search.best_params_["logisticregression__C"])
    nested_text_score[test_idx] = search.decision_function(drafted.text.iloc[test_idx])
results["nested_C_chosen"] = chosen_c
results["nested_text_auc"] = round(roc_auc_score(hit, nested_text_score), 3)

# 3. Ridge alpha for predicting draft position from the text.
pick_folds = KFold(5, shuffle=True, random_state=0)
results["ridge"] = {}
for alpha in [0.1, 1, 10]:
    predicted_logpick = np.zeros(len(drafted))
    for train_idx, test_idx in pick_folds.split(drafted):
        tfidf = make_tfidf().fit(drafted.text.iloc[train_idx])
        predicted_logpick[test_idx] = (
            Ridge(alpha=alpha)
            .fit(
                tfidf.transform(drafted.text.iloc[train_idx]),
                drafted.logpick.iloc[train_idx],
            )
            .predict(tfidf.transform(drafted.text.iloc[test_idx]))
        )
    results["ridge"][alpha] = round(
        spearmanr(predicted_logpick, drafted.overall).correlation, 3
    )

# 4. LDA perplexity on a random 20% of reports held out from fitting.
# (Lower is better, but in scikit-learn it tends to rise with more topics, so I
# also read the topics themselves before choosing 10.)
topic_counter = CountVectorizer(
    stop_words=stop_words,
    min_df=10,
    max_df=0.4,
    token_pattern=r"(?u)\b[a-z][a-z\-]*[a-z]\b",
)
shuffled = np.random.RandomState(0).permutation(len(all_reports))
split_point = int(0.8 * len(all_reports))
train_counts = topic_counter.fit_transform(all_reports.text.iloc[shuffled[:split_point]])
heldout_counts = topic_counter.transform(all_reports.text.iloc[shuffled[split_point:]])
results["lda_perplexity"] = {
    n_topics: round(
        LatentDirichletAllocation(
            n_components=n_topics,
            random_state=0,
            learning_method="batch",
            max_iter=50,
        )
        .fit(train_counts)
        .perplexity(heldout_counts),
        1,
    )
    for n_topics in [5, 10, 15, 20]
}

json.dump(results, open(output_path, "w"), indent=1, default=str)
print(json.dumps(results, default=str))
