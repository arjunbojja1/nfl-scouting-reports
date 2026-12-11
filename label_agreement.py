"""Step 5: agreement between my hand labels and the LLM labels on 100 sampled sentences.

Usage: python label_agreement.py [human_labels.csv] [llm_labels.csv]
(defaults to the files in labels/)
"""

import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

human_path = sys.argv[1] if len(sys.argv) > 1 else "labels/human_labels.csv"
llm_path = sys.argv[2] if len(sys.argv) > 2 else "labels/llm_labels.csv"
human_labels = pd.read_csv(human_path)
llm_labels = pd.read_csv(llm_path)

# Line up both sets of labels by sentence id.
labels = human_labels.merge(llm_labels, on="id", suffixes=("_human", "_llm"))

# Percent agreement, plus Cohen's kappa, which corrects for agreement by chance.
for column in ["polarity", "category"]:
    human = labels[f"{column}_human"].str.strip().str.lower()
    llm = labels[f"{column}_llm"].str.strip().str.lower()
    print(
        f"{column}: agreement {(human == llm).mean():.2f}, "
        f"Cohen kappa {cohen_kappa_score(human, llm):.3f}"
    )

# Where the polarity labels agree and disagree (rows = my label, columns = LLM).
print(
    pd.crosstab(
        labels.polarity_human, labels.polarity_llm, rownames=["me"], colnames=["LLM"]
    )
)
