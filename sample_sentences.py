"""Step 5a: draw the 100 sentences used for the LLM labeling check.

Splits every cleaned report into sentences, keeps sentences of 6 to 45 words,
and samples 100 of them at random (seed 425). The output is the blank labeling
sheet: I filled in polarity, category, and notes by hand (labels/human_labels.csv),
and the LLM labeled the same sentences (labels/llm_labels.csv).

Usage: python sample_sentences.py reports.csv sentences_to_label.csv
"""

import re
import sys

import pandas as pd

all_reports = pd.read_csv(sys.argv[1])
output_path = sys.argv[2] if len(sys.argv) > 2 else "sentences_to_label.csv"

# Split each report at sentence endings (. ! ?) that are followed by a capital
# letter, and keep sentences long enough to judge but not run-on paragraphs.
sentence_rows = []
for _, report in all_reports.iterrows():
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", report.text):
        if 6 <= len(sentence.split()) <= 45:
            sentence_rows.append(
                (report.player_id, report.draft_year, report.pos_abbr, sentence)
            )
sentences = pd.DataFrame(
    sentence_rows, columns=["player_id", "draft_year", "position", "sentence"]
)

# Random sample of 100 sentences; the fixed seed makes it reproducible.
sample = sentences.sample(100, random_state=425).reset_index(drop=True)
sample.insert(0, "id", sample.index + 1)

# Blank columns to fill in by hand (allowed values are in the paper's codebook).
sample["polarity"] = ""  # strength / weakness / neutral
sample["category"] = ""  # athleticism / technique / production / size / injury /
#                          character / projection / other
sample["notes"] = ""
sample.drop(columns="player_id").to_csv(output_path, index=False)
print(f"wrote {len(sample)} sentences to {output_path}")
