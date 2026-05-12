"""
Flatten Qualtrics-style survey export into one row per (review, subject).

Reads data/data.csv, skips preview responses, parses JSON annotation payloads,
and writes cleaned_annotations.csv for downstream analysis.
"""

import pandas as pd
import json

data = pd.read_csv("data//data.csv")
data = data.drop(data.index[:2]).reset_index(drop=True)

rows = []

for _, row in data.iterrows():
    if str(row.get("Status", "")).strip() == "Survey Preview":
        continue

    response_id = row["ResponseId"]

    for i in range(1, 7):
        review_id = str(row.get(f"ReviewID{i}", "")).strip().lstrip("'")
        raw_annotations = row.get(f"AnnotationResults{i}")
        review_content = row.get(f"Review{i}", "")

        if not review_id or review_id in ("nan", ""):
            continue
        if pd.isna(raw_annotations):
            continue

        try:
            parsed = json.loads(raw_annotations)
            annotations = parsed.get("annotator_1", [])
        except (json.JSONDecodeError, TypeError):
            continue

        if not annotations:
            continue

        attribute_sequence = " → ".join(a["attribute"] for a in annotations)
        text_selections = " | ".join(
            f'{a["attribute"]}: "{a.get("text", "")}"'
            for a in annotations
        )

        rows.append({
            "review_id": review_id,
            "review_content": review_content,
            "subject_id": response_id,
            "attribute_sequence": attribute_sequence,
            "text_selections": text_selections
        })

df = pd.DataFrame(rows)
df = df.sort_values(["review_id", "subject_id"]).reset_index(drop=True)
df.to_csv("cleaned_annotations.csv", index=False, encoding="utf-8-sig")
