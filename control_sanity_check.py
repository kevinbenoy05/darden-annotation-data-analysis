"""Score control-review annotations against a fixed attribute checklist using set F1."""

import pandas as pd
import json
from metrics import set_f1

GROUND_TRUTH = [
    "Location",
    "Parking options",
    "Time to get seated",
    "Customer service (including promptness)",
    "Cleanliness/sanitary condition",
    "Quality of food",
    "Variety of food menu",
    "Price"
]
GROUND_TRUTH_SET = set(GROUND_TRUTH)

def parse_attributes(raw_annotation):
    """Parse AnnotationResults JSON and return the ordered list of attribute names, or None if invalid."""
    if pd.isna(raw_annotation):
        return None
    try:
        parsed = json.loads(raw_annotation)
        annotations = parsed.get("annotator_1", [])
        return [a["attribute"] for a in annotations]
    except (json.JSONDecodeError, KeyError):
        return None


data = pd.read_csv("data//data.csv")
data = data.drop(data.index[:2]).reset_index(drop=True)

results = []
for _, row in data.iterrows():
    if str(row.get("Status", "")).strip() == "Survey Preview":
        continue
    response_id = row["ResponseId"]
    for i in range(1, 7):
        review_id = str(row.get(f"ReviewID{i}", "")).strip().lstrip("'")
        if review_id != "control":
            continue
        attrs = parse_attributes(row.get(f"AnnotationResults{i}"))
        if attrs is None:
            continue
        score = set_f1(attrs, GROUND_TRUTH_SET)
        results.append({
            "response_id": response_id,
            "actual_annotation": " | ".join(attrs),
            "set_f1_score": round(score["f1"], 4)
        })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("set_f1_score")

def get_results_csv():
    """Persist sanity-check results to control_review_sanity_check.csv."""
    results_df.to_csv("control_review_sanity_check.csv", index=False)

def get_results_df():
    """Return the in-memory DataFrame of control-review set-F1 scores (sorted ascending by score)."""
    return results_df


if __name__ == '__main__':
    get_results_csv()