"""
Flatten Qualtrics survey export into annotations, excluding low-quality annotators.

Uses control_sanity_check to drop annotators who fail the embedded control review,
then returns a long-form DataFrame: response_id, review_id, annotation.
"""

from pathlib import Path

import pandas as pd
import json

from control_sanity_check import (
    DEFAULT_THRESHOLD,
    get_excluded_annotators,
    get_passing_response_ids,
    load_survey_data,
    parse_attributes,
    save_control_review_sanity_check,
)
from csv_parser import format_annotation

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_OUTPUT = DATA_DIR / "cleaned_annotations.csv"


def _normalize_review_id(value) -> str:
    return str(value).strip().lstrip("'")


def build_clean_annotations(
    survey_df: pd.DataFrame | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    exclude_control_review: bool = True,
) -> pd.DataFrame:
    """
    Build annotation rows for annotators who passed the control-review check.

    Columns:
        response_id: Qualtrics ResponseId
        review_id: Yelp review id (never 'control' when exclude_control_review=True)
        annotation: ordered list of attribute names from annotator_1
    """
    survey_df = survey_df if survey_df is not None else load_survey_data()
    passing_ids = get_passing_response_ids(survey_df, threshold=threshold)

    rows = []
    for _, row in survey_df.iterrows():
        if str(row.get("Status", "")).strip() == "Survey Preview":
            continue

        response_id = row["ResponseId"]
        if response_id not in passing_ids:
            continue

        for i in range(1, 7):
            review_id = _normalize_review_id(row.get(f"ReviewID{i}", ""))
            raw_annotations = row.get(f"AnnotationResults{i}")

            if not review_id or review_id in ("nan", ""):
                continue
            if exclude_control_review and review_id == "control":
                continue
            if pd.isna(raw_annotations):
                continue

            attrs = parse_attributes(raw_annotations)
            if not attrs:
                continue

            formatted = format_annotation(
                [{"attribute": name} for name in attrs],
                review_id,
            )

            rows.append(
                {
                    "response_id": response_id,
                    "review_id": review_id,
                    "annotation": formatted["attribute"],
                }
            )

    return (
        pd.DataFrame(rows, columns=["response_id", "review_id", "annotation"])
        .sort_values(["review_id", "response_id"])
        .reset_index(drop=True)
    )


def get_clean_annotations_df(
    threshold: float = DEFAULT_THRESHOLD,
    survey_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return filtered annotations as a pandas DataFrame."""
    return build_clean_annotations(survey_df=survey_df, threshold=threshold)


def save_cleaned_annotations(
    output_path: Path | str = DEFAULT_OUTPUT,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Run control QC, write sanity-check CSV, and save cleaned annotations."""
    save_control_review_sanity_check(
        DATA_DIR / "control_review_sanity_check.csv",
        threshold=threshold,
    )
    excluded = get_excluded_annotators(threshold=threshold)
    excluded.to_csv(DATA_DIR / "excluded_annotators.csv", index=False)

    df = build_clean_annotations(threshold=threshold)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    df = save_cleaned_annotations()
    passing = df["response_id"].nunique()
    print(f"Saved {len(df)} annotations from {passing} passing annotators.")
    print(df.head())
