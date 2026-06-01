"""Score control-review annotations against a fixed attribute checklist using set F1."""

from pathlib import Path

import pandas as pd
import json

from metrics import set_f1

DATA_PATH = Path(__file__).resolve().parent / "data" / "data.csv"
DEFAULT_THRESHOLD = 0.6

GROUND_TRUTH = [
    "Location",
    "Parking options",
    "Time to get seated",
    "Customer service (including promptness)",
    "Cleanliness/sanitary condition",
    "Quality of food",
    "Variety of food menu",
    "Price",
]
GROUND_TRUTH_SET = set(GROUND_TRUTH)


def load_survey_data(data_path: Path | str | None = None) -> pd.DataFrame:
    """Load Qualtrics export and drop the two header descriptor rows."""
    path = Path(data_path) if data_path else DATA_PATH
    data = pd.read_csv(path)
    return data.drop(data.index[:2]).reset_index(drop=True)


def parse_attributes(raw_annotation) -> list[str] | None:
    """Parse AnnotationResults JSON and return attribute names, or None if invalid."""
    if pd.isna(raw_annotation):
        return None
    try:
        parsed = json.loads(raw_annotation)
        annotations = parsed.get("annotator_1", [])
        return [a["attribute"] for a in annotations]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def _normalize_review_id(value) -> str:
    return str(value).strip().lstrip("'")


def evaluate_control_quality(
    survey_df: pd.DataFrame | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    data_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Score every non-preview response on the embedded control review.

    Returns one row per response_id with set F1, pass/fail, and failure reason.
    """
    survey_df = survey_df if survey_df is not None else load_survey_data(data_path)
    results = []

    for _, row in survey_df.iterrows():
        if str(row.get("Status", "")).strip() == "Survey Preview":
            continue

        response_id = row["ResponseId"]
        control_slot = None
        control_attrs = None

        for i in range(1, 7):
            review_id = _normalize_review_id(row.get(f"ReviewID{i}", ""))
            if review_id == "control":
                control_slot = i
                control_attrs = parse_attributes(row.get(f"AnnotationResults{i}"))
                break

        if control_slot is None:
            results.append(
                {
                    "response_id": response_id,
                    "set_f1_score": None,
                    "passed": False,
                    "actual_annotation": "",
                    "reason": "no_control_review_in_response",
                    "threshold": threshold,
                }
            )
            continue

        if control_attrs is None:
            results.append(
                {
                    "response_id": response_id,
                    "set_f1_score": None,
                    "passed": False,
                    "actual_annotation": "",
                    "reason": "missing_or_invalid_control_annotation",
                    "threshold": threshold,
                }
            )
            continue

        score = set_f1(control_attrs, GROUND_TRUTH_SET)["f1"]
        passed = score >= threshold
        results.append(
            {
                "response_id": response_id,
                "set_f1_score": round(score, 4),
                "passed": passed,
                "actual_annotation": " | ".join(control_attrs),
                "reason": "" if passed else "below_control_accuracy_threshold",
                "threshold": threshold,
            }
        )

    return pd.DataFrame(results).sort_values(
        ["passed", "set_f1_score"],
        ascending=[False, True],
        na_position="first",
    )


def get_passing_response_ids(
    survey_df: pd.DataFrame | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    data_path: Path | str | None = None,
) -> set[str]:
    """Return response IDs whose control-review annotation meets the F1 threshold."""
    quality = evaluate_control_quality(survey_df, threshold, data_path)
    return set(quality.loc[quality["passed"], "response_id"])


def get_excluded_annotators(
    survey_df: pd.DataFrame | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    data_path: Path | str | None = None,
) -> pd.DataFrame:
    """Return annotators who failed the control-review quality check."""
    quality = evaluate_control_quality(survey_df, threshold, data_path)
    return quality.loc[~quality["passed"]].reset_index(drop=True)


def save_control_review_sanity_check(
    output_path: Path | str = "data/control_review_sanity_check.csv",
    **kwargs,
) -> pd.DataFrame:
    """Write control-review scores and return the results DataFrame."""
    results_df = evaluate_control_quality(**kwargs)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(path, index=False)
    return results_df


if __name__ == "__main__":
    save_control_review_sanity_check()
