"""Batch inter-annotator metrics and MSA gold labels from QC-filtered annotation data."""

import ast
import json
from pathlib import Path

import pandas as pd

from data_cleaner import DEFAULT_OUTPUT, get_clean_annotations_df
from attribute_msa_fixed import Review, process_review

from analysis_helpers import (
    DEFAULT_MIN_ANNOTATORS,
    build_msa_result,
    compute_pairwise_metric_row,
    get_review_annotation_lists,
    get_valid_review_ids,
)
import jackknife
import krippendorff_alpha as krippendorff_report

DATA_DIR = Path(__file__).resolve().parent / "data"
CLEANED_ANNOTATIONS_CSV = Path(DEFAULT_OUTPUT)
REVIEWS_LOOKUP_PATH = DATA_DIR / "reviews_lookup_new.json"
REVIEW_METRICS_CSV = DATA_DIR / "review_metrics.csv"
REVIEW_MSA_CSV = DATA_DIR / "review_msa.csv"

# Re-export paths for convenience
JACKKNIFE_INSTABILITY_CSV = jackknife.SUMMARY_CSV
JACKKNIFE_INSTABILITY_DETAILS_CSV = jackknife.DETAILS_CSV
KRIPPENDORFF_ALPHA_CSV = krippendorff_report.OUTPUT_CSV


# ---------------------------------------------------------------------------
# Shared data loading
# ---------------------------------------------------------------------------

def load_reviews_lookup() -> dict:
    """Return review_id -> review text mapping."""
    with REVIEWS_LOOKUP_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def load_annotations(from_csv: bool = True) -> pd.DataFrame:
    """
    Load QC-filtered annotations (response_id, review_id, annotation).

    Reads data/cleaned_annotations.csv when present; otherwise builds from data.csv
    via data_cleaner.
    """
    if from_csv and CLEANED_ANNOTATIONS_CSV.is_file():
        df = pd.read_csv(CLEANED_ANNOTATIONS_CSV)
        df["annotation"] = df["annotation"].apply(ast.literal_eval)
        return df
    return get_clean_annotations_df()


def get_annotations_df(from_csv: bool = True) -> pd.DataFrame:
    """Return the filtered annotations DataFrame for downstream analysis."""
    return load_annotations(from_csv=from_csv)


reviews = load_reviews_lookup()
annotations = load_annotations()


# ---------------------------------------------------------------------------
# Inspection helpers
# ---------------------------------------------------------------------------

def _format_annotation(annotation: list[str]) -> str:
    """Format an attribute list for display."""
    return " -> ".join(annotation)


def get_annotations_for_review(
    review_id: str,
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return all annotator rows for a single review_id (response_id, review_id, annotation)."""
    df = annotations if df is None else df
    return (
        df.loc[df["review_id"] == review_id, ["response_id", "review_id", "annotation"]]
        .sort_values("response_id")
        .reset_index(drop=True)
    )


def print_annotations_for_review(
    review_id: str,
    df: pd.DataFrame | None = None,
    *,
    show_review_text: bool = False,
) -> pd.DataFrame:
    """Print every annotation for a review_id with each annotator's response_id."""
    subset = get_annotations_for_review(review_id, df)

    if subset.empty:
        print(f"No annotations found for review_id: {review_id}")
        return subset

    print(f"Review: {review_id} ({len(subset)} annotation(s))")
    if show_review_text and review_id in reviews:
        text = reviews[review_id]
        preview = text[:200] + "..." if len(text) > 200 else text
        print(f"Text: {preview}")
    print("-" * 60)

    for _, row in subset.iterrows():
        print(f"response_id: {row['response_id']}")
        print(f"annotation:  {_format_annotation(row['annotation'])}")
        print()

    return subset


def get_annotations_for_response(
    response_id: str,
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return all review annotations submitted by one Qualtrics response_id."""
    df = annotations if df is None else df
    return (
        df.loc[df["response_id"] == response_id, ["response_id", "review_id", "annotation"]]
        .sort_values("review_id")
        .reset_index(drop=True)
    )


def print_annotations_for_response(
    response_id: str,
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Print every review_id and annotation for a single response_id."""
    subset = get_annotations_for_response(response_id, df)

    if subset.empty:
        print(f"No annotations found for response_id: {response_id}")
        return subset

    print(f"Response: {response_id} ({len(subset)} review(s) annotated)")
    print("-" * 60)

    for _, row in subset.iterrows():
        print(f"review_id:   {row['review_id']}")
        print(f"annotation:  {_format_annotation(row['annotation'])}")
        print()

    return subset


# ---------------------------------------------------------------------------
# Pairwise metrics + MSA exports
# ---------------------------------------------------------------------------

def get_metrics_for_review(review_id: str) -> dict:
    """Compute mean/median/std pairwise metrics for one review_id."""
    _, annotation_lists = get_review_annotation_lists(review_id, annotations)
    return compute_pairwise_metric_row(review_id, annotation_lists)


def get_metrics_spreadsheet(
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Build review_metrics DataFrame: pairwise metric stats per review (>= min_annotators)."""
    results = []
    for review_id in get_valid_review_ids(annotations, min_annotators=min_annotators):
        _, annotation_lists = get_review_annotation_lists(review_id, annotations)
        results.append(compute_pairwise_metric_row(review_id, annotation_lists))

    df = pd.DataFrame(results)
    if not df.empty:
        lead = ["review_id", "num_annotations"]
        rest = [c for c in df.columns if c not in lead]
        df = df[lead + rest]
    return df


def save_metrics_spreadsheet(
    output_path: Path | str = REVIEW_METRICS_CSV,
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Write review_metrics.csv and return the metrics DataFrame."""
    df = get_metrics_spreadsheet(min_annotators=min_annotators)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def get_msa_spreadsheet(
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Build review_msa DataFrame: MSA gold sequence and alignment confidence per review."""
    msa_results = []
    for review_id in get_valid_review_ids(annotations, min_annotators=min_annotators):
        _, annotation_lists = get_review_annotation_lists(review_id, annotations)
        result = build_msa_result(review_id, annotation_lists, reviews)
        msa_results.append(
            {
                "review_id": review_id,
                "sequence": result.gold_label,
                "acs_score": result.alignment_confidence,
            }
        )
    return pd.DataFrame(msa_results)


def save_msa_spreadsheet(
    output_path: Path | str = REVIEW_MSA_CSV,
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Write review_msa.csv and return the MSA DataFrame."""
    df = get_msa_spreadsheet(min_annotators=min_annotators)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def get_full_msa(review_id: str):
    """Run the full MSA pipeline for one review ID with verbose logging."""
    _, annotation_lists = get_review_annotation_lists(review_id, annotations)
    annotations_dict = {f"A{i + 1}": seq for i, seq in enumerate(annotation_lists)}
    review = Review(
        review_id=review_id,
        text=reviews[review_id],
        annotations=annotations_dict,
    )
    return process_review(review, verbose=True)


# ---------------------------------------------------------------------------
# Reliability exports (separate modules)
# ---------------------------------------------------------------------------

def save_reliability_csvs(
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Save jackknife and Krippendorff outputs to their separate CSV files."""
    jackknife_summary_df, jackknife_detail_df = jackknife.save_jackknife_instability(
        annotations, reviews, min_annotators=min_annotators
    )
    alpha_df = krippendorff_report.save_krippendorff_alpha(
        annotations, reviews, min_annotators=min_annotators
    )
    return jackknife_summary_df, jackknife_detail_df, alpha_df


def get_jackknife_instability(min_annotators: int = DEFAULT_MIN_ANNOTATORS):
    return jackknife.get_jackknife_instability(annotations, reviews, min_annotators=min_annotators)


def save_jackknife_instability(**kwargs):
    return jackknife.save_jackknife_instability(annotations, reviews, **kwargs)


def get_krippendorff_alpha(min_annotators: int = DEFAULT_MIN_ANNOTATORS):
    return krippendorff_report.get_krippendorff_alpha(annotations, reviews, min_annotators=min_annotators)


def save_krippendorff_alpha(**kwargs):
    return krippendorff_report.save_krippendorff_alpha(annotations, reviews, **kwargs)


get_metrics_speadsheet = save_metrics_spreadsheet


if __name__ == "__main__":
    print(f"Loaded {len(annotations)} annotations from {CLEANED_ANNOTATIONS_CSV.name}")
    metrics_df = save_metrics_spreadsheet()
    msa_df = save_msa_spreadsheet()
    jackknife_summary_df, jackknife_detail_df, alpha_df = save_reliability_csvs()
    print(f"Wrote {len(metrics_df)} rows to {REVIEW_METRICS_CSV}")
    print(f"Wrote {len(msa_df)} rows to {REVIEW_MSA_CSV}")
    print(f"Wrote {len(jackknife_summary_df)} rows to {JACKKNIFE_INSTABILITY_CSV}")
    print(f"Wrote {len(jackknife_detail_df)} rows to {JACKKNIFE_INSTABILITY_DETAILS_CSV}")
    print(f"Wrote {len(alpha_df)} row to {KRIPPENDORFF_ALPHA_CSV}")
    print(f"Krippendorff's alpha: {alpha_df.loc[0, 'krippendorff_alpha']:.4f}")
