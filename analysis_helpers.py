"""Shared helpers for pairwise metrics, MSA, and review-level annotation access."""

from __future__ import annotations

import pandas as pd

import metrics
from attribute_msa_fixed import Review, process_review

DEFAULT_MIN_ANNOTATORS = 5


def get_valid_review_ids(
    annotations_df: pd.DataFrame,
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> list[str]:
    """Return review_ids with at least `min_annotators` annotation rows."""
    review_counts = annotations_df["review_id"].value_counts()
    return list(review_counts[review_counts >= min_annotators].index)


def get_review_annotation_lists(
    review_id: str,
    annotations_df: pd.DataFrame,
) -> tuple[list[str], list[list[str]]]:
    """Return (response_ids, annotation_lists) for one review, sorted by response_id."""
    review_df = (
        annotations_df.loc[annotations_df["review_id"] == review_id, ["response_id", "annotation"]]
        .sort_values("response_id")
        .reset_index(drop=True)
    )
    return review_df["response_id"].tolist(), review_df["annotation"].tolist()


def compute_pairwise_metric_row(review_id: str, annotation_lists: list[list[str]]) -> dict:
    """Compute mean/median/std of pairwise annotator agreement metrics for one review."""

    def compute_stats(values):
        series = pd.Series(values, dtype="float64").dropna()
        if series.empty:
            return None, None, None
        return series.mean(), series.median(), series.std(ddof=1) if len(series) > 1 else 0.0

    metric_values = {
        "set_f1_f1": [],
        "rouge_2_f1": [],
        "rouge_L_f1": [],
        "kendall_tauB": [],
        "levenstien": [],
    }

    for i in range(len(annotation_lists)):
        for j in range(i + 1, len(annotation_lists)):
            seq_a = annotation_lists[i]
            seq_b = annotation_lists[j]
            metric_values["set_f1_f1"].append(metrics.set_f1(seq_a, seq_b)["f1"])
            metric_values["rouge_2_f1"].append(metrics.rouge2(seq_a, seq_b)["f1"])
            metric_values["rouge_L_f1"].append(metrics.rougeL(seq_a, seq_b)["f1"])
            metric_values["kendall_tauB"].append(metrics.kendall_tauB(seq_a, seq_b)["tau_b"])
            metric_values["levenstien"].append(metrics.levenstien(seq_a, seq_b)["similarity"])

    row = {"review_id": review_id, "num_annotations": len(annotation_lists)}
    for metric_name, values in metric_values.items():
        mean_val, median_val, std_val = compute_stats(values)
        row[f"{metric_name}_mean"] = mean_val
        row[f"{metric_name}_median"] = median_val
        row[f"{metric_name}_std"] = std_val
    return row


def build_msa_result(
    review_id: str,
    annotation_lists: list[list[str]],
    reviews_lookup: dict[str, str],
) -> Review:
    """Run the MSA pipeline for one review and return the processed Review object."""
    annotations_dict = {f"A{i + 1}": seq for i, seq in enumerate(annotation_lists)}
    review = Review(
        review_id=review_id,
        text=reviews_lookup[review_id],
        annotations=annotations_dict,
    )
    return process_review(review, verbose=False)


def build_review_objects(
    annotations_df: pd.DataFrame,
    reviews_lookup: dict[str, str],
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> list[Review]:
    """Build Review objects for all reviews meeting the annotator threshold."""
    review_objects = []
    for review_id in get_valid_review_ids(annotations_df, min_annotators=min_annotators):
        _, annotation_lists = get_review_annotation_lists(review_id, annotations_df)
        annotations_dict = {f"A{i + 1}": seq for i, seq in enumerate(annotation_lists)}
        review_objects.append(
            Review(
                review_id=review_id,
                text=reviews_lookup[review_id],
                annotations=annotations_dict,
            )
        )
    return review_objects
