"""
Leave-one-annotator-out (jackknife) instability analysis.

Writes:
  - data/jackknife_instability.csv (per-review summary)
  - data/jackknife_instability_details.csv (per omitted annotator)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import metrics
from analysis_helpers import (
    DEFAULT_MIN_ANNOTATORS,
    build_msa_result,
    compute_pairwise_metric_row,
    get_review_annotation_lists,
    get_valid_review_ids,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
SUMMARY_CSV = DATA_DIR / "jackknife_instability.csv"
DETAILS_CSV = DATA_DIR / "jackknife_instability_details.csv"

METRIC_MEAN_FIELDS = [
    "set_f1_f1_mean",
    "rouge_2_f1_mean",
    "rouge_L_f1_mean",
    "kendall_tauB_mean",
    "levenstien_mean",
]


def get_jackknife_instability(
    annotations_df: pd.DataFrame,
    reviews_lookup: dict[str, str],
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute jackknife instability by leaving out one annotator at a time per review.

    For each review:
      1. Compute full-data pairwise metrics and MSA gold label.
      2. Recompute after removing each annotator once.
      3. Measure how much each metric/MSA output shifts.
    """
    valid_review_ids = get_valid_review_ids(annotations_df, min_annotators=min_annotators)
    summary_rows = []
    detail_rows = []

    for review_id in valid_review_ids:
        response_ids, annotation_lists = get_review_annotation_lists(review_id, annotations_df)

        full_metric_row = compute_pairwise_metric_row(review_id, annotation_lists)
        full_msa = build_msa_result(review_id, annotation_lists, reviews_lookup)
        full_gold = full_msa.gold_label or []
        full_acs = full_msa.alignment_confidence if full_msa.alignment_confidence is not None else 0.0

        per_metric_abs_deltas: dict[str, list[float]] = {field: [] for field in METRIC_MEAN_FIELDS}
        acs_abs_deltas: list[float] = []
        gold_set_f1_scores: list[float] = []
        gold_lev_scores: list[float] = []

        for leave_out_idx, omitted_response_id in enumerate(response_ids):
            jackknife_lists = [
                seq for idx, seq in enumerate(annotation_lists) if idx != leave_out_idx
            ]
            jackknife_metrics = compute_pairwise_metric_row(review_id, jackknife_lists)
            jackknife_msa = build_msa_result(review_id, jackknife_lists, reviews_lookup)
            jackknife_gold = jackknife_msa.gold_label or []
            jackknife_acs = (
                jackknife_msa.alignment_confidence
                if jackknife_msa.alignment_confidence is not None
                else 0.0
            )

            metric_abs_delta_row = {}
            for field in METRIC_MEAN_FIELDS:
                full_val = full_metric_row.get(field)
                jackknife_val = jackknife_metrics.get(field)
                if full_val is None or jackknife_val is None:
                    abs_delta = None
                else:
                    abs_delta = abs(float(full_val) - float(jackknife_val))
                    per_metric_abs_deltas[field].append(abs_delta)
                metric_abs_delta_row[f"{field}_abs_delta"] = abs_delta

            acs_abs_delta = abs(float(full_acs) - float(jackknife_acs))
            gold_set_f1 = metrics.set_f1(full_gold, jackknife_gold)["f1"]
            gold_lev_similarity = metrics.levenstien(full_gold, jackknife_gold)["similarity"]

            acs_abs_deltas.append(acs_abs_delta)
            gold_set_f1_scores.append(gold_set_f1)
            gold_lev_scores.append(gold_lev_similarity)

            detail_rows.append(
                {
                    "review_id": review_id,
                    "num_annotations_full": len(annotation_lists),
                    "omitted_response_id": omitted_response_id,
                    "num_annotations_jackknife": len(jackknife_lists),
                    "full_acs_score": full_acs,
                    "jackknife_acs_score": jackknife_acs,
                    "acs_abs_delta": acs_abs_delta,
                    "full_gold_sequence": full_gold,
                    "jackknife_gold_sequence": jackknife_gold,
                    "gold_sequence_set_f1": gold_set_f1,
                    "gold_sequence_levenshtein_similarity": gold_lev_similarity,
                    **metric_abs_delta_row,
                }
            )

        summary_row = {
            "review_id": review_id,
            "num_annotations": len(annotation_lists),
            "jackknife_runs": len(response_ids),
            "jackknife_acs_abs_delta_mean": pd.Series(acs_abs_deltas).mean(),
            "jackknife_acs_abs_delta_std": pd.Series(acs_abs_deltas).std(ddof=1)
            if len(acs_abs_deltas) > 1
            else 0.0,
            "jackknife_gold_sequence_set_f1_mean": pd.Series(gold_set_f1_scores).mean(),
            "jackknife_gold_sequence_set_f1_std": pd.Series(gold_set_f1_scores).std(ddof=1)
            if len(gold_set_f1_scores) > 1
            else 0.0,
            "jackknife_gold_sequence_levenshtein_similarity_mean": pd.Series(gold_lev_scores).mean(),
            "jackknife_gold_sequence_levenshtein_similarity_std": pd.Series(gold_lev_scores).std(ddof=1)
            if len(gold_lev_scores) > 1
            else 0.0,
        }
        for field in METRIC_MEAN_FIELDS:
            deltas = per_metric_abs_deltas[field]
            summary_row[f"{field}_jackknife_abs_delta_mean"] = (
                pd.Series(deltas).mean() if deltas else None
            )
            summary_row[f"{field}_jackknife_abs_delta_std"] = (
                pd.Series(deltas).std(ddof=1) if len(deltas) > 1 else 0.0 if deltas else None
            )
        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows).sort_values("review_id").reset_index(drop=True)
    details_df = pd.DataFrame(detail_rows).sort_values(
        ["review_id", "omitted_response_id"]
    ).reset_index(drop=True)
    return summary_df, details_df


def save_jackknife_instability(
    annotations_df: pd.DataFrame,
    reviews_lookup: dict[str, str],
    summary_output_path: Path | str = SUMMARY_CSV,
    details_output_path: Path | str = DETAILS_CSV,
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write jackknife summary and detail CSVs."""
    summary_df, details_df = get_jackknife_instability(
        annotations_df, reviews_lookup, min_annotators=min_annotators
    )
    summary_path = Path(summary_output_path)
    details_path = Path(details_output_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    details_df.to_csv(details_path, index=False)
    return summary_df, details_df
