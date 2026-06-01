"""End-to-end annotation reliability pipeline.

Pipeline stages:
1) Control-review sanity checks (adjustable control F1 threshold)
2) Pairwise metrics per review
3) MSA consensus sequence per review
4) Jackknife instability + Krippendorff's alpha
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import jackknife
import krippendorff_alpha as krippendorff_report
from analysis_helpers import (
    DEFAULT_MIN_ANNOTATORS,
    build_msa_result,
    compute_pairwise_metric_row,
    get_review_annotation_lists,
    get_valid_review_ids,
)
from control_sanity_check import DEFAULT_THRESHOLD, save_control_review_sanity_check
from data_cleaner import DATA_DIR, DEFAULT_OUTPUT, save_cleaned_annotations

REVIEWS_LOOKUP_PATH = DATA_DIR / "reviews_lookup_new.json"
REVIEW_METRICS_CSV = DATA_DIR / "review_metrics.csv"
REVIEW_MSA_CSV = DATA_DIR / "review_msa.csv"


def load_reviews_lookup(path: Path | str = REVIEWS_LOOKUP_PATH) -> dict[str, str]:
    """Return review_id -> review text mapping."""
    with Path(path).open(encoding="utf-8") as infile:
        return json.load(infile)


def build_metrics_spreadsheet(
    annotations_df: pd.DataFrame,
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Build pairwise metric stats for each eligible review."""
    rows = []
    for review_id in get_valid_review_ids(annotations_df, min_annotators=min_annotators):
        _, annotation_lists = get_review_annotation_lists(review_id, annotations_df)
        rows.append(compute_pairwise_metric_row(review_id, annotation_lists))

    df = pd.DataFrame(rows)
    if not df.empty:
        lead = ["review_id", "num_annotations"]
        rest = [column for column in df.columns if column not in lead]
        df = df[lead + rest]
    return df


def save_metrics_spreadsheet(
    annotations_df: pd.DataFrame,
    output_path: Path | str = REVIEW_METRICS_CSV,
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Write pairwise per-review metrics CSV."""
    df = build_metrics_spreadsheet(annotations_df, min_annotators=min_annotators)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def build_msa_spreadsheet(
    annotations_df: pd.DataFrame,
    reviews_lookup: dict[str, str],
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Build per-review MSA sequence and alignment confidence."""
    rows = []
    for review_id in get_valid_review_ids(annotations_df, min_annotators=min_annotators):
        _, annotation_lists = get_review_annotation_lists(review_id, annotations_df)
        result = build_msa_result(review_id, annotation_lists, reviews_lookup)
        rows.append(
            {
                "review_id": review_id,
                "sequence": result.gold_label,
                "acs_score": result.alignment_confidence,
            }
        )
    return pd.DataFrame(rows)


def save_msa_spreadsheet(
    annotations_df: pd.DataFrame,
    reviews_lookup: dict[str, str],
    output_path: Path | str = REVIEW_MSA_CSV,
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Write per-review MSA CSV."""
    df = build_msa_spreadsheet(
        annotations_df, reviews_lookup, min_annotators=min_annotators
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def run_full_pipeline(
    control_f1_threshold: float = DEFAULT_THRESHOLD,
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
    cleaned_annotations_path: Path | str = DEFAULT_OUTPUT,
) -> dict[str, pd.DataFrame]:
    """Run the full QC -> metrics -> MSA -> reliability pipeline."""
    # Step 1: run and save control-review sanity checks.
    control_df = save_control_review_sanity_check(
        output_path=DATA_DIR / "control_review_sanity_check.csv",
        threshold=control_f1_threshold,
    )

    # Save filtered annotations from passing annotators.
    cleaned_df = save_cleaned_annotations(
        output_path=cleaned_annotations_path,
        threshold=control_f1_threshold,
    )

    reviews_lookup = load_reviews_lookup()

    # Step 2: pairwise metrics for each review.
    metrics_df = save_metrics_spreadsheet(
        cleaned_df, output_path=REVIEW_METRICS_CSV, min_annotators=min_annotators
    )

    # Step 3: per-review MSA outputs.
    msa_df = save_msa_spreadsheet(
        cleaned_df,
        reviews_lookup,
        output_path=REVIEW_MSA_CSV,
        min_annotators=min_annotators,
    )

    # Step 4: jackknife and Krippendorff reliability outputs.
    jackknife_summary_df, jackknife_details_df = jackknife.save_jackknife_instability(
        cleaned_df,
        reviews_lookup,
        summary_output_path=jackknife.SUMMARY_CSV,
        details_output_path=jackknife.DETAILS_CSV,
        min_annotators=min_annotators,
    )
    alpha_df = krippendorff_report.save_krippendorff_alpha(
        cleaned_df,
        reviews_lookup,
        output_path=krippendorff_report.OUTPUT_CSV,
        min_annotators=min_annotators,
    )

    return {
        "control_sanity": control_df,
        "cleaned_annotations": cleaned_df,
        "review_metrics": metrics_df,
        "review_msa": msa_df,
        "jackknife_summary": jackknife_summary_df,
        "jackknife_details": jackknife_details_df,
        "krippendorff_alpha": alpha_df,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full annotation analysis pipeline.")
    parser.add_argument(
        "--control-f1-threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Minimum control-review set-F1 required for an annotator to pass.",
    )
    parser.add_argument(
        "--min-annotators",
        type=int,
        default=DEFAULT_MIN_ANNOTATORS,
        help="Minimum annotators per review required for metrics/MSA/reliability.",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    outputs = run_full_pipeline(
        control_f1_threshold=args.control_f1_threshold,
        min_annotators=args.min_annotators,
    )

    print(
        f"Control sanity rows: {len(outputs['control_sanity'])} "
        f"(threshold={args.control_f1_threshold:.2f})"
    )
    print(f"Cleaned annotations: {len(outputs['cleaned_annotations'])}")
    print(f"Review metrics rows: {len(outputs['review_metrics'])}")
    print(f"Review MSA rows: {len(outputs['review_msa'])}")
    print(f"Jackknife summary rows: {len(outputs['jackknife_summary'])}")
    print(f"Jackknife detail rows: {len(outputs['jackknife_details'])}")
    print(
        "Krippendorff's alpha: "
        f"{outputs['krippendorff_alpha'].loc[0, 'krippendorff_alpha']:.4f}"
    )
