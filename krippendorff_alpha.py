"""
Corpus-level Krippendorff's alpha for annotation-sequence agreement.

Writes: data/krippendorff_alpha.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis_helpers import DEFAULT_MIN_ANNOTATORS, build_review_objects
from attribute_msa_fixed import krippendorff_alpha as compute_krippendorff_alpha

DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_CSV = DATA_DIR / "krippendorff_alpha.csv"


def get_krippendorff_alpha(
    annotations_df: pd.DataFrame,
    reviews_lookup: dict[str, str],
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """
    Compute corpus-level Krippendorff's alpha using normalized edit-distance disagreement.

    Implementation lives in `attribute_msa_fixed.krippendorff_alpha`.
    """
    review_objects = build_review_objects(
        annotations_df, reviews_lookup, min_annotators=min_annotators
    )
    alpha_value = compute_krippendorff_alpha(review_objects)
    return pd.DataFrame(
        [
            {
                "min_annotators": min_annotators,
                "num_reviews": len(review_objects),
                "krippendorff_alpha": alpha_value,
            }
        ]
    )


def save_krippendorff_alpha(
    annotations_df: pd.DataFrame,
    reviews_lookup: dict[str, str],
    output_path: Path | str = OUTPUT_CSV,
    min_annotators: int = DEFAULT_MIN_ANNOTATORS,
) -> pd.DataFrame:
    """Write Krippendorff's alpha CSV and return the one-row DataFrame."""
    df = get_krippendorff_alpha(annotations_df, reviews_lookup, min_annotators=min_annotators)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
