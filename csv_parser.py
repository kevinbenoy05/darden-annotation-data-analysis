"""Load survey CSV and review text lookup; expose formatted long-form annotation tables."""

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_CSV = DATA_DIR / "data.csv"
REVIEWS_JSON = DATA_DIR / "reviews_lookup_new.json"

review_ids = [
    "control",
    "777jGHeZgwWgtJNBVGuxDw",
    "nV4IjpWQX8W0s1tnKkbMJA",
    "1JfzyhvkzM-5Z5HAPh1Vhw",
    "7BaQ3vFNiIEmw0Ge9cswVQ",
    "pS7Rq-Cxfr4BwIwrRnwl5A",
    "JRclmKL3sRLessQFxz7R_g",
    "JGnrRAo9Jes26kDWUJH7DQ",
    "AIUc_ztbMhngLxQR8tsV-A",
    "uLLu-cULBUXnLcT3R7748w",
    "JBFXCDLofJ6f2R1LXRZL8g",
    "woJei0BMyMjWYoEQPtKeLQ",
    "9xRiPdzuEJQnjoY3968iBw",
    "IzNHZTMCgSlY03ohM3ZBhw",
    "0pbvCdlAWj_93qilWOHvnw",
    "UTey0Sx96JjH32TgHIYM6w",
    "8IigYBgu8yynd8PGeUFHyg",
    "kVqDrQLdQ1PjVVEIsTLUkg",
    "sTnt45-kymn5Y1sUv556xg",
    "lJ20Z-Xqps_idKDkrhJhuA",
    "X4shFqRTjdsAFWRD4EkuyA",
    "qjj3bqMbPXqUWy1jOi39pQ",
    "UcLSNTElLt1cR-5I7_CQ0w",
    "K487me6z_8P_6UPS7bCrIQ",
    "NWr_69z4q0I7HzHUJ4fvVA",
    "RyDue_eiTCbrsnb2S0BmNA",
    "-Ye2fcS1Jr1kieggVPZVkQ",
    "z3s67k5ORelHfboZXK9wUw",
    "TiTaLIW9YfLVIwznT9yEjw",
    "J532l6SKfuGRaNguAg4xmw",
    "AdHnRvQpXKNqACJXuoGu0A",
    "yhiU5IhayhcCVJfNEFvC_g",
    "GgVynHNvYizQ0_aj4HsgvA",
    "lYY2opv1vhg0Bgh6qP15KQ",
    "YOI9YVgBEdYcTmNpB4AbpQ",
    "GUbAYQDzd8LRbCsQJNmLbA",
    "TjF9p2xPZzbULGrQ-YEZ9A",
    "5I7ME5ApnfEmPt87Aw_nPQ",
    "J2kEn0v1L_NtE9cqHkw_dA",
    "hjmr174zvhLaGTAYt7HFlQ",
    "FmA4PRS8yaxGxGetQUa4_w",
    "qv_z53hWYkEkC5QP_GLAyA",
    "cShxIjrNlpuEAEgWyorlpw",
    "QIYjbMU3XsD5tkGhPZAJlw",
    "egvfu_89QeJ-cf2NakR1pw",
    "p9JURLnoKzKYBOFd87Y8bg",
    "y1lM8aGTq49NFwDe3rqoLQ",
]

_data: pd.DataFrame | None = None
_reviews: dict | None = None


def load_survey_data() -> pd.DataFrame:
    """Load and cache the filtered Qualtrics survey export."""
    global _data
    if _data is None:
        raw = pd.read_csv(DATA_CSV)
        _data = raw.drop(raw.index[:2]).reset_index(drop=True)
        _data = _data[
            [
                "Status",
                "ResponseId",
                "ReviewID1",
                "ReviewID2",
                "ReviewID3",
                "ReviewID4",
                "ReviewID5",
                "ReviewID6",
                "AnnotationResults1",
                "AnnotationResults2",
                "AnnotationResults3",
                "AnnotationResults4",
                "AnnotationResults5",
                "AnnotationResults6",
                "deletedReviews1",
                "deletedReviews2",
                "deletedReviews3",
                "deletedReviews4",
                "deletedReviews5",
                "deletedReviews6",
            ]
        ]
    return _data


def load_reviews_lookup() -> dict:
    """Load and cache review_id -> review text mapping."""
    global _reviews
    if _reviews is None:
        with REVIEWS_JSON.open(encoding="utf-8") as file:
            _reviews = json.load(file)
    return _reviews


def format_annotation(annotations, reviewID) -> dict:
    """Build a compact dict: review ID plus ordered list of attribute names from raw annotator_1 steps."""
    attibutes_arr = []
    for annotation in annotations:
        attibutes_arr.append(annotation["attribute"])
    return {"reviewID": reviewID, "attribute": attibutes_arr}


def format_all_anns(survey_df: pd.DataFrame) -> pd.DataFrame:
    """Scan all six review slots per response; return long-form rows for whitelisted review IDs."""
    result = pd.DataFrame(columns=["response_id", "reviewID", "attribute"])

    for _, row_data in survey_df.iterrows():
        if row_data["Status"] == "Survey Preview":
            continue

        for i in range(1, 7):
            reviewID = str(row_data[f"ReviewID{i}"]).strip().lstrip("'")
            if reviewID in review_ids:
                raw_annotations = row_data[f"AnnotationResults{i}"]
                response_id = row_data["ResponseId"]

                if pd.isna(raw_annotations):
                    continue

                parsed_annotations = json.loads(raw_annotations)
                annotations = parsed_annotations.get("annotator_1", [])
                formatted_data = format_annotation(annotations, reviewID)

                entry = {
                    "response_id": response_id,
                    "reviewID": reviewID,
                    "attribute": formatted_data["attribute"],
                }
                result.loc[len(result)] = entry

    return result


def get_formatted_data():
    """Return (review_id -> text mapping, annotations DataFrame, raw filtered survey DataFrame)."""
    survey_df = load_survey_data()
    return load_reviews_lookup(), format_all_anns(survey_df), survey_df


def review_counter(f: pd.DataFrame):
    """Build per-reviewID occurrence counts from the reviewID column; count is total rows iterated."""
    seen = dict()
    count = 0
    for i in f["reviewID"]:
        if i in seen:
            seen[i] += 1
        else:
            seen[i] = 1
        count += 1
