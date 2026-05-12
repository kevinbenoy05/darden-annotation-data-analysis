"""Load survey CSV and review text lookup; expose formatted long-form annotation tables."""

import pandas as pd
import json


review_ids = ['control','777jGHeZgwWgtJNBVGuxDw', 'nV4IjpWQX8W0s1tnKkbMJA', '1JfzyhvkzM-5Z5HAPh1Vhw', '7BaQ3vFNiIEmw0Ge9cswVQ', 'pS7Rq-Cxfr4BwIwrRnwl5A', 'JRclmKL3sRLessQFxz7R_g', 'JGnrRAo9Jes26kDWUJH7DQ', 'AIUc_ztbMhngLxQR8tsV-A', 'uLLu-cULBUXnLcT3R7748w', 'JBFXCDLofJ6f2R1LXRZL8g', 'woJei0BMyMjWYoEQPtKeLQ', '9xRiPdzuEJQnjoY3968iBw', 'IzNHZTMCgSlY03ohM3ZBhw', '0pbvCdlAWj_93qilWOHvnw', 'UTey0Sx96JjH32TgHIYM6w', '8IigYBgu8yynd8PGeUFHyg', 'kVqDrQLdQ1PjVVEIsTLUkg', 'sTnt45-kymn5Y1sUv556xg', 'lJ20Z-Xqps_idKDkrhJhuA', 'X4shFqRTjdsAFWRD4EkuyA', 'qjj3bqMbPXqUWy1jOi39pQ', 'UcLSNTElLt1cR-5I7_CQ0w', 'K487me6z_8P_6UPS7bCrIQ', 'NWr_69z4q0I7HzHUJ4fvVA', 'RyDue_eiTCbrsnb2S0BmNA', '-Ye2fcS1Jr1kieggVPZVkQ', 'z3s67k5ORelHfboZXK9wUw', 'TiTaLIW9YfLVIwznT9yEjw', 'J532l6SKfuGRaNguAg4xmw', 'AdHnRvQpXKNqACJXuoGu0A', 'yhiU5IhayhcCVJfNEFvC_g', 'GgVynHNvYizQ0_aj4HsgvA', 'lYY2opv1vhg0Bgh6qP15KQ', 'YOI9YVgBEdYcTmNpB4AbpQ', 'GUbAYQDzd8LRbCsQJNmLbA', 'TjF9p2xPZzbULGrQ-YEZ9A', '5I7ME5ApnfEmPt87Aw_nPQ', 'J2kEn0v1L_NtE9cqHkw_dA', 'hjmr174zvhLaGTAYt7HFlQ', 'FmA4PRS8yaxGxGetQUa4_w', 'qv_z53hWYkEkC5QP_GLAyA', 'cShxIjrNlpuEAEgWyorlpw', 'QIYjbMU3XsD5tkGhPZAJlw', 'egvfu_89QeJ-cf2NakR1pw', 'p9JURLnoKzKYBOFd87Y8bg', 'y1lM8aGTq49NFwDe3rqoLQ']

data = pd.read_csv("data\\data.csv")
data = data.drop(data.index[:2])
data = data[['Status', 'ResponseId', 'ReviewID1', 'ReviewID2','ReviewID3','ReviewID4','ReviewID5', 'ReviewID6',
            "AnnotationResults1", "AnnotationResults2", "AnnotationResults3", "AnnotationResults4", "AnnotationResults5", "AnnotationResults6",
            "deletedReviews1", "deletedReviews2", "deletedReviews3", "deletedReviews4", "deletedReviews5", "deletedReviews6"]]
with open("data\\reviews_lookup_new.json", "r") as file:
    reviews = json.load(file)

# rID = data["ReviewID1"][2] #fix?
# annotations = json.loads(data["AnnotationResults1"][2])['annotator_1']

# ann = annotations[0]['text']
# print(annotations)






def format_annotation(annotations, reviewID) -> dict:
    """Build a compact dict: review ID plus ordered list of attribute names from raw annotator_1 steps."""
    attibutes_arr = []
    for annotation in annotations:
        attibutes_arr.append(annotation['attribute'])
    result = {
        'reviewID': reviewID,
        'attribute': attibutes_arr
    }
    return result

def format_all_anns(data: pd.DataFrame) -> pd.DataFrame:
    """Scan all six review slots per response; return long-form rows for whitelisted review IDs."""
    result = pd.DataFrame(columns=['response_id', 'reviewID', 'attribute'])

    for _, row_data in data.iterrows():
        if row_data['Status'] == "Survey Preview":
            continue

        for i in range(1, 7):
            reviewID = str(row_data[f'ReviewID{i}']).strip().lstrip("'")
            if reviewID in review_ids:
                raw_annotations = row_data[f'AnnotationResults{i}']
                response_id = row_data['ResponseId']

                if pd.isna(raw_annotations):
                    continue

                parsed_annotations = json.loads(raw_annotations)
                annotations = parsed_annotations.get('annotator_1', [])
                formatted_data = format_annotation(annotations, reviewID)

                entry = {
                    'response_id': response_id,
                    'reviewID': reviewID,
                    'attribute': formatted_data['attribute']
                }
                result.loc[len(result)] = entry

    return result


def get_formatted_data():
    """Return (review_id -> text mapping, annotations DataFrame, raw filtered survey DataFrame)."""
    return reviews, format_all_anns(data), data





def review_counter(f: pd.DataFrame):
    """Build per-reviewID occurrence counts from the reviewID column; count is total rows iterated."""
    seen = dict()
    count = 0
    for i in f['reviewID']:
        if i in seen:
            seen[i] += 1
        else:
            seen[i] = 1
        count += 1