"""Batch inter-annotator metrics and MSA gold labels from survey annotation data."""

import pandas as pd
from csv_parser import get_formatted_data
import metrics
from attribute_msa_fixed import Review, process_review

reviews, annoations, _ = get_formatted_data()

def get_metrics_for_review(reviewID):
    """Compute mean, median, std for all metrics for a single review."""
    
    def compute_stats(values):
        """Return (mean, median, sample std) for numeric values, or (None, None, None) if empty."""
        s = pd.Series(values, dtype="float64").dropna()
        if s.empty:
            return None, None, None
        mean_val = s.mean()
        median_val = s.median()
        std_val = s.std(ddof=1) if len(s) > 1 else 0.0
        return mean_val, median_val, std_val
    
    review_annotations = annoations[annoations['reviewID'] == reviewID]
    
    set_f1_f1_vals = []
    rouge2_f1_vals = []
    rougeL_f1_vals = []
    kendall_tauB_vals = []
    levenstien_vals = []
    
    for i in range(len(review_annotations)):
        for j in range(i + 1, len(review_annotations)):
            set_f1 = metrics.set_f1(review_annotations.iloc[i]['attribute'], review_annotations.iloc[j]['attribute'])
            rouge2 = metrics.rouge2(review_annotations.iloc[i]['attribute'], review_annotations.iloc[j]['attribute'])
            rougeL = metrics.rougeL(review_annotations.iloc[i]['attribute'], review_annotations.iloc[j]['attribute'])
            kendall_tauB = metrics.kendall_tauB(review_annotations.iloc[i]['attribute'], review_annotations.iloc[j]['attribute'])
            levenstien = metrics.levenstien(review_annotations.iloc[i]['attribute'], review_annotations.iloc[j]['attribute'])
            
            set_f1_f1_vals.append(set_f1['f1'])
            rouge2_f1_vals.append(rouge2['f1'])
            rougeL_f1_vals.append(rougeL['f1'])
            kendall_tauB_vals.append(kendall_tauB['tau_b'])
            levenstien_vals.append(levenstien['similarity'])
    
    row = {"review_id": reviewID, "count": len(review_annotations)}
    
    for metric_name, values in [
        ("set_f1_f1", set_f1_f1_vals),
        ("rouge_2_f1", rouge2_f1_vals),
        ("rouge_L_f1", rougeL_f1_vals),
        ("kendall_tauB", kendall_tauB_vals),
        ("levenstien", levenstien_vals),
    ]:
        mean_val, median_val, std_val = compute_stats(values)
        row[f"{metric_name}_mean"] = mean_val
        row[f"{metric_name}_median"] = median_val
        row[f"{metric_name}_std"] = std_val
    
    return row

control = "The restaurant is right next to the central train station, so it was very easy to find. There was plenty of parking in the lot across the street. We hadn't made a reservation, but we were seated within two minutes of arriving. Our server greeted us immediately and checked in regularly throughout the meal. The dining area was spotless — clean tables, clean floors, clean restrooms. The food was fresh and well-prepared. The menu had a solid variety of options to choose from. Prices were fair for what we received."

def get_metrics_speadsheet():
    """Write review_metrics.csv: pairwise metric stats for every review with at least five annotations."""
    results = []
    review_counts = annoations['reviewID'].value_counts()
    valid_review_ids = review_counts[review_counts >= 5].index
    
    for reviewID in valid_review_ids:
        row = get_metrics_for_review(reviewID)
        results.append(row)
    df = pd.DataFrame(results)
    df.to_csv("review_metrics.csv", index=False)


def get_msa_spreadsheet():
    """Write review_msa.csv: MSA-derived gold sequence and alignment confidence per review (>=5 annotators)."""
    msa_results = []
    
    review_counts = annoations['reviewID'].value_counts()
    valid_review_ids = review_counts[review_counts >= 5].index
    
    for reviewID in valid_review_ids:
        review_per_id = annoations[annoations['reviewID'] == reviewID]
        annotation_lists = review_per_id['attribute'].tolist()
        annotations_dict = {f"A{i+1}": seq for i, seq in enumerate(annotation_lists)}
        if reviewID == 'control':
            review = Review (
            review_id = reviewID,
            text = control,
            annotations= annotations_dict
            )
        else:
            review = Review (
            review_id = reviewID,
            text = reviews[reviewID],
            annotations= annotations_dict
            )
        result = process_review(review, verbose=False)
        msa_result = {
            'reviewID': reviewID,
            'sequence': result.gold_label,
            'acs_score': result.alignment_confidence
        }
        msa_results.append(msa_result)
    msa_df = pd.DataFrame(msa_results)
    msa_df.to_csv("review_msa.csv", index = False)


def get_full_msa(reviewID:str):
    """Run the full MSA pipeline for one review ID with verbose logging (for inspection, no file output)."""
    review_per_id = annoations[annoations['reviewID'] == reviewID]
    annotation_lists = review_per_id['attribute'].tolist()
    annotations_dict = {f"A{i+1}": seq for i, seq in enumerate(annotation_lists)}
    review = Review (
        review_id = reviewID,
        text = reviews[reviewID],
        annotations= annotations_dict
        )
    result = process_review(review, verbose=True)




if __name__ == "__main__":
    get_full_msa("TiTaLIW9YfLVIwznT9yEjw")
