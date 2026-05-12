# Data retrieval — restaurant review annotations

Tools for working with Qualtrics-style survey exports where annotators label **ordered attribute sequences** on restaurant reviews (for example, which themes appear and in what order). The repo loads raw CSVs, normalizes annotations, scores inter-annotator agreement, sanity-checks a fixed **control** review, and runs a multiple-sequence alignment (MSA) pipeline to suggest consensus sequences and confidence scores.

---

## Requirements and setup

- **Python 3.10+** (type hints such as `list[str]` and patterns in `attribute_msa_fixed.py` assume a recent interpreter).
- Install dependencies from the project root:

```bash
python -m venv venv
```

On Windows:

```powershell
.\venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux:

```bash
source venv/bin/activate
pip install -r requirements.txt
```

**Third-party packages** (see `requirements.txt`): `pandas`, `numpy`, `rapidfuzz`. The legacy pairwise MSA used by `metrics.msa()` lives under `old_scripts/` and uses `numpy` only.

---

## Input data layout

All scripts assume you run them from the **repository root** unless you change hard-coded paths.

| Path | Used by | Description |
|------|---------|-------------|
| `data/data.csv` | Nearly everything | Survey export. The first two rows are dropped (metadata/header rows). Expect columns such as `Status`, `ResponseId`, `ReviewID1`–`ReviewID6`, `AnnotationResults1`–`AnnotationResults6`. |
| `data/reviews_lookup_new.json` | `csv_parser.py`, `analyzer.py` | JSON object mapping review IDs (strings) to full review text. |

**Annotation JSON shape:** cells in `AnnotationResults*` are expected to parse as JSON with an `annotator_1` key whose value is a list of objects, each with at least an `attribute` field (and optionally `text`). Example:

```json
{"annotator_1": [{"attribute": "Quality of food", "text": "..."}, ...]}
```

**Paths on disk:** some modules use `data/data.csv` or `data//data.csv`; `csv_parser.py` uses `data\data.csv` (Windows-style). If you are on Linux or macOS, symlink or normalize paths in code if imports fail.

---

## How the pieces fit together

1. **Ingest:** `data_cleaner.py` or `csv_parser.py` turn the wide survey CSV into tables you can analyze.
2. **Quality:** `control_sanity_check.py` checks whether annotators hit the intended attributes on the synthetic control review.
3. **Agreement / consensus:** `metrics.py` implements pairwise scores; `attribute_msa_fixed.py` aligns many annotators and derives gold labels and routing; `analyzer.py` batches those ideas across reviews that have enough annotators.

---

## File-by-file usage

### `csv_parser.py`

**Role:** Load `data/data.csv`, filter to a built-in **allowlist** of `review_ids`, parse `annotator_1` JSON for each of six review slots per respondent, and join with `reviews_lookup_new.json`.

**Important behavior:** Importing the module **immediately** reads the CSV and JSON and builds an in-memory `data` frame. There is no CLI; it is a library plus side effects on import.

**Primary API:**

- `get_formatted_data()` → returns a tuple `(reviews, annotations_df, raw_df)`:
  - `reviews`: `dict[str, str]` — review ID to full text.
  - `annotations_df`: columns `response_id`, `reviewID`, `attribute` (where `attribute` is a **list** of attribute names in order).
  - `raw_df`: the filtered wide survey slice used internally.

**Other helpers:**

- `format_annotation(annotations, reviewID)` — given the raw `annotator_1` list and a review ID, returns `{"reviewID": ..., "attribute": [...]}`.
- `format_all_anns(data)` — same logic as the module uses to build the long table; pass a compatible `DataFrame` if you construct one yourself.
- `review_counter(f)` — given a frame with a `reviewID` column, returns counts per ID (implementation builds a `seen` dict; useful for quick coverage checks in a REPL).

**Extending the corpus:** To include new reviews, append their IDs to the `review_ids` list at the top of `csv_parser.py`.

---

### `data_cleaner.py`

**Role:** Alternative flattening pass: one output row per (respondent, review slot) with human-readable strings, not restricted to the `csv_parser` allowlist.

**How to run:**

```bash
python data_cleaner.py
```

**Inputs:** `data/data.csv` (via `data//data.csv`). Skips rows whose `Status` is `Survey Preview`. Expects `Review{i}`, `ReviewID{i}`, and `AnnotationResults{i}` for `i` in 1..6.

**Output:** `cleaned_annotations.csv` with columns:

- `review_id`, `review_content`, `subject_id`
- `attribute_sequence` — attributes joined with ` → `
- `text_selections` — `attribute: "snippet"` fragments joined with ` | `

**When to use:** Handy for spreadsheets or qualitative review of what each subject did on each review. Use `csv_parser` + `analyzer` when you need list-shaped attributes and the MSA/metrics stack.

---

### `metrics.py`

**Role:** Pure functions comparing **two** ordered attribute sequences (lists of strings).

**How to use:** Import and call; there is no `if __name__ == "__main__"` workflow.

```python
import metrics

metrics.set_f1(["Food", "Service"], ["Service", "Food"])       # keys: precision, recall, f1
metrics.rouge2(seq1, seq2)                                     # precision, recall, f1 on bigrams
metrics.rougeL(seq1, seq2)                                     # LCS-based precision, recall, f1
metrics.kendall_tauB(seq1, seq2)                               # keys: tau_b
metrics.levenstien(seq1, seq2)                                 # keys: similarity (0–1)
metrics.msa(seq1, seq2)                                        # legacy pairwise MSA; keys: similarity, aligned_seq1, aligned_seq2
```

**Note:** `set_f1` prints to stdout in some empty-sequence edge cases (`E1` / `E2`). For `control_sanity_check`, the second argument is often a **set** of ground-truth labels; `set_f1` treats iterables as sequences, so that usage is supported.

**Dependency:** `metrics.msa()` imports `progressive_align` and `alignment_confidence_score` from `old_scripts.attribute_msa`.

---

### `attribute_msa_fixed.py`

**Role:** Full MSA-oriented pipeline: progressive alignment, column-wise votes (visualization / ACS), set-based majority vote for presence, alignment confidence score (ACS), routing (`auto` / `flag` / `adjudicate`), optional pipeline evaluation, corpus metrics, and a demo `Review` list.

**How to run the built-in demo:**

```bash
python attribute_msa_fixed.py
```

This prints verbose alignment and summary statistics for several hard-coded example reviews.

**Typical programmatic use:**

```python
from attribute_msa_fixed import Review, process_review

review = Review(
    review_id="R001",
    text="Full review text here.",
    annotations={"A1": ["Food", "Service"], "A2": ["Service", "Food"]},
    pipeline_output=[],  # optional; if non-empty, evaluation metrics print when verbose=True
)
result = process_review(review, verbose=True)
# result.gold_label, result.alignment_confidence, result.routing, etc.
```

**Other exports you may call:** `corpus_evaluation`, `krippendorff_alpha`, `progressive_align`, `majority_vote_set_based`, `alignment_confidence_score`, and others (see docstrings in the file).

---

### `analyzer.py`

**Role:** Uses `get_formatted_data()` then computes, per review ID, either aggregated pairwise metrics across annotators or MSA-based consensus rows.

**Important:** Importing `analyzer` calls `get_formatted_data()`, so **`data/data.csv` and `data/reviews_lookup_new.json` must exist** or the import fails.

**Functions:**

| Function | What it does |
|----------|----------------|
| `get_metrics_for_review(reviewID)` | For one review, all unordered annotator pairs: runs `metrics` functions and returns one dict with means/medians/stds per metric plus annotator `count`. |
| `get_metrics_speadsheet()` | Writes `review_metrics.csv` for every `reviewID` with **at least five** annotation rows (note the spelling `speadsheet` in code). |
| `get_msa_spreadsheet()` | Writes `review_msa.csv`: for the same reviews (≥5 annotators), runs `process_review(..., verbose=False)` and stores gold `sequence`, `acs_score`. The special ID `control` uses a fixed canned review string defined in this file instead of `reviews[reviewID]`. |
| `get_full_msa(reviewID)` | Pretty-prints one review through `process_review(..., verbose=True)`. Expects `reviewID` in `reviews` (not suitable for `control` unless that key exists in the JSON). |

**Default CLI:** `python analyzer.py` calls `get_full_msa("TiTaLIW9YfLVIwznT9yEjw")`. To export CSVs, run from a small snippet or REPL:

```python
import analyzer
analyzer.get_metrics_speadsheet()
analyzer.get_msa_spreadsheet()
```

---

### `control_sanity_check.py`

**Role:** For survey slots where `ReviewID*` equals **`control`**, parse annotations and score multiset overlap against a fixed `GROUND_TRUTH` list (location, parking, service, cleanliness, food, menu variety, price) using `set_f1`.

**How to run:**

```bash
python control_sanity_check.py
```

This writes `control_review_sanity_check.csv` via `get_results_csv()`.

**Programmatic:** After import (which loads `data/data.csv` and fills `results_df`), call `get_results_df()` for the sorted `DataFrame`, or `get_results_csv()` to refresh the file.

**Output columns:** `response_id`, `actual_annotation`, `set_f1_score` (low scores may indicate misunderstanding or inattentive responses on the control item).

---

### `old_scripts/attribute_msa.py`

**Role:** Earlier implementation of progressive alignment and alignment confidence. Retained because `metrics.msa()` re-exports that behavior for **two** sequences.

**How to use:** Normally you do not run this file directly. Install the same dependencies as the rest of the project and keep the package import path valid (`old_scripts` next to `metrics.py`).

---

## Output artifacts (quick reference)

| Artifact | Produced by |
|----------|----------------|
| `cleaned_annotations.csv` | `data_cleaner.py` |
| `control_review_sanity_check.csv` | `control_sanity_check.py` (`__main__`) |
| `review_metrics.csv` | `analyzer.get_metrics_speadsheet()` |
| `review_msa.csv` | `analyzer.get_msa_spreadsheet()` |

---

## Troubleshooting

- **`FileNotFoundError` on CSV or JSON:** Run commands from the repo root, or edit paths in the relevant module.
- **`KeyError` for a review ID in `analyzer.get_full_msa`:** That ID must exist in `reviews_lookup_new.json`. Use `get_msa_spreadsheet()` logic for `control`, which uses embedded text.
- **Empty outputs:** Confirm `AnnotationResults*` cells contain valid JSON with a non-empty `annotator_1` list, and that `Status` is not excluding real responses.

If you want POSIX-friendly paths everywhere, consider standardizing on `pathlib.Path("data") / "data.csv"` in a follow-up change.
