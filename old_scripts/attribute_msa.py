"""
attribute_msa.py
----------------
Aligns categorical attribute sequences from multiple annotators, computes a
gold standard label via two-phase set-based majority vote, and scores an NLP
pipeline's output against it.

Designed for tasks like: attribute identification in Yelp restaurant reviews,
where each annotation is an ordered sequence of attributes
e.g. ["Food", "Service", "Ambiance"].

Sections:
    1.  Data structures
    2.  Pairwise alignment (edit distance + traceback)
    3.  Progressive multiple sequence alignment
    4.  Column-wise majority vote (alignment visualisation / ACS only)
    5.  Set-based majority vote  → gold label  (order-invariant, any length)
    6.  Alignment confidence score
    7.  Pipeline evaluation (multiset F1 + normalised edit distance)
    8.  Corpus-level inter-rater reliability (Krippendorff's alpha)
    9.  Routing logic (auto-accept / flag / adjudicate)
    10. Demo
"""

from __future__ import annotations
from collections import Counter
from itertools import combinations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

# ---------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------

GAP = "—"                   # Gap token inserted during alignment
MAJORITY_THRESHOLD    = 0.5  # Fraction of annotators needed for majority vote
AUTO_ACCEPT_THRESHOLD = 0.8  # ACS >= this  → accept automatically
ADJUDICATE_THRESHOLD  = 0.5  # ACS <  this  → mandatory adjudication


# ---------------------------------------------------------------------------
# 1. Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Review:
    """One review with annotations from multiple annotators."""
    review_id:            str
    text:                 str
    annotations:          dict[str, list[str]]   # {"A1": ["Food", "Service", ...], ...}
    pipeline_output:      list[str] = field(default_factory=list)
    gold_label:           Optional[list[str]] = None
    alignment_confidence: Optional[float]    = None
    routing:              Optional[str]      = None  # "auto" | "flag" | "adjudicate"


# ---------------------------------------------------------------------------
# 2. Pairwise Alignment
# ---------------------------------------------------------------------------

def edit_distance_align(s1: list[str], s2: list[str]) -> tuple[list[str], list[str]]:
    """
    Align two attribute sequences using edit distance (Levenshtein).
    Returns two gap-padded sequences of equal length.

    Costs: match=0, insert/delete=1, substitute=1.
    Gaps are inserted where one sequence is missing an attribute.
    """
    m, n = len(s1), len(s2)

    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],        # delete from s1 (gap in s2)
                    dp[i][j - 1],        # delete from s2 (gap in s1)
                    dp[i - 1][j - 1],    # substitution
                )

    a1, a2 = [], []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and s1[i - 1] == s2[j - 1]:
            a1.append(s1[i - 1]); a2.append(s2[j - 1])
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            a1.append(s1[i - 1]); a2.append(GAP)
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            a1.append(GAP); a2.append(s2[j - 1])
            j -= 1
        else:
            a1.append(s1[i - 1]); a2.append(s2[j - 1])
            i -= 1; j -= 1

    return list(reversed(a1)), list(reversed(a2))


def pairwise_edit_distance(s1: list[str], s2: list[str]) -> int:
    """Raw edit distance between two sequences (no traceback)."""
    m, n = len(s1), len(s2)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return int(dp[m][n])

def collapse_consecutive(seq: list[str]) -> list[str]:
    """
    Remove consecutive duplicate attributes from a single annotation sequence.
    e.g. ['A', 'A', 'A', 'C', 'D']  →  ['A', 'C', 'D']
         ['A', 'C', 'A']             →  ['A', 'C', 'A']  (non-consecutive: preserved)
    """
    if not seq:
        return []
    return [token for i, token in enumerate(seq)
            if i == 0 or token != seq[i - 1]]

# ---------------------------------------------------------------------------
# 3. Progressive Multiple Sequence Alignment
# ---------------------------------------------------------------------------

def _merge_gap_pattern(existing_aligned: list[list[str]],
                       ref_before: list[str],          # ← ADD THIS
                       ref_with_gaps: list[str]) -> list[list[str]]:
    updated = []
    for seq in existing_aligned:
        new_seq = []
        seq_idx = 0
        ref_idx = 0
        for token in ref_with_gaps:
            if ref_idx < len(ref_before) and token == ref_before[ref_idx]:
                new_seq.append(seq[seq_idx])
                seq_idx += 1
                ref_idx += 1
            else:
                new_seq.append(GAP)
        updated.append(new_seq)
    return updated


def choose_center_name(sequences: dict[str, list[str]]) -> str:
    """
    Pick the sequence that minimises total pairwise edit distance to all
    others — this makes the best MSA anchor regardless of length.
    """
    names = list(sequences.keys())
    return min(
        names,
        key=lambda a: sum(
            pairwise_edit_distance(sequences[a], sequences[b])
            for b in names if b != a
        )
    )


def progressive_align(sequences: dict[str, list[str]]) -> tuple[list[str], list[list[str]]]:
    """
    Progressive MSA over a dict of annotator sequences.

    Strategy:
        1. Choose the center sequence (min total pairwise distance) as anchor.
        2. Align each remaining sequence against the current reference.
        3. Propagate any new gaps across all previously aligned sequences.

    Returns:
        names   : annotator names in alignment order
        aligned : gap-padded rows, all the same length
    """
    if not sequences:
        return [], []

    center    = choose_center_name(sequences)
    remaining = [k for k in sequences if k != center]
    names     = [center] + remaining
    seqs      = [sequences[k] for k in names]

    aligned = [list(seqs[0])] 
    for i in range(1, len(seqs)):
        ref = aligned[0]
        a_ref, a_new = edit_distance_align(ref, seqs[i])
        aligned = _merge_gap_pattern(aligned, ref, a_ref)
        aligned.append(a_new)

    return names, aligned


def print_alignment(names: list[str], aligned: list[list[str]]) -> None:
    """Pretty-print the aligned matrix."""
    col_width = max(len(tok) for seq in aligned for tok in seq) + 2
    print("\nAlignment:")
    for name, seq in zip(names, aligned):
        row = " | ".join(tok.center(col_width) for tok in seq)
        print(f"  {name:4s}: {row}")
    print()


# ---------------------------------------------------------------------------
# 4. Column-wise Majority Vote  (alignment visualisation / ACS only)
# ---------------------------------------------------------------------------

def column_majority_vote(names: list[str],
                          aligned: list[list[str]],
                          threshold: float = MAJORITY_THRESHOLD
                          ) -> tuple[list[str], list[dict]]:
    """
    Column-wise vote on the aligned matrix.

    NOTE: This is used only for alignment visualisation and to produce
    column_stats for verbose output.  The canonical gold label is computed
    by majority_vote_set_based() which is order-invariant and works correctly
    for any sequence length or attribute ordering.
    """
    n_annotators = len(aligned)
    n_cols       = len(aligned[0]) if aligned else 0
    gold         = []
    column_stats = []

    for col in range(n_cols):
        column = [aligned[i][col] for i in range(n_annotators)]
        counts = Counter(column)
        top_label, top_count = counts.most_common(1)[0]

        stat = {
            "column":            col,
            "votes":             dict(counts),
            "majority_label":    top_label,
            "majority_fraction": top_count / n_annotators,
            "accepted":          False,
            "conflicted":        False,
        }

        if top_count / n_annotators >= threshold:
            stat["accepted"] = True
            if top_label != GAP:
                gold.append(top_label)
        else:
            stat["conflicted"] = True

        column_stats.append(stat)

    return gold, column_stats


# ---------------------------------------------------------------------------
# 5. Set-based Majority Vote → Gold Label  (order-invariant, any length)
# ---------------------------------------------------------------------------

def majority_vote_set_based(sequences: dict[str, list[str]],
                              threshold: float = MAJORITY_THRESHOLD
                              ) -> tuple[list[str], list[dict]]:
    """
    Two-phase gold label resolution that works for any sequence length and
    any attribute ordering across annotators.

    Phase 1 — Presence vote:
        For each unique attribute, count how many annotators included it
        (de-duplicating within each annotator so repeated mentions count once).
        Attributes that appear in >= threshold fraction of annotators are kept.

    Phase 2 — Order resolution:
        Sort the winning attributes by their median first-occurrence position
        across the annotators who listed them.  This recovers a canonical
        ordering without being thrown off by a single outlier.

    Returns:
        gold_label   : the resolved, ordered attribute sequence
        attr_stats   : per-attribute vote breakdown for inspection
    """
    n = len(sequences)

    # Phase 1: presence vote
    presence: Counter = Counter()
    for seq in sequences.values():
        for attr in dict.fromkeys(seq):   # dict.fromkeys preserves order, deduplicates
            presence[attr] += 1

    majority_attrs = {attr for attr, count in presence.items()
                      if count / n >= threshold}

    # Phase 2: order by median first-occurrence position
    def median_first_pos(attr: str) -> float:
        positions = []
        for seq in sequences.values():
            deduped = list(dict.fromkeys(seq))
            if attr in deduped:
                positions.append(deduped.index(attr))
        return sum(positions) / len(positions) if positions else float("inf")

    gold = sorted(majority_attrs, key=median_first_pos)

    attr_stats = [
        {
            "attribute":         attr,
            "count":             presence[attr],
            "fraction":          round(presence[attr] / n, 3),
            "in_gold":           attr in majority_attrs,
        }
        for attr in sorted(presence, key=lambda a: -presence[a])
    ]

    return gold, attr_stats


# ---------------------------------------------------------------------------
# 6. Alignment Confidence Score
# ---------------------------------------------------------------------------

def alignment_confidence_score(names: list[str],
                                 aligned: list[list[str]],
                                 penalize_gaps: bool = True) -> float:
    """
    Average majority fraction across alignment columns.

    Args:
        penalize_gaps : if True, gap-majority columns are included in the
                        average (dragging the score down for fragmented
                        alignments).  Set False to score only informative
                        columns.

    Returns:
        score in [0, 1], where 1.0 = perfect column-wise agreement.
    """
    n_annotators = len(aligned)
    if n_annotators == 0:
        return 0.0

    scores = []
    for col in range(len(aligned[0])):
        column = [aligned[i][col] for i in range(n_annotators)]
        counts = Counter(column)
        top_label, top_count = counts.most_common(1)[0]
        if not penalize_gaps and top_label == GAP:
            continue
        scores.append(top_count / n_annotators)

    return float(np.mean(scores)) if scores else 0.0


def pre_alignment_confidence(sequences: dict[str, list[str]]) -> float:
    """
    Fast pre-alignment check: 1 - mean normalised pairwise edit distance.
    Returns a score in [0, 1] where 1.0 = all sequences identical.
    """
    seqs = list(sequences.values())
    if len(seqs) < 2:
        return 1.0

    distances = []
    for s1, s2 in combinations(seqs, 2):
        dist = pairwise_edit_distance(s1, s2)
        denom = max(len(s1), len(s2))
        distances.append(dist / denom if denom > 0 else 0.0)

    return 1.0 - float(np.mean(distances))


# ---------------------------------------------------------------------------
# 7. Pipeline Evaluation
# ---------------------------------------------------------------------------

def multiset_f1(predicted: list[str], gold: list[str]) -> dict[str, float]:
    """
    Multiset precision, recall, and F1.
    Uses Counter intersection so duplicate attributes are handled correctly.
    Order is ignored — evaluates which attributes were identified.
    """
    p = Counter(predicted)
    g = Counter(gold)
    tp = sum((p & g).values())
    fp = sum((p - g).values())
    fn = sum((g - p).values())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)

    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def normalized_edit_distance(predicted: list[str], gold: list[str]) -> float:
    """
    Edit distance normalised by the longer sequence length.
    0.0 = identical, 1.0 = completely different.
    Captures ordering errors that multiset-F1 misses.
    """
    dist  = pairwise_edit_distance(predicted, gold)
    denom = max(len(predicted), len(gold))
    return dist / denom if denom > 0 else 0.0


def evaluate_pipeline(review: Review) -> dict:
    """Evaluate the NLP pipeline output against the gold label for one review."""
    if review.gold_label is None:
        raise ValueError(f"Review {review.review_id} has no gold label yet.")

    f1_scores = multiset_f1(review.pipeline_output, review.gold_label)
    ned = normalized_edit_distance(review.pipeline_output, review.gold_label)

    return {
        "review_id":                review.review_id,
        **f1_scores,
        "normalized_edit_distance": ned,
    }


def corpus_evaluation(reviews: list[Review]) -> dict:
    """Aggregate pipeline evaluation metrics across all reviews."""
    results = [evaluate_pipeline(r) for r in reviews if r.gold_label is not None]

    return {
        "n_reviews":                     len(results),
        "macro_precision":               round(float(np.mean([r["precision"] for r in results])), 4),
        "macro_recall":                  round(float(np.mean([r["recall"]    for r in results])), 4),
        "macro_f1":                      round(float(np.mean([r["f1"]        for r in results])), 4),
        "mean_normalized_edit_distance": round(float(np.mean([r["normalized_edit_distance"] for r in results])), 4),
    }


# ---------------------------------------------------------------------------
# 8. Inter-Rater Reliability — Krippendorff's Alpha
# ---------------------------------------------------------------------------

def krippendorff_alpha(reviews: list[Review]) -> float:
    """
    Krippendorff's alpha using normalised edit distance as the metric.

    Formula:  alpha = 1 - D_o / D_e

    D_o = mean pairwise distance between annotators on the SAME review
          (observed disagreement).
    D_e = mean pairwise distance between annotators on DIFFERENT reviews
          (expected / chance disagreement).

    Returns alpha in (-inf, 1]:
        1.0  = perfect agreement
        0.0  = chance-level agreement
        <0   = worse than chance
        >= 0.667 generally acceptable
        >= 0.800 strong
    """
    all_pairs_within: list[float] = []

    for review in reviews:
        seqs = list(review.annotations.values())
        for s1, s2 in combinations(seqs, 2):
            dist  = pairwise_edit_distance(s1, s2)
            denom = max(len(s1), len(s2))
            all_pairs_within.append(dist / denom if denom > 0 else 0.0)

    if not all_pairs_within:
        return 1.0

    D_o = float(np.mean(all_pairs_within))

    # Expected disagreement: cross-review pairs only
    review_seqs = [list(r.annotations.values()) for r in reviews]
    across_pairs: list[float] = []
    for i, pool_i in enumerate(review_seqs):
        for j, pool_j in enumerate(review_seqs):
            if i == j:
                continue
            for s1 in pool_i:
                for s2 in pool_j:
                    dist  = pairwise_edit_distance(s1, s2)
                    denom = max(len(s1), len(s2))
                    across_pairs.append(dist / denom if denom > 0 else 0.0)

    D_e = float(np.mean(across_pairs)) if across_pairs else 1.0

    return 1.0 if D_e == 0 else float(1 - D_o / D_e)


# ---------------------------------------------------------------------------
# 9. Routing Logic
# ---------------------------------------------------------------------------

def route(acs: float) -> str:
    """
    Route a review based on its alignment confidence score (ACS).

        ACS >= AUTO_ACCEPT_THRESHOLD  → "auto"       (accept gold label)
        ACS >= ADJUDICATE_THRESHOLD   → "flag"        (human review recommended)
        ACS <  ADJUDICATE_THRESHOLD   → "adjudicate"  (mandatory human review)
    """
    if acs >= AUTO_ACCEPT_THRESHOLD:
        return "auto"
    elif acs >= ADJUDICATE_THRESHOLD:
        return "flag"
    else:
        return "adjudicate"


# ---------------------------------------------------------------------------
# 10. Main Pipeline — Process a Single Review
# ---------------------------------------------------------------------------

def process_review(review: Review, verbose: bool = True) -> Review:
    """
    Full pipeline for one review:
        1. Pre-alignment confidence check
        2. Progressive MSA  (visualisation + ACS)
        3. Set-based majority vote  → gold label  (order-invariant)
        4. Alignment confidence score
        5. Routing decision
        6. Pipeline evaluation (if pipeline_output is set)
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Review: {review.review_id}")
        print(f"Text:   {review.text}")
        print("\nAnnotations:")
        for name, seq in review.annotations.items():
            print(f"  {name}: {seq}")

    
    # Step 0 — Collapse consecutive duplicate attributes in raw annotations
    review.annotations = {
        name: collapse_consecutive(seq)
        for name, seq in review.annotations.items()
    }

    if verbose:
        print("\nAnnotations (after collapsing consecutive duplicates):")
        for name, seq in review.annotations.items():
            print(f"  {name}: {seq}")

    # Step 1 — Pre-alignment confidence
    pre_acs = pre_alignment_confidence(review.annotations)
    if verbose:
        print(f"\nPre-alignment confidence: {pre_acs:.3f}")   # ← was missing

    # Step 2 — Progressive MSA (for visualisation and ACS only)
    names, aligned = progressive_align(review.annotations)
    if verbose:
        print_alignment(names, aligned)
        _, column_stats = column_majority_vote(names, aligned)
        print("Column stats (alignment view):")
        for stat in column_stats:
            flag = "  ⚠ CONFLICTED" if stat["conflicted"] else ""
            print(f"  Col {stat['column']}: {stat['votes']} "
                  f"→ '{stat['majority_label']}' "
                  f"({stat['majority_fraction']:.0%}){flag}")

    # Step 3 — Set-based majority vote → gold label
    gold, attr_stats = majority_vote_set_based(review.annotations)
    review.gold_label = gold

    if verbose:
        print("\nAttribute presence vote:")
        for s in attr_stats:
            marker = "✓" if s["in_gold"] else "✗"
            print(f"  {marker} {s['attribute']:20s} {s['count']} annotators "
                  f"({s['fraction']:.0%})")
        print(f"\nGold label: {gold}")

    # Step 4 — Alignment confidence score
    acs = alignment_confidence_score(names, aligned)
    review.alignment_confidence = acs
    if verbose:
        print(f"Alignment confidence score: {acs:.3f}")

    # Step 5 — Routing
    review.routing = route(acs)
    if verbose:
        print(f"Routing decision: {review.routing.upper()}")

    # Step 6 — Pipeline evaluation
    if review.pipeline_output and review.gold_label:
        metrics = evaluate_pipeline(review)
        if verbose:
            print(f"\nPipeline output: {review.pipeline_output}")
            print(f"  Multiset F1:               {metrics['f1']:.3f} "
                  f"(P={metrics['precision']:.3f}, R={metrics['recall']:.3f})")
            print(f"  Normalized edit distance:  {metrics['normalized_edit_distance']:.3f}")

    return review


# ---------------------------------------------------------------------------
# 11. Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    reviews = [
        Review(
            review_id="R001",
            text="Great food but the service was slow. Loved the ambiance though!",
            annotations={
                "A1": ["Food", "Service", "Ambiance"],
                "A2": ["Food", "Ambiance", "Service"],
                "A3": ["Food", "Service", "Ambiance"],
            },
            pipeline_output=["Food", "Service", "Ambiance"],
        ),
        Review(
            review_id="R002",
            text="Overpriced for what you get. Food was decent, had to wait forever.",
            annotations={
                "A1": ["Food", "Service", "Ambiance", "Price"],
                "A2": ["Food", "Ambiance", "Price", "Wait Time"],
                "A3": ["Food", "Service", "Price"],
            },
            pipeline_output=["Food", "Price", "Wait Time"],
        ),
        Review(
            review_id="R003",
            text="Terrible experience. Bad service, bad food, bad everything.",
            annotations={
                "A1": ["Service", "Food"],
                "A2": ["Ambiance", "Price"],
                "A3": ["Food", "Service", "Wait Time"],
            },
            pipeline_output=["Food", "Service"],
        ),
        Review(
            review_id="R004",
            text="Complex review with many attributes in different orders.",
            annotations={
                "A1": ["Food", "Service", "Portion Size", "Ambiance", "Price", "Wait Time"],
                "A2": ["Food", "Ambiance", "Service", "Price", "Cleanliness", "Wait Time"],
                "A3": ["Wait Time", "Service", "Price", "Ambiance", "Wait Time", "Parking"],
                "A4": ["Food", "Service", "Ambiance", "Price", "Wait Time", "Noise Level"],
            },
            pipeline_output=["Food", "Service", "Price"],
        ),
    ]

    for review in reviews:
        process_review(review, verbose=True)

    print(f"\n{'='*60}")
    print("CORPUS-LEVEL EVALUATION")
    corpus_metrics = corpus_evaluation(reviews)
    for k, v in corpus_metrics.items():
        print(f"  {k}: {v}")

    alpha = krippendorff_alpha(reviews)
    print(f"\nKrippendorff's Alpha (edit distance): {alpha:.3f}")
    if alpha >= 0.8:
        print("  → Strong agreement")
    elif alpha >= 0.667:
        print("  → Acceptable agreement")
    else:
        print("  → Low agreement — consider revising annotation guidelines")

    print("\nRouting Summary:")
    for r in reviews:
        print(f"  {r.review_id}: ACS={r.alignment_confidence:.2f} → {r.routing.upper()}")