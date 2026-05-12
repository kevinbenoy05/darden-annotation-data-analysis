from collections import Counter
from rapidfuzz.distance import Levenshtein
from old_scripts.attribute_msa import progressive_align, alignment_confidence_score

"""
set F1: Measures whether the same attributes appear anywhere (ignores order). This is a necessary but not sufficient condition for alignment between two sequences
Rouge 1
Rouge 2
ROUGE-L: order aware but gap friendly
Kandall's tau: measures pairwise order agreement
Normalized edit similarity (basically Levenshtein distance I mentioned earlier): penalizes missing, additional, or changed items
"""


def set_f1(seq1, seq2):
    """Multiset-style precision, recall, and F1 over attribute identity (order ignored)."""
    if len(seq1) == 0 and len(seq2) == 0:
        print("E1")
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    if len(seq1) == 0 or len(seq2) == 0:
        print("E2")
        return {'precision': 0, 'recall': 0, 'f1': 0}
    seq1_counts = Counter(seq1)
    seq2_counts = Counter(seq2)
    intersection = 0
    for a in seq1_counts:
        if a in seq2_counts:
            intersection += min(seq1_counts[a], seq2_counts[a])
    precision = intersection / len(seq1)
    recall = intersection / len(seq2)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def rouge2(seq1, seq2):
    """ROUGE-2 F1 over consecutive attribute bigrams (order-sensitive at the pair level)."""
    def bigrams(seq):
        """Return ordered bigrams as (token_i, token_{i+1}) tuples."""
        bigrams = []
        for i in range(len(seq)-1):
            bigrams.append((seq[i], seq[i+1]))
        return bigrams
    seq1_bigrams = bigrams(seq1)
    seq2_bigrams = bigrams(seq2)
    if len(seq1_bigrams) == 0 and len(seq2_bigrams) == 0:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    if len(seq1_bigrams) == 0 or len(seq2_bigrams) == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    seq1_counter = Counter(seq1_bigrams)
    seq2_counter = Counter(seq2_bigrams)
    intersections = 0
    for b in seq1_counter:
        if b in seq2_counter:
            intersections += min(seq1_counter[b], seq2_counter[b])
    precision = intersections / len(seq1_bigrams)
    recall = intersections / len(seq2_bigrams)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def rougeL(seq1, seq2):
    """ROUGE-L style longest common subsequence F1 between two attribute sequences."""
    if not seq1 or not seq2:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    dp = [[0 for col in range(len(seq2) + 1)] for row in range(len(seq1) + 1)]
    for i in range(1, len(seq1) + 1):
        for j in range(1, len(seq2) + 1):
            if seq1[i-1] == seq2[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    p = dp[len(seq1)][len(seq2)]/len(seq1)
    r = dp[len(seq1)][len(seq2)]/len(seq2)
    f1 = 0.0
    if p + r !=  0:
        f1 = (2 * p * r)/(p+r)
    return {
        'precision': p, 
        'recall': r, 
        'f1': f1
        }

def kendall_tauB(sequence1, sequence2):
    """Kendall tau-b style rank agreement on matched attributes (duplicates disambiguated with suffixes)."""
    if not sequence1 or not sequence2:
        return {'tau_b': 0.0}
    def make_seq_unique(seq):
        """Suffix repeated labels so each token is unique for rank comparison (mutates seq in place)."""
        seen = dict()
        for i in range(len(seq)):
            orig = seq[i]
            if orig not in seen:
                seq[i] =f"{seq[i]}_1"
                seen[orig] = 1
            else:
                seen[orig] += 1
                seq[i] = f"{seq[i]}_{seen[seq[i]]}"
        return seq
    seq1 = make_seq_unique(sequence1.copy())
    seq2 = make_seq_unique(sequence2.copy())
    mappings = []
    concordant = 0
    discordant = 0
    for i in seq1:
        if i in seq2:
            mappings.append([i, seq1.index(i), seq2.index(i)])
    if len(mappings) < 2:
        return {'tau_b': 1.0}
    for i in range(len(mappings)):
        for j in range(i+1, len(mappings)):
            if mappings[i][1] < mappings[j][1] and mappings[i][2] < mappings[j][2]:
                concordant += 1
            elif mappings[i][1] > mappings[j][1] and mappings[i][2] > mappings[j][2]:
                concordant += 1
            elif mappings[i][1] < mappings[j][1] and mappings[i][2] > mappings[j][2]:
                discordant += 1
            elif mappings[i][1] > mappings[j][1] and mappings[i][2] < mappings[j][2]:
                discordant += 1
    n = len(mappings)

    t1 = (len(seq1) - n) * n  # ties from seq1 elements absent in seq2
    t2 = (len(seq2) - n) * n  # ties from seq2 elements absent in seq1
    denom = ((concordant + discordant + t1) * (concordant + discordant + t2)) ** 0.5
    tauB = (concordant - discordant) / denom if denom != 0 else 0.0
    
    return {'tau_b': tauB}
 
def levenstien(sequence1, sequence2):
    """Normalized Levenshtein similarity (1 minus relative edit distance) between two sequences."""
    
    if not sequence1 and not sequence2:
        return {'similarity': 1.0}
    if not sequence1 or not sequence2:
        return {'similarity': 0.0}
    
    distance = Levenshtein.distance(sequence1, sequence2)
    max_len = max(len(sequence1), len(sequence2))
    similarity = 1 - (distance / max_len)
    
    return {'similarity': similarity}

def msa(sequence1, sequence2):
    """Pairwise progressive alignment similarity plus gap-padded aligned sequences from legacy MSA code."""
    if not sequence1 and not sequence2:
        return {'similarity': 1.0, 'aligned_seq1': [], 'aligned_seq2': []}
    if not sequence1 or not sequence2:
        return {'similarity': 0.0, 'aligned_seq1': sequence1, 'aligned_seq2': sequence2}

    names, aligned = progressive_align({"A1": sequence1, "A2": sequence2})
    similarity = alignment_confidence_score(names, aligned, penalize_gaps=True)
    name_to_seq = dict(zip(names, aligned))
    return {
        'similarity': similarity,
        'aligned_seq1': name_to_seq.get("A1", []),
        'aligned_seq2': name_to_seq.get("A2", [])
    }
seq1 = ["Food", "Service", "Ambiance"]
seq2 = ["Food", "Ambiance", "Service"]




# def consensus_sequence(annotations: dict[str, list[str]]) -> dict:
#     """
#     Derive a consensus (average) sequence from multiple annotator sequences
#     via progressive MSA + column-wise majority vote.

#     Args:
#         annotations: e.g. {"A1": ["Food", "Service"], "A2": ["Food", "Ambiance"], ...}

#     Returns:
#         consensus   : the majority-voted gold sequence
#         confidence  : alignment confidence score across all annotators
#         column_stats: per-column vote breakdown for inspection
#     """
#     if not annotations:
#         return {'consensus': [], 'confidence': 0.0, 'column_stats': []}

#     names, aligned = progressive_align(annotations)

#     consensus, column_stats = majority_vote(names, aligned)
#     confidence = alignment_confidence_score(names, aligned, penalize_gaps=True)

#     return {
#         'consensus': consensus,
#         'confidence': confidence,
#         'column_stats': column_stats
#     }

