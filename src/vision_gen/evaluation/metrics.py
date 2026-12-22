from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def corpus_bleu4(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Compute smoothed corpus BLEU-4 score over caption pairs."""
    clipped = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    ref_len = 0
    hyp_len = 0

    for ref, hyp in zip(references, hypotheses):
        r_toks = ref.lower().split()
        h_toks = hyp.lower().split()
        ref_len += len(r_toks)
        hyp_len += len(h_toks)
        for n in range(1, 5):
            r_ng = _ngrams(r_toks, n)
            h_ng = _ngrams(h_toks, n)
            totals[n - 1] += sum(h_ng.values())
            for gram, cnt in h_ng.items():
                clipped[n - 1] += min(cnt, r_ng.get(gram, 0))

    if hyp_len == 0:
        return 0.0

    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / max(1, hyp_len))
    log_prec = 0.0
    for c, t in zip(clipped, totals):
        log_prec += 0.25 * math.log((c + 1.0) / (t + 1.0))
    return round(bp * math.exp(log_prec), 4)


def concept_precision_recall_f1(
    references: Sequence[str], hypotheses: Sequence[str]
) -> Dict[str, float]:
    """Compute token-level scene concept Accuracy, Precision, Recall, and F1."""
    tp = fp = fn = 0
    exact_matches = 0
    for ref, hyp in zip(references, hypotheses):
        r_set = set(ref.lower().split())
        h_set = set(hyp.lower().split())
        if r_set == h_set:
            exact_matches += 1
        tp += len(r_set & h_set)
        fp += len(h_set - r_set)
        fn += len(r_set - h_set)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall) / max(1e-9, precision + recall)
    jaccard_acc = tp / max(1, tp + fp + fn)
    return {
        "accuracy": round(jaccard_acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_match": round(exact_matches / max(1, len(references)), 4),
    }
