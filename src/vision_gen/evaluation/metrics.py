from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def corpus_bleu(references: Sequence[str], hypotheses: Sequence[str], max_n: int = 4) -> Dict[str, float]:
    """Compute smoothed corpus BLEU-1 through BLEU-max_n."""
    clipped = [0] * max_n
    totals = [0] * max_n
    ref_len = 0
    hyp_len = 0

    for ref, hyp in zip(references, hypotheses):
        r_toks = ref.lower().split()
        h_toks = hyp.lower().split()
        ref_len += len(r_toks)
        hyp_len += len(h_toks)
        for n in range(1, max_n + 1):
            r_ng = _ngrams(r_toks, n)
            h_ng = _ngrams(h_toks, n)
            totals[n - 1] += sum(h_ng.values())
            for gram, cnt in h_ng.items():
                clipped[n - 1] += min(cnt, r_ng.get(gram, 0))

    if hyp_len == 0:
        return {f"bleu{n}": 0.0 for n in range(1, max_n + 1)}

    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / max(1, hyp_len))
    out: Dict[str, float] = {}
    for k in range(1, max_n + 1):
        log_prec = sum(
            (1.0 / k) * math.log((clipped[i] + 1.0) / (totals[i] + 1.0)) for i in range(k)
        )
        out[f"bleu{k}"] = round(bp * math.exp(log_prec), 4)
    return out


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def corpus_rouge_l(references: Sequence[str], hypotheses: Sequence[str], beta: float = 1.2) -> float:
    """Compute corpus-averaged ROUGE-L F-score based on Longest Common Subsequence."""
    scores: List[float] = []
    for ref, hyp in zip(references, hypotheses):
        r_toks = ref.lower().split()
        h_toks = hyp.lower().split()
        if not r_toks or not h_toks:
            scores.append(0.0)
            continue
        lcs = _lcs_length(r_toks, h_toks)
        prec = lcs / float(len(h_toks))
        rec = lcs / float(len(r_toks))
        if prec + rec == 0.0:
            scores.append(0.0)
        else:
            b2 = beta * beta
            scores.append(((1.0 + b2) * prec * rec) / (rec + b2 * prec))
    return round(sum(scores) / max(1, len(scores)), 4)


def corpus_meteor(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Compute METEOR-style harmonic mean F_mean with contiguous chunk fragmentation penalty."""
    scores: List[float] = []
    for ref, hyp in zip(references, hypotheses):
        r_toks = ref.lower().split()
        h_toks = hyp.lower().split()
        if not r_toks or not h_toks:
            scores.append(0.0)
            continue

        matched_positions: List[int] = []
        used = set()
        for h_tok in h_toks:
            for r_idx, r_tok in enumerate(r_toks):
                if r_idx not in used and r_tok == h_tok:
                    used.add(r_idx)
                    matched_positions.append(r_idx)
                    break

        m = len(matched_positions)
        if m == 0:
            scores.append(0.0)
            continue

        prec = m / float(len(h_toks))
        rec = m / float(len(r_toks))
        f_mean = (10.0 * prec * rec) / (rec + 9.0 * prec)

        chunks = 1
        for i in range(1, m):
            if matched_positions[i] != matched_positions[i - 1] + 1:
                chunks += 1
        penalty = 0.5 * ((chunks / float(m)) ** 3)
        scores.append(f_mean * (1.0 - penalty))
    return round(sum(scores) / max(1, len(scores)), 4)


def corpus_cider_d(references: Sequence[str], hypotheses: Sequence[str], max_n: int = 4) -> float:
    """Compute TF-IDF weighted CIDEr-D n-gram consensus score."""
    n_docs = max(1, len(references))
    doc_freq: List[Counter] = [Counter() for _ in range(max_n)]
    ref_ngrams: List[List[Counter]] = []

    for ref in references:
        r_toks = ref.lower().split()
        per_n = []
        for n in range(1, max_n + 1):
            c = _ngrams(r_toks, n)
            per_n.append(c)
            for gram in c:
                doc_freq[n - 1][gram] += 1
        ref_ngrams.append(per_n)

    def tfidf_vec(counts: Counter, df: Counter) -> Dict[tuple, float]:
        vec: Dict[tuple, float] = {}
        for gram, tf in counts.items():
            idf = math.log((n_docs + 1.0) / (df.get(gram, 0) + 1.0)) + 1.0
            vec[gram] = float(tf) * idf
        return vec

    def cosine(v1: Dict[tuple, float], v2: Dict[tuple, float]) -> float:
        if not v1 or not v2:
            return 0.0
        dot = sum(val * v2.get(k, 0.0) for k, val in v1.items())
        n1 = math.sqrt(sum(v * v for v in v1.values()))
        n2 = math.sqrt(sum(v * v for v in v2.values()))
        return dot / max(1e-9, n1 * n2)

    sample_scores: List[float] = []
    for idx, (ref, hyp) in enumerate(zip(references, hypotheses)):
        r_toks = ref.lower().split()
        h_toks = hyp.lower().split()
        delta = len(h_toks) - len(r_toks)
        len_pen = math.exp(-(delta * delta) / (2.0 * 36.0))
        cider_n = 0.0
        for n in range(1, max_n + 1):
            rv = tfidf_vec(ref_ngrams[idx][n - 1], doc_freq[n - 1])
            hv = tfidf_vec(_ngrams(h_toks, n), doc_freq[n - 1])
            cider_n += cosine(rv, hv) * len_pen
        sample_scores.append((cider_n / float(max_n)) * 10.0)
    return round(sum(sample_scores) / max(1, len(sample_scores)), 4)


def concept_precision_recall_f1(
    references: Sequence[str], hypotheses: Sequence[str]
) -> Dict[str, float]:
    """Compute token-level scene concept Accuracy (Jaccard), Precision, Recall, and F1."""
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


def evaluate_caption_suite(references: Sequence[str], hypotheses: Sequence[str]) -> Dict[str, float]:
    """Run the full multimodal captioning evaluation suite."""
    scores = concept_precision_recall_f1(references, hypotheses)
    scores.update(corpus_bleu(references, hypotheses, max_n=4))
    scores["rouge_l"] = corpus_rouge_l(references, hypotheses)
    scores["meteor"] = corpus_meteor(references, hypotheses)
    scores["cider_d"] = corpus_cider_d(references, hypotheses)
    return scores
