"""Gold-relative retrieval metrics; no generated answers or model judgments."""
import math
import random
import statistics


def article_metrics(ranking, gold, cutoffs=(10, 50, 100)):
    if len(ranking) != len(set(ranking)):
        raise ValueError('duplicate article in ranking')
    truth = set(gold)
    if not truth:
        raise ValueError('gold article set must not be empty')
    result = {}
    for k in cutoffs:
        hits = sum(identifier in truth for identifier in ranking[:k])
        result[f'recall@{k}'] = hits / len(truth)
        result[f'precision@{k}'] = hits / k
    hits = 0; total = 0.0; dcg = 0.0
    for rank, identifier in enumerate(ranking[:10], 1):
        if identifier in truth:
            hits += 1
            total += hits / rank
            dcg += 1 / math.log2(rank + 1)
    # BioASQ-style capped denominator. Also retain uncapped AP to make the
    # distinction visible when questions have more than ten gold articles.
    result['ap@10_capped'] = total / min(len(truth), 10)
    result['ap@10_all_gold'] = total / len(truth)
    result['ndcg@10'] = dcg / sum(1 / math.log2(i + 2) for i in range(min(10, len(truth))))
    return result


def snippet_character_metrics(predicted, gold):
    """Diagnostic half-open character-union metric, NOT the official evaluator.

    Each tuple is (article_id, section, start, end). Sections never overlap.
    Corpus adapters must establish compatible section offsets before calling.
    """
    def positions(spans):
        result = set()
        for article, section, start, end in spans:
            if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start:
                raise ValueError('invalid snippet interval')
            result.update((article, section, i) for i in range(start, end))
        return result
    pred, truth = positions(predicted), positions(gold)
    if not truth:
        raise ValueError('no gold snippet offsets')
    overlap = len(pred & truth)
    precision = overlap / len(pred) if pred else 0.0
    recall = overlap / len(truth)
    return {'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def paired_bootstrap(rows, seed=20261018, samples=2000):
    """Query-paired percentile intervals over Laya-minus-baseline changes."""
    rng = random.Random(seed)
    output = {}
    for metric in rows[0]['baseline']:
        changes = [r['laya'][metric] - r['baseline'][metric] for r in rows]
        draws = sorted(statistics.mean(rng.choices(changes, k=len(changes))) for _ in range(samples))
        output[metric] = {'difference': statistics.mean(changes),
                          'ci95': [draws[int(.025 * samples)], draws[min(samples - 1, int(.975 * samples))]],
                          'queries': len(rows), 'bootstrap_samples': samples, 'seed': seed}
    return output
