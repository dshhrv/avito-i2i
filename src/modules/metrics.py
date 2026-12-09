import numpy as np

def ndcg(predictions, targets, k=10):
    targets = set(targets)
    if not targets:
        return 0.0
    relevance = np.isin(predictions[:k], list(targets))
    dcg = np.sum(relevance / np.log2(np.arange(2, len(relevance) + 2)))
    idcg = np.sum(1 / np.log2(np.arange(2, min(len(targets), k) + 2)))
    return dcg / idcg

def recall(predictions, targets, k=100):
    targets = set(targets)
    if not targets:
        return 0.0
    return len(set(predictions[:k]) & targets) / len(targets)