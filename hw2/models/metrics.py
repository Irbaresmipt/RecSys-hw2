import numpy as np

_DISC = 1 / np.log2(np.arange(2, 12))


def ndcg_recall(recs, targets, k=10):
    """recs — упорядоченные объекты, targets — множество всех допустимых целей."""
    hits = np.array([i in targets for i in recs[:k]], float)
    ideal = _DISC[:min(k, len(targets))].sum()
    return float(hits @ _DISC[:len(hits)] / ideal), float(hits.sum() / len(targets))


def group_ndcg(labels, scores, k=10):
    order = np.argsort(-scores, kind="stable")[:k]
    ideal = _DISC[:min(k, int(labels.sum()))].sum()
    return float(labels[order] @ _DISC[:len(order)] / ideal)


def bootstrap_ci(values, seed=42, n=1000):
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    means = [v[rng.integers(len(v), size=len(v))].mean() for _ in range(n)]
    return np.quantile(means, [0.025, 0.975])
