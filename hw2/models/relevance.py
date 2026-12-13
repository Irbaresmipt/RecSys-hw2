"""Слабая разметка пар и модель релевантности.

Разметка строится из лексического сходства и близости энкодера. Ни то, ни другое
не входит в признаки модели, иначе она просто повторяла бы правило разметки.
"""
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from .features import cosine_dense, cosine_sparse


class AutoLabeler:
    def __init__(self, lexical, encoder, a, b):
        lex, emb = cosine_sparse(lexical, a, b), cosine_dense(encoder, a, b)
        self.lexical, self.encoder = lexical, encoder
        self.lex_hi, self.lex_lo = np.quantile(lex, [0.75, 0.50])
        self.emb_hi, self.emb_lo = np.quantile(emb, [0.75, 0.50])

    def __call__(self, a, b):
        """1 — связаны, 0 — не связаны, -1 — неоднозначно."""
        lex, emb = cosine_sparse(self.lexical, a, b), cosine_dense(self.encoder, a, b)
        y = np.full(len(a), -1, np.int8)
        y[(lex >= self.lex_hi) & (emb >= self.emb_hi)] = 1
        y[(lex <= self.lex_lo) & (emb <= self.emb_lo)] = 0
        return y


def train_relevance(featurizer, labeler, anchors, cands, n_items, cfg):
    """Разбиение по опорным объектам: 70% train, 10% early stopping, 20% eval."""
    rng = np.random.default_rng(cfg.seed)
    group = rng.choice(3, size=n_items, p=[0.7, 0.1, 0.2])
    n_cand = min(int(cfg.n_label_pairs * 0.8), len(anchors))
    pick = rng.choice(len(anchors), n_cand, replace=False)
    n_rand = cfg.n_label_pairs - n_cand
    a = np.concatenate([anchors[pick], rng.integers(n_items, size=n_rand)])
    b = np.concatenate([cands[pick], rng.integers(n_items, size=n_rand)])
    a, b = a[a != b], b[a != b]
    y = labeler(a, b)
    a, b, y = a[y >= 0], b[y >= 0], y[y >= 0]
    x = featurizer(a, b)
    tr, va, te = (group[a] == g for g in range(3))
    model = lgb.train(
        dict(objective="binary", metric="binary_logloss", learning_rate=0.05, num_leaves=31,
             min_data_in_leaf=100, seed=cfg.seed, deterministic=True, verbosity=-1),
        lgb.Dataset(x[tr], y[tr], feature_name=featurizer.RELEVANCE), 500,
        valid_sets=[lgb.Dataset(x[va], y[va])],
        callbacks=[lgb.early_stopping(30, verbose=False)])
    info = dict(labeled=len(y), positive_share=float(y.mean()),
                eval_auc=float(roc_auc_score(y[te], model.predict(x[te]))))
    return model, info, group == 2
