"""P(оценка b = 1 | пользователю понравился a)."""
import lightgbm as lgb
import numpy as np


def user_anchors(ds, u, cfg):
    """Понравившиеся объекты из history, не более max_anchors (воспроизводимо)."""
    m = ds.pos["history"]
    items = m.indices[m.indptr[u]:m.indptr[u + 1]]
    if len(items) > cfg.max_anchors:
        items = np.random.default_rng([cfg.seed, u]).choice(items, cfg.max_anchors, replace=False)
    return items


def pair_positions(indptr, anchors):
    """Индексы всех пар из списков указанных опорных объектов."""
    if len(anchors) == 0:
        return np.empty(0, np.int64)
    return np.concatenate([np.arange(indptr[a], indptr[a + 1]) for a in anchors])


def pair_labels(ds, split, indptr, cand, cfg):
    pos, neg = np.zeros(len(cand)), np.zeros(len(cand))
    lab = np.zeros(ds.n_items, np.int8)
    for u in range(ds.n_users):
        p, n = ds.pos[split][u].indices, ds.neg[split][u].indices
        lab[p], lab[n] = 1, -1
        idx = pair_positions(indptr, user_anchors(ds, u, cfg))
        v = lab[cand[idx]]
        np.add.at(pos, idx[v == 1], 1)
        np.add.at(neg, idx[v == -1], 1)
        lab[p], lab[n] = 0, 0
    return pos, neg


def train_attractiveness(x, anchors, pos, neg, names, n_items, cfg):
    rng = np.random.default_rng(cfg.seed + 1)
    holdout = rng.random(n_items) < 0.1

    def dataset(mask):
        p, n = mask & (pos > 0), mask & (neg > 0)
        return lgb.Dataset(
            np.vstack([x[p], x[n]]),
            np.r_[np.ones(p.sum()), np.zeros(n.sum())],
            weight=np.r_[pos[p], neg[n]], feature_name=names, free_raw_data=False)

    return lgb.train(
        dict(objective="binary", metric="binary_logloss", learning_rate=0.03, num_leaves=31,
             min_data_in_leaf=200, seed=cfg.seed, deterministic=True, verbosity=-1),
        dataset(~holdout[anchors]), 800, valid_sets=[dataset(holdout[anchors])],
        callbacks=[lgb.early_stopping(50, verbose=False)])
